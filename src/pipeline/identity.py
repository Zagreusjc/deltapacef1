"""
DeltaPace :: Driver & Team Identity Enrichment
==============================================

``IdentityEnricher`` joins the classified **results** table (full names, car
numbers, official team colors, grid/finish) onto lap-level data so every chart
and report can say "Max Verstappen" instead of "VER" and paint bars in the
correct team livery.

Why a separate module?
----------------------
Ingestion deliberately keeps laps lean for modelling. Identity lives in
``SessionLoader.results`` and is merged *after* feature engineering so the ML
layer stays focused on physics, while presentation layers get human-readable
labels.

Typical flow::

    loader.load()
    features = FeatureEngineer().transform(loader.laps, loader.weather)
    enriched = IdentityEnricher().enrich_laps(features, loader.results)
    team_view = IdentityEnricher().build_team_summary(enriched, degradation)

Fairness rules used by every aggregation here
---------------------------------------------
* Pace is measured on **representative laps** only (green flag, no pit laps,
  not lap 1, within 107 %) when the ``IsRepresentative`` column exists.
* Degradation is only compared **like-for-like**: team rankings use a
  per-compound index (driver slope / field-median slope for that compound) and
  teammate gaps use only compounds both drivers ran. Averaging raw slopes
  across soft/medium/hard would punish whichever team ran softs.
* Only *reliable* fits (``IsReliable``) are ranked.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.common import display_name, reliable_fits

__all__ = ["IDENTITY_COLUMNS", "IdentityEnricher", "IdentityEnrichmentError", "display_name", "reliable_fits"]

logger = logging.getLogger(__name__)

# Columns copied from results onto every lap row.
IDENTITY_COLUMNS: tuple[str, ...] = (
    "FullName",
    "DriverNumber",
    "TeamName",
    "TeamColor",
    "GridPosition",
    "Position",
    "Points",
)


class IdentityEnrichmentError(ValueError):
    """Raised when laps cannot be joined to results (missing Driver key)."""


def _representative(df: pd.DataFrame) -> pd.DataFrame:
    """Restrict to representative racing laps when the flag column exists."""
    if "IsRepresentative" in df.columns:
        return df[df["IsRepresentative"].fillna(False).astype(bool)]
    return df


class IdentityEnricher:
    """Attach driver/team identity from session results onto lap data.

    The enricher is stateless: pass DataFrames in, receive new DataFrames out.
    All aggregation helpers accept optional degradation output from the ML
    layer so team rankings can combine pace *and* tyre wear in one table.
    """

    # ------------------------------------------------------------------
    # Core join
    # ------------------------------------------------------------------
    def enrich_laps(
        self,
        laps: pd.DataFrame,
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """Left-join identity columns from ``results`` onto ``laps``.

        Join key is the three-letter ``Driver`` code present in both frames.
        Missing identity fields never drop laps: ``FullName`` falls back to the
        driver code, ``TeamName`` to the laps' ``Team``, and colours stay NaN
        (charts render those grey).
        """
        if laps.empty:
            return laps.copy()

        if "Driver" not in laps.columns:
            raise IdentityEnrichmentError("Laps frame is missing 'Driver' column.")

        if results is None or results.empty or "Driver" not in results.columns:
            logger.warning("No results to join; identity falls back to driver codes.")
            enriched = laps.copy()
            for col in IDENTITY_COLUMNS:
                if col not in enriched.columns:
                    enriched[col] = np.nan
        else:
            # One row per driver in results — dedupe defensively.
            identity = results.drop_duplicates(subset=["Driver"], keep="first")
            cols = ["Driver", *[c for c in IDENTITY_COLUMNS if c in identity.columns]]
            identity = identity[cols]
            enriched = laps.merge(
                identity, on="Driver", how="left", suffixes=("", "_res")
            )
            logger.info(
                "Enriched %d laps with identity for %d drivers.",
                len(enriched),
                identity["Driver"].nunique(),
            )

        # Prefer results TeamName, fall back to the laps' Team column.
        if "Team" in enriched.columns:
            if "TeamName" in enriched.columns:
                enriched["TeamName"] = enriched["TeamName"].fillna(enriched["Team"])
            else:
                enriched["TeamName"] = enriched["Team"]

        # Never leave a driver nameless — downstream labels rely on this.
        if "FullName" in enriched.columns:
            enriched["FullName"] = enriched["FullName"].fillna(enriched["Driver"])
        return enriched

    # ------------------------------------------------------------------
    # Team-level aggregations (for reports & future Streamlit views)
    # ------------------------------------------------------------------
    def aggregate_team_pace(
        self,
        enriched_laps: pd.DataFrame,
        *,
        pace_column: str = "FuelCorrectedLapTime",
    ) -> pd.DataFrame:
        """Rank teams by median fuel-corrected pace (lower = faster).

        Uses representative laps only. Returns one row per ``TeamName`` with
        median pace, lap count, and the team's official color for plotting.
        """
        empty = pd.DataFrame(
            columns=["TeamName", "MedianPaceSeconds", "LapCount", "TeamColor"]
        )
        if enriched_laps.empty or pace_column not in enriched_laps.columns:
            return empty

        valid = _representative(enriched_laps).dropna(subset=[pace_column, "TeamName"])
        if valid.empty:
            return empty
        grouped = (
            valid.groupby("TeamName", as_index=False)
            .agg(
                MedianPaceSeconds=(pace_column, "median"),
                LapCount=(pace_column, "count"),
                TeamColor=("TeamColor", "first"),
            )
            .sort_values("MedianPaceSeconds")
        )
        grouped["PaceRank"] = range(1, len(grouped) + 1)
        return grouped.reset_index(drop=True)

    def aggregate_team_degradation(
        self,
        degradation: pd.DataFrame,
    ) -> pd.DataFrame:
        """Rank teams by tyre-wear **index** (lower = kinder to tyres).

        For every reliable fit, ``index = driver slope / field-median slope on
        the same compound``. A team index of 0.85 therefore means "wore tyres
        15 % slower than the field on like-for-like compounds", regardless of
        which compounds the team happened to run. ``MedianDegradationPerLap``
        (raw seconds, mixed compounds) is kept for reference only.
        """
        columns = [
            "TeamName",
            "MedianDegradationPerLap",
            "DegradationIndex",
            "DriverCount",
            "TeamColor",
            "DegradationRank",
        ]
        fits = reliable_fits(degradation)
        if fits is None or fits.empty:
            return pd.DataFrame(columns=columns)

        fits = fits.copy()
        field_median = fits.groupby("Compound")["DegradationPerLap"].transform("median")
        fits["_index"] = (fits["DegradationPerLap"] / field_median).where(field_median > 0)

        grouped = (
            fits.groupby("TeamName", as_index=False)
            .agg(
                MedianDegradationPerLap=("DegradationPerLap", "median"),
                DegradationIndex=("_index", "median"),
                DriverCount=("Driver", "nunique"),
                TeamColor=("TeamColor", "first"),
            )
            .sort_values("DegradationIndex", na_position="last")
        )
        grouped["DegradationRank"] = range(1, len(grouped) + 1)
        return grouped.reset_index(drop=True)[columns]

    def compare_teammates(
        self,
        enriched_laps: pd.DataFrame,
        degradation: pd.DataFrame,
        *,
        pace_column: str = "FuelCorrectedLapTime",
    ) -> pd.DataFrame:
        """Side-by-side teammate comparison: pace delta and degradation delta.

        For each team the two drivers with the most representative laps are
        compared (mid-season stand-ins with a handful of laps are ignored):

        * ``PaceDeltaSeconds`` — slower driver's median pace minus the faster's
        * ``DegradationDelta`` — second driver's slope minus the first's,
          averaged over compounds **both** drivers have a reliable fit on
          (NaN when they share none, so no apples-to-oranges comparison)

        ``DriverA`` is always the faster driver.
        """
        if enriched_laps.empty or pace_column not in enriched_laps.columns:
            return pd.DataFrame()

        valid = _representative(enriched_laps).dropna(subset=[pace_column, "TeamName"])
        if valid.empty:
            return pd.DataFrame()

        # NB: group on (Team, Driver) only — grouping on FullName too would
        # silently drop any driver whose name is missing.
        pace = valid.groupby(["TeamName", "Driver"], as_index=False).agg(
            MedianPace=(pace_column, "median"),
            LapCount=(pace_column, "count"),
            FullName=("FullName", "first") if "FullName" in valid.columns else ("Driver", "first"),
            TeamColor=("TeamColor", "first") if "TeamColor" in valid.columns else ("Driver", "first"),
        )

        fits = reliable_fits(degradation)
        have_fits = fits is not None and not fits.empty and "Driver" in fits.columns

        rows: list[dict] = []
        for team, group in pace.groupby("TeamName"):
            if len(group) < 2:
                continue
            top_two = group.sort_values("LapCount", ascending=False).head(2)
            fast, slow = (r for _, r in top_two.sort_values("MedianPace").iterrows())

            deg_a = deg_b = delta = np.nan
            if have_fits:
                sa = fits[fits["Driver"] == fast["Driver"]].set_index("Compound")["DegradationPerLap"]
                sb = fits[fits["Driver"] == slow["Driver"]].set_index("Compound")["DegradationPerLap"]
                common = sa.index.intersection(sb.index)
                if len(common):
                    deg_a = float(sa.loc[common].mean())
                    deg_b = float(sb.loc[common].mean())
                    delta = deg_b - deg_a

            rows.append(
                {
                    "TeamName": team,
                    "TeamColor": fast["TeamColor"],
                    "DriverA": display_name(fast["FullName"], fast["Driver"]),
                    "DriverB": display_name(slow["FullName"], slow["Driver"]),
                    "PaceDeltaSeconds": float(slow["MedianPace"] - fast["MedianPace"]),
                    "DegradationA": deg_a,
                    "DegradationB": deg_b,
                    "DegradationDelta": delta,
                }
            )

        return pd.DataFrame(rows)

    def build_team_summary(
        self,
        enriched_laps: pd.DataFrame,
        degradation: pd.DataFrame,
    ) -> pd.DataFrame:
        """Combined team table: pace rank + degradation rank + teammate gaps.

        This is the primary team-level artifact for reports and future
        Streamlit dashboards — one DataFrame, many downstream consumers.
        """
        pace = self.aggregate_team_pace(enriched_laps)
        deg = self.aggregate_team_degradation(degradation)
        teammates = self.compare_teammates(enriched_laps, degradation)

        if pace.empty:
            return deg

        summary = pace.merge(
            deg[["TeamName", "MedianDegradationPerLap", "DegradationIndex", "DegradationRank"]],
            on="TeamName",
            how="outer",
        )

        if not teammates.empty:
            tm = teammates[["TeamName", "PaceDeltaSeconds", "DegradationDelta"]]
            summary = summary.merge(tm, on="TeamName", how="left")

        return summary.sort_values("PaceRank", na_position="last").reset_index(drop=True)
