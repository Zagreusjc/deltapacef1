"""
DeltaPace :: Narrative Report Writer
====================================

``ReportWriter`` turns an :class:`~src.pipeline.result.AnalysisResult` into a
blog-worthy Markdown document.

* **Mock mode** (default, offline): a deterministic local template. Every number
  comes straight from the analysis frames.
* **Bedrock mode** (``DELTAPACE_MOCK_LLM=false`` + AWS credentials): the Converse
  API gets a compact stats summary — never raw lap rows — and its answer is
  **checked**: any decimal number in the prose that is not present in the stats
  makes the writer discard the LLM text and fall back to the template.

``last_mode`` records which path actually produced the report
(``"mock"``, ``"bedrock"`` or ``"mock (bedrock fallback: <reason>)"``) so the CLI
never claims live mode when it silently fell back.
"""

from __future__ import annotations

import json
import logging
import math
import re

import numpy as np
import pandas as pd

from src.common import display_name, fmt, is_missing, reliable_fits
from src.config import (
    BEDROCK_SETTINGS,
    ML_SETTINGS,
    PHYSICS,
    BedrockSettings,
    F1Physics,
    MLSettings,
)
from src.pipeline.identity import IdentityEnricher
from src.pipeline.result import AnalysisResult
from src.pipeline.stints import strategy_string
from src.report.bionic import to_bionic

logger = logging.getLogger(__name__)

_DECIMAL = re.compile(r"(?<![\w.])-?\d+\.\d+")


class BedrockGroundingError(RuntimeError):
    """The LLM text contained numbers that are not in the supplied statistics."""


def _walk_numbers(obj: object):
    """Yield every int/float found anywhere inside a JSON-like structure."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if isinstance(obj, float) and not math.isfinite(obj):
            return
        yield float(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _walk_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_numbers(v)


def ungrounded_decimals(text: str, stats: dict) -> list[str]:
    """Decimal numbers in ``text`` that do not appear (to their printed precision) in ``stats``."""
    allowed = np.array(sorted(set(_walk_numbers(stats))), dtype=float)
    bad: list[str] = []
    for token in _DECIMAL.findall(text):
        digits = len(token.split(".")[1])
        value = float(token)
        tol = 0.5 * 10 ** (-digits) + 1e-9
        if allowed.size == 0 or not np.any(np.abs(allowed - value) <= tol):
            bad.append(token)
    return bad


def _clean(value: object) -> object:
    """JSON-safe scalar: NaN/NA -> None, numpy -> python, floats rounded."""
    if is_missing(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return round(float(value), 3)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _records(df: pd.DataFrame, cols: list[str], n: int | None = None) -> list[dict]:
    if df is None or df.empty:
        return []
    keep = [c for c in cols if c in df.columns]
    frame = df[keep].head(n) if n else df[keep]
    return [{k: _clean(v) for k, v in row.items()} for row in frame.to_dict(orient="records")]


class ReportWriter:
    """Generate a Markdown race report from analysis outputs."""

    def __init__(
        self,
        settings: BedrockSettings = BEDROCK_SETTINGS,
        *,
        ml: MLSettings = ML_SETTINGS,
        physics: F1Physics = PHYSICS,
    ) -> None:
        self.settings = settings
        self.ml = ml
        self.physics = physics
        self.last_mode: str = "mock"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate(self, result: AnalysisResult, *, bionic: bool = False) -> str:
        """Return Markdown for *result*, optionally bionic-formatted."""
        if self.settings.mock_mode:
            self.last_mode = "mock"
            report = self._build_mock_report(result)
        else:
            try:
                report = self._generate_via_bedrock(result)
                self.last_mode = "bedrock"
            except Exception as exc:  # noqa: BLE001 — fall back offline
                logger.warning("Bedrock report failed (%s); using mock template.", exc)
                self.last_mode = f"mock (bedrock fallback: {type(exc).__name__})"
                report = self._build_mock_report(result)

        if bionic:
            report = to_bionic(report)
        return report

    # ------------------------------------------------------------------
    # Shared analysis helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _like_for_like(degradation: pd.DataFrame) -> pd.DataFrame:
        """Reliable fits with ``_idx`` = slope / field-median slope on the same compound.

        Only compounds with >= 2 reliable fits are kept: a compound with one fit
        has no field to compare against.
        """
        fits = reliable_fits(degradation)
        if fits is None or fits.empty:
            return pd.DataFrame()
        fits = fits.copy()
        counts = fits.groupby("Compound")["DegradationPerLap"].transform("count")
        median = fits.groupby("Compound")["DegradationPerLap"].transform("median")
        fits["_idx"] = (fits["DegradationPerLap"] / median).where(median > 0)
        return fits[(counts >= 2) & fits["_idx"].notna()]

    def _band_bits(self, row: pd.Series) -> list[str]:
        """Phrases for the CI + fuel-sensitivity of a single fit."""
        bits = []
        if not is_missing(row.get("SlopeCILow")) and not is_missing(row.get("SlopeCIHigh")):
            bits.append(f"95% CI {fmt(row['SlopeCILow'])}–{fmt(row['SlopeCIHigh'])}s")
        lo, hi = row.get("DegradationLow"), row.get("DegradationHigh")
        if not is_missing(lo) and not is_missing(hi):
            bits.append(
                f"{fmt(min(lo, hi))}–{fmt(max(lo, hi))}s if fuel costs "
                f"{self.ml.fuel_penalty_low:g}–{self.ml.fuel_penalty_high:g} s/kg"
            )
        return bits

    def _finishers(self, result: AnalysisResult) -> pd.DataFrame:
        """One row per driver in finishing order with their strategy string."""
        st = result.stints
        if st is None or st.empty:
            return pd.DataFrame()
        rows = []
        for driver, g in st.groupby("Driver"):
            first = g.iloc[0]
            rows.append(
                {
                    "Driver": driver,
                    "Name": display_name(first.get("FullName"), driver),
                    "Position": first.get("Position"),
                    "Stops": len(g) - 1,
                    "Strategy": strategy_string(g),
                }
            )
        out = pd.DataFrame(rows)
        return out.sort_values(["Position", "Driver"], na_position="last").reset_index(drop=True)

    # ------------------------------------------------------------------
    # Mock template (offline default)
    # ------------------------------------------------------------------
    def _build_mock_report(self, result: AnalysisResult) -> str:
        """Assemble a fan-readable report without any network calls."""
        race_label = result.race.label()
        deg = result.degradation
        teams = result.team_summary

        lines: list[str] = [
            f"# DeltaPace Race Report — {race_label}",
            "",
            "> *Auto-generated analysis. Tyre degradation numbers show how many "
            "seconds each driver loses per lap as their tyres age — like a pencil "
            "getting blunt: every lap takes a little longer to complete.*",
            "",
        ]

        # ---------------- Headline ----------------
        lines.extend(["## The Headline", ""])
        winner = self._winner_line(result)
        if winner:
            lines.extend([winner, ""])
        lfl = self._like_for_like(deg)
        if not lfl.empty:
            best = lfl.loc[lfl["_idx"].idxmin()]
            worst = lfl.loc[lfl["_idx"].idxmax()]
            for tag, row, blurb in (
                ("Kindest to its tyres", best, "wore the rubber slowest compared with rivals on the same compound"),
                ("Hardest on its tyres", worst, "wore the rubber fastest compared with rivals on the same compound"),
            ):
                name = display_name(row.get("FullName"), row["Driver"])
                pct = (row["_idx"] - 1.0) * 100
                detail = "; ".join([f"{pct:+.0f}% vs the field on that compound", *self._band_bits(row)])
                lines.append(
                    f"- **{tag}:** {name} on **{str(row['Compound']).title()}** — "
                    f"**{fmt(row['DegradationPerLap'])}s** lost per lap of wear ({detail}); {blurb}."
                )
            lines.append("")
        else:
            lines.extend(
                ["- Not enough clean dry-tyre running to rank degradation like-for-like this session.", ""]
            )

        # ---------------- Race story ----------------
        lines.extend(["## The Race Story", ""])
        events = result.events
        if events is not None and not events.empty:
            for e in events.itertuples():
                lines.append(f"- **{e.Type}:** {e.Detail}")
            lines.append("")
        else:
            lines.extend(["- No safety cars, red flags, rain or retirements detected.", ""])

        fin = self._finishers(result)
        if not fin.empty:
            lines.extend(["*Tyre strategies in finishing order (S/M/H = soft/medium/hard, lap ranges):*", ""])
            for r in fin.head(10).itertuples():
                pos = f"P{int(r.Position)}" if not is_missing(r.Position) else "—"
                lines.append(f"- **{pos} {r.Name}** — {r.Stops}-stop: {r.Strategy}")
            lines.append("")

        # ---------------- Team pace ----------------
        lines.extend(["## Team Pace Ranking", ""])
        if not teams.empty and "MedianPaceSeconds" in teams.columns:
            lines.append(
                "*Lower median pace = faster car. This is each team's typical clean-air "
                "lap once fuel weight is stripped out (safety-car and pit laps excluded).*"
            )
            lines.append("")
            ranked = teams.dropna(subset=["MedianPaceSeconds"]).sort_values("MedianPaceSeconds")
            fastest = ranked["MedianPaceSeconds"].min()
            for i, (_, row) in enumerate(ranked.head(10).iterrows(), start=1):
                rank = row.get("PaceRank")
                rank = int(rank) if not is_missing(rank) else i
                gap = row["MedianPaceSeconds"] - fastest
                gap_txt = "" if gap == 0 else f" (+{gap:.3f}s)"
                lines.append(
                    f"{rank}. **{row.get('TeamName', 'Unknown')}** — median pace "
                    f"**{fmt(row['MedianPaceSeconds'])}s**{gap_txt}"
                )
            lines.append("")
        else:
            lines.extend(["_No team pace data available._", ""])

        # ---------------- Team tyre management ----------------
        lines.extend(["## Tyre Degradation by Team", ""])
        if not teams.empty and "DegradationIndex" in teams.columns and teams["DegradationIndex"].notna().any():
            lines.append(
                "*Wear index compares each driver with the rest of the field on the same "
                "compound, so a team that ran softs isn't punished for it. 1.00 = field "
                "average; lower = kinder to the tyres.*"
            )
            lines.append("")
            ranked = teams.dropna(subset=["DegradationIndex"]).sort_values("DegradationIndex")
            for i, (_, row) in enumerate(ranked.head(10).iterrows(), start=1):
                lines.append(
                    f"{i}. **{row.get('TeamName', 'Unknown')}** — wear index "
                    f"**{fmt(row['DegradationIndex'], 2)}**"
                )
            lines.append("")
        elif not teams.empty and "MedianDegradationPerLap" in teams.columns and teams["MedianDegradationPerLap"].notna().any():
            lines.append(
                "*Lower degradation = the team looked after their tyres better "
                "(raw seconds per lap; compounds are not normalised in this table).*"
            )
            lines.append("")
            ranked = teams.dropna(subset=["MedianDegradationPerLap"]).sort_values("MedianDegradationPerLap")
            for i, (_, row) in enumerate(ranked.head(10).iterrows(), start=1):
                rank = row.get("DegradationRank")
                rank = int(rank) if not is_missing(rank) else i
                lines.append(
                    f"{rank}. **{row.get('TeamName', 'Unknown')}** — "
                    f"**{fmt(row['MedianDegradationPerLap'])}s/lap** of wear"
                )
            lines.append("")
        else:
            lines.extend(["_No team degradation summary available._", ""])

        # ---------------- Teammates ----------------
        teammates = IdentityEnricher().compare_teammates(result.enriched, deg)
        lines.extend(["## Teammate Comparison", ""])
        if not teammates.empty:
            lines.append(
                "*How much faster is the quicker driver in each garage? Pace gap is the "
                "straight lap-time difference; the degradation gap (shown only when both "
                "drivers ran a common compound) says who wears tyres faster.*"
            )
            lines.append("")
            for _, row in teammates.iterrows():
                text = (
                    f"- **{row['TeamName']}:** {row['DriverA']} vs {row['DriverB']} — "
                    f"pace gap **{fmt(row['PaceDeltaSeconds'])}s**"
                )
                if not is_missing(row.get("DegradationDelta")):
                    text += f", degradation gap **{fmt(row['DegradationDelta'])}s/lap**"
                lines.append(text)
            lines.append("")
        else:
            lines.extend(["_No teammate pairs to compare._", ""])

        # ---------------- Strategy lab ----------------
        lines.extend(["## Strategy Lab: 1-stop, 2-stop or 3-stop?", ""])
        strat = result.strategy
        if strat is not None and not strat.empty:
            lines.append(
                "*Best possible strategy for each number of stops, built from this race's "
                f"measured tyre wear and an assumed {self.ml.pit_stop_loss_seconds:g}s pit stop. "
                "Lap counts are stint lengths.*"
            )
            lines.append("")
            for r in strat.itertuples():
                delta = "fastest" if r.DeltaToBestSeconds == 0 else f"+{r.DeltaToBestSeconds:.1f}s"
                lines.append(f"- **{int(r.Stops)}-stop:** {r.Strategy} — {delta}")
            lines.append("")
            for r in strat.itertuples():
                if is_missing(r.ExtraStopBreakevenPitLoss):
                    continue
                be = r.ExtraStopBreakevenPitLoss
                if be > 0:
                    lines.append(
                        f"- **Crossover {int(r.Stops)}→{int(r.Stops) + 1} stops:** the extra stop only "
                        f"pays off if a pit stop costs less than **{be:.1f}s**."
                    )
                else:
                    lines.append(
                        f"- **Crossover {int(r.Stops)}→{int(r.Stops) + 1} stops:** on this model the "
                        "extra stop never pays off — tyre wear is too gentle."
                    )
            lines.append("")
        else:
            lines.extend(["_Not enough reliable tyre data to simulate strategies._", ""])

        # ---------------- Charts ----------------
        lines.extend(
            [
                "## What to Look For in the Charts",
                "",
                "1. **Stint timeline** — each row is a driver (finish order), each coloured "
                "bar a set of tyres; shaded bands are safety-car/red-flag periods.",
                "2. **Degradation bars** — longer bars mean tyres fade quicker; whiskers show "
                "how sure the maths is; team colours match the real liveries.",
                "3. **Tyre curves** — an upward slope is wear in action: each lap on the same "
                "set costs a bit more time.",
                "4. **Team pace** — the gap to the fastest car once fuel is accounted for.",
                "5. **Strategy comparison** — how much time each stop-count costs versus the best.",
                "",
            ]
        )

        # ---------------- Methodology ----------------
        lines.extend(self._methodology(result))
        lines.extend(["---", f"*Report generated locally (offline template) for {race_label}.*"])
        return "\n".join(lines)

    def _winner_line(self, result: AnalysisResult) -> str:
        en = result.enriched
        if en is None or en.empty or "Position" not in en.columns:
            return ""
        won = en[en["Position"] == 1]
        if won.empty:
            return ""
        w = won.iloc[0]
        name = display_name(w.get("FullName"), w.get("Driver"))
        grid = w.get("GridPosition")
        grid_txt = f" from P{int(grid)} on the grid" if not is_missing(grid) and grid >= 1 else ""
        team = w.get("TeamName")
        team_txt = f" for {team}" if isinstance(team, str) and team else ""
        return f"- **Winner:** {name}{team_txt}{grid_txt}."

    def _methodology(self, result: AnalysisResult) -> list[str]:
        en = result.enriched
        total = len(en) if en is not None else 0
        rep = int(en["IsRepresentative"].sum()) if en is not None and "IsRepresentative" in en.columns else None
        deg = result.degradation
        n_fits = len(deg) if deg is not None else 0
        n_rel = len(reliable_fits(deg)) if deg is not None and not deg.empty else 0
        s = self.ml
        lap_txt = f"{total} laps analysed"
        if rep is not None:
            lap_txt += f", **{rep}** used (green-flag, non-pit, not lap 1, within {s.quick_lap_ratio * 100:.0f}% of the fastest clean lap)"
        return [
            "## How This Was Calculated",
            "",
            f"- **Laps:** {lap_txt}.",
            f"- **Fuel correction:** {self.physics.max_fuel_kg:g} kg burned linearly to a "
            f"{self.physics.fuel_reserve_kg:g} kg reserve at **{self.physics.fuel_time_penalty_s_per_kg:g} s/kg**. "
            "Fuel burn and tyre age move together, so wear rates depend on this assumption — "
            f"the ranges quoted show the result at {s.fuel_penalty_low:g}–{s.fuel_penalty_high:g} s/kg.",
            f"- **Wear model:** straight-line fit of corrected lap time against tyre age per driver "
            f"and compound — {n_fits} fits, **{n_rel}** reliable (R² ≥ {s.min_r2:g} and positive slope). "
            "Confidence intervals are bootstrap 95%.",
            "- **Team pace:** median corrected lap time on clean laps. Wear is compared like-for-like per compound.",
            f"- **Strategy lab:** exact search over stint lengths and compounds with the dry-race "
            f"two-compound rule, stint length capped at the oldest tyre age seen on each compound, "
            f"{s.pit_stop_loss_seconds:g}s pit loss. Straight-line wear understates the end-of-life "
            "'cliff'; traffic, safety cars and undercuts are not modelled.",
            "",
        ]

    # ------------------------------------------------------------------
    # Bedrock Converse API
    # ------------------------------------------------------------------
    def _build_stats(self, result: AnalysisResult) -> dict:
        """Compact, JSON-safe statistics for the LLM — no raw lap rows."""
        deg = result.degradation
        lfl = self._like_for_like(deg)
        teammates = IdentityEnricher().compare_teammates(result.enriched, deg)
        fin = self._finishers(result)
        s = self.ml
        fit_cols = [
            "FullName", "Driver", "TeamName", "Compound", "DegradationPerLap",
            "SlopeCILow", "SlopeCIHigh", "R2Score",
        ]
        ranked = lfl.sort_values("_idx") if not lfl.empty else lfl
        return {
            "race": result.race.label(),
            "assumptions": {
                "fuel_penalty_s_per_kg": self.physics.fuel_time_penalty_s_per_kg,
                "fuel_penalty_sensitivity_range": [s.fuel_penalty_low, s.fuel_penalty_high],
                "pit_stop_loss_seconds": s.pit_stop_loss_seconds,
                "quick_lap_ratio": s.quick_lap_ratio,
                "min_r2": s.min_r2,
            },
            "lap_count": int(len(result.enriched)),
            "driver_count": int(result.enriched["Driver"].nunique())
            if "Driver" in result.enriched.columns
            else 0,
            "events": _records(result.events, ["Type", "Detail", "StartLap", "EndLap"], 12),
            "finishers_top10": _records(fin, ["Position", "Name", "Stops", "Strategy"], 10),
            "tyre_wear_kindest_5": _records(ranked, fit_cols, 5),
            "tyre_wear_hardest_5": _records(ranked.iloc[::-1] if not ranked.empty else ranked, fit_cols, 5),
            "teams": _records(
                result.team_summary,
                ["TeamName", "MedianPaceSeconds", "PaceRank", "DegradationIndex", "DegradationRank"],
                10,
            ),
            "teammate_duels": _records(
                teammates, ["TeamName", "DriverA", "DriverB", "PaceDeltaSeconds", "DegradationDelta"], 10
            ),
            "strategy_lab": _records(
                result.strategy,
                ["Stops", "Strategy", "DeltaToBestSeconds", "ExtraStopBreakevenPitLoss"],
            ),
        }

    def _build_prompt(self, result: AnalysisResult, stats: dict | None = None) -> str:
        """Prompt for the LLM: persona, rules, and the JSON stats."""
        stats = stats if stats is not None else self._build_stats(result)
        stats_json = json.dumps(stats, indent=2, default=str)
        return (
            "You are a Formula 1 journalist writing for casual fans who are NOT "
            "data scientists. Using ONLY the JSON stats below, write an engaging "
            "Markdown blog post about this race's tyre strategy story. Explain "
            "degradation in plain English (use analogies). Include sections: "
            "Headline, Race Story, Key Findings, Team Battle, Teammate Duels, "
            "Strategy Lab (explain the crossover), What the Charts Mean.\n\n"
            "Rules:\n"
            "- Quote decimal numbers EXACTLY as they appear in the JSON. Do NOT "
            "compute, average or round to new decimal values; do not invent any.\n"
            "- 'tyre_wear_*' lists are like-for-like within a compound; say so.\n"
            "- Mention that wear rates depend on the fuel assumption in 'assumptions'.\n\n"
            f"```json\n{stats_json}\n```"
        )

    def _generate_via_bedrock(self, result: AnalysisResult) -> str:
        """Call Amazon Bedrock Converse; reject text with numbers not in the stats."""
        import boto3

        stats = self._build_stats(result)
        client = boto3.client("bedrock-runtime", region_name=self.settings.region)
        response = client.converse(
            modelId=self.settings.model_id,
            messages=[{"role": "user", "content": [{"text": self._build_prompt(result, stats)}]}],
            inferenceConfig={"temperature": self.settings.temperature, "maxTokens": 2500},
        )

        message = response.get("output", {}).get("message", {})
        texts = [block["text"] for block in message.get("content", []) if "text" in block]
        if not texts:
            raise RuntimeError("Bedrock returned empty content")
        text = "\n".join(texts)

        bad = ungrounded_decimals(text, stats)
        if bad:
            raise BedrockGroundingError(
                f"LLM output contains {len(bad)} number(s) not in the stats: {bad[:5]}"
            )
        return text
