"""
DeltaPace :: Race Charts
========================

Pure functions that take analysis DataFrames and write PNG figures to disk.
Each function returns a list of saved file paths (empty when input is blank).

Designed for reuse by :mod:`src.run` today and a future Streamlit dashboard
tomorrow — no side effects beyond creating image files in ``out_dir``.

Charts
------
* ``degradation_bars``   — reliable per-driver wear rates with 95 % CI whiskers
* ``team_pace``          — gap to the fastest team (representative laps)
* ``tyre_curves_<c>``    — lap time vs tyre age per compound, with fitted lines
* ``stint_timeline``     — who ran which tyre when, with SC/VSC/red-flag shading
* ``strategy_comparison``— best 1/2/3-stop strategies vs the fastest
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend — safe for CI/servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.common import display_name, reliable_fits

logger = logging.getLogger(__name__)

# Pirelli-style compound colours.
COMPOUND_COLORS = {
    "SOFT": "#E10600",
    "MEDIUM": "#FFD400",
    "HARD": "#EDEDED",
    "INTERMEDIATE": "#43B02A",
    "WET": "#0067AD",
    "UNKNOWN": "#9A9A9A",
}
_EVENT_SHADE = {
    "Safety Car": "#FFB000",
    "Virtual Safety Car": "#FFD97A",
    "Red Flag": "#E10600",
}


def _parse_team_color(color: object, default: str = "#888888") -> str:
    """Normalise FastF1 hex colours (may omit leading ``#``; may be NaN/None)."""
    if color is None or not isinstance(color, str):
        return default
    text = color.strip()
    if not text:
        return default
    return text if text.startswith("#") else f"#{text}"


def _colors(df: pd.DataFrame) -> list[str]:
    if "TeamColor" not in df.columns:
        return ["#888888"] * len(df)
    return [_parse_team_color(c) for c in df["TeamColor"]]


def _ensure_dir(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved chart %s", path)
    return path


def plot_degradation_bars(degradation: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Horizontal bars: reliable degradation rate per driver+compound, team-coloured.

    Whiskers show the bootstrap 95 % confidence interval when available.
    Unreliable fits (low R² / non-positive slope) are not drawn.
    """
    if degradation.empty or "DegradationPerLap" not in degradation.columns:
        return []
    df = reliable_fits(degradation)
    if df.empty:
        return []

    out_dir = _ensure_dir(out_dir)
    df = df.copy()
    df["Label"] = [
        f"{display_name(r.get('FullName'), r['Driver'])} ({str(r.get('Compound', '?')).title()})"
        for _, r in df.iterrows()
    ]
    df = df.sort_values("DegradationPerLap", ascending=False)  # best at the top

    xerr = None
    if {"SlopeCILow", "SlopeCIHigh"}.issubset(df.columns) and df[["SlopeCILow", "SlopeCIHigh"]].notna().all().all():
        lo = (df["DegradationPerLap"] - df["SlopeCILow"]).clip(lower=0).to_numpy()
        hi = (df["SlopeCIHigh"] - df["DegradationPerLap"]).clip(lower=0).to_numpy()
        xerr = np.vstack([lo, hi])

    fig, ax = plt.subplots(figsize=(10, max(4, len(df) * 0.35)))
    ax.barh(df["Label"], df["DegradationPerLap"], color=_colors(df), xerr=xerr, ecolor="#333333", capsize=2)
    ax.set_xlabel("Seconds lost per lap of tyre age (whiskers: 95% CI)")
    ax.set_title("Tyre Degradation by Driver (reliable fits only)")
    ax.axvline(0, color="black", linewidth=0.5)
    fig.tight_layout()
    return [_save(fig, out_dir / "degradation_bars.png")]


def plot_team_pace(team_summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Bar chart of each team's gap to the fastest team's median fuel-corrected pace."""
    if team_summary.empty or "MedianPaceSeconds" not in team_summary.columns:
        return []
    df = team_summary.dropna(subset=["MedianPaceSeconds", "TeamName"]).sort_values("MedianPaceSeconds")
    if df.empty:
        return []

    out_dir = _ensure_dir(out_dir)
    gap = df["MedianPaceSeconds"] - df["MedianPaceSeconds"].min()
    fig, ax = plt.subplots(figsize=(10, max(4, len(df) * 0.4)))
    ax.barh(df["TeamName"], gap, color=_colors(df))
    ax.invert_yaxis()  # fastest on top
    ax.set_xlabel("Gap to fastest team, median fuel-corrected lap (seconds)")
    ax.set_title("Team Pace Comparison")
    fig.tight_layout()
    return [_save(fig, out_dir / "team_pace.png")]


def plot_tyre_curves(
    enriched: pd.DataFrame,
    out_dir: Path,
    degradation: pd.DataFrame | None = None,
) -> list[Path]:
    """Scatter of fuel-corrected lap time vs tyre age, one figure per compound.

    Only representative laps are plotted when the ``IsRepresentative`` flag is
    present (so safety-car laps do not distort the picture). If ``degradation``
    is supplied, each reliable fit is drawn as a line.
    """
    needed = {"FuelCorrectedLapTime", "TyreAge", "Compound", "Driver"}
    if enriched.empty or not needed.issubset(enriched.columns):
        return []

    df = enriched.dropna(subset=["FuelCorrectedLapTime", "TyreAge", "Compound"])
    if "IsRepresentative" in df.columns:
        df = df[df["IsRepresentative"].fillna(False).astype(bool)]
    df = df[~df["Compound"].astype(str).str.upper().isin({"INTERMEDIATE", "WET"})]
    if df.empty:
        return []

    out_dir = _ensure_dir(out_dir)
    fits = reliable_fits(degradation) if degradation is not None and not degradation.empty else None
    if fits is not None and not {"Driver", "Compound", "BasePaceSeconds", "DegradationPerLap"}.issubset(fits.columns):
        fits = None  # partial frame (older artifact): scatter only, no fitted lines
    saved: list[Path] = []

    for compound in sorted(df["Compound"].astype(str).unique()):
        subset = df[df["Compound"].astype(str) == compound]
        fig, ax = plt.subplots(figsize=(10, 6))
        n_drivers = subset["Driver"].nunique()
        for driver, group in subset.groupby("Driver"):
            first = group.iloc[0]
            color = _parse_team_color(first.get("TeamColor"))
            label = display_name(first.get("FullName"), driver)
            ax.scatter(group["TyreAge"], group["FuelCorrectedLapTime"], s=12, alpha=0.5, color=color, label=label)
            if fits is not None:
                f = fits[(fits["Driver"] == driver) & (fits["Compound"].astype(str) == compound)]
                if not f.empty:
                    ages = np.array([group["TyreAge"].min(), group["TyreAge"].max()], dtype=float)
                    ax.plot(
                        ages,
                        f.iloc[0]["BasePaceSeconds"] + f.iloc[0]["DegradationPerLap"] * ages,
                        color=color,
                        linewidth=1.5,
                    )

        ax.set_xlabel("Tyre age (laps on this set)")
        ax.set_ylabel("Fuel-corrected lap time (seconds)")
        ax.set_title(f"Tyre Wear Curves — {compound.title()} (clean laps)")
        if n_drivers <= 12:
            ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        safe = str(compound).lower().replace(" ", "_")
        saved.append(_save(fig, out_dir / f"tyre_curves_{safe}.png"))

    return saved


def plot_stint_timeline(
    stints: pd.DataFrame,
    out_dir: Path,
    events: pd.DataFrame | None = None,
) -> list[Path]:
    """Strategy timeline: one row per driver (finish order), bars coloured by compound."""
    if stints is None or stints.empty:
        return []

    out_dir = _ensure_dir(out_dir)
    drivers = (
        stints.groupby("Driver", as_index=False)
        .agg(Position=("Position", "first"), FullName=("FullName", "first"), Last=("EndLap", "max"))
        .sort_values(["Position", "Last", "Driver"], ascending=[True, False, True], na_position="last")
        .reset_index(drop=True)
    )
    row_of = {d: i for i, d in enumerate(drivers["Driver"])}

    fig, ax = plt.subplots(figsize=(11, max(4, len(drivers) * 0.38)))
    if events is not None and not events.empty:
        for e in events.itertuples():
            shade = _EVENT_SHADE.get(e.Type)
            if shade and pd.notna(e.StartLap) and pd.notna(e.EndLap):
                ax.axvspan(e.StartLap - 0.5, e.EndLap + 0.5, color=shade, alpha=0.25, zorder=0)

    for s in stints.itertuples():
        color = COMPOUND_COLORS.get(str(s.Compound).upper(), COMPOUND_COLORS["UNKNOWN"])
        y = row_of[s.Driver]
        ax.barh(y, s.Laps, left=s.StartLap - 0.5, height=0.7, color=color, edgecolor="#222222", linewidth=0.6, zorder=2)

    ax.set_yticks(range(len(drivers)))
    ax.set_yticklabels(
        [
            f"{'P' + str(int(r.Position)) + ' ' if pd.notna(r.Position) else ''}{display_name(r.FullName, r.Driver)}"
            for r in drivers.itertuples()
        ],
        fontsize=8,
    )
    ax.invert_yaxis()
    ax.set_xlabel("Lap")
    ax.set_title("Tyre Strategy Timeline (finish order)")
    handles = [
        Patch(facecolor=COMPOUND_COLORS[c], edgecolor="#222222", label=c.title())
        for c in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")
        if c in set(stints["Compound"].astype(str).str.upper())
    ]
    if events is not None and not events.empty:
        for kind, shade in _EVENT_SHADE.items():
            if kind in set(events["Type"]):
                handles.append(Patch(facecolor=shade, alpha=0.4, label=kind))
    if handles:
        ax.legend(handles=handles, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=len(handles))
    fig.tight_layout()
    return [_save(fig, out_dir / "stint_timeline.png")]


def plot_strategy_comparison(strategy: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Bars of each stop-count's best strategy: time lost vs the fastest option."""
    if strategy is None or strategy.empty or "DeltaToBestSeconds" not in strategy.columns:
        return []

    out_dir = _ensure_dir(out_dir)
    labels = [f"{int(r.Stops)}-stop\n{r.Strategy}" for r in strategy.itertuples()]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = ["#2E8B57" if d == 0 else "#888888" for d in strategy["DeltaToBestSeconds"]]
    ax.bar(labels, strategy["DeltaToBestSeconds"], color=colors)
    ax.set_ylabel("Race time vs fastest strategy (seconds)")
    ax.set_title("Strategy Lab — best strategy per number of stops")
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    return [_save(fig, out_dir / "strategy_comparison.png")]


def generate_all_charts(
    enriched: pd.DataFrame,
    degradation: pd.DataFrame,
    team_summary: pd.DataFrame,
    out_dir: Path,
    *,
    stints: pd.DataFrame | None = None,
    events: pd.DataFrame | None = None,
    strategy: pd.DataFrame | None = None,
) -> list[Path]:
    """Convenience wrapper — run all chart functions and return combined paths."""
    paths: list[Path] = []
    paths.extend(plot_stint_timeline(stints, out_dir, events) if stints is not None else [])
    paths.extend(plot_degradation_bars(degradation, out_dir))
    paths.extend(plot_team_pace(team_summary, out_dir))
    paths.extend(plot_tyre_curves(enriched, out_dir, degradation))
    paths.extend(plot_strategy_comparison(strategy, out_dir) if strategy is not None else [])
    return paths
