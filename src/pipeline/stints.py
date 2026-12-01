"""
DeltaPace :: Stints, pit stops and race events
==============================================

Turns the lap table into the *story skeleton* of a race:

* :func:`build_stint_table` — one row per (driver, tyre stint)
* :func:`build_pit_stops`   — one row per stop (lap + compound change)
* :func:`detect_events`     — safety cars, VSCs, red flags, rain, retirements
* :func:`strategy_string`   — ``"M 1-20 -> H 21-57"`` style summaries

All functions are pure (DataFrames in, DataFrames out) and tolerate missing
columns, so they work on partial frames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import compound_letter  # noqa: F401 (re-exported for callers)

STINT_COLUMNS = [
    "Driver",
    "FullName",
    "TeamName",
    "TeamColor",
    "Position",
    "Stint",
    "Compound",
    "StartLap",
    "EndLap",
    "Laps",
    "StartTyreAge",
]
EVENT_COLUMNS = ["Type", "Detail", "StartLap", "EndLap"]

# Share of the field that must report a track status on a lap for it to count as
# a race-wide event (guards against one driver's odd flag).
_FIELD_SHARE = 0.25


def build_stint_table(enriched: pd.DataFrame) -> pd.DataFrame:
    """One row per (Driver, Stint) with compound, lap range and tyre age at start."""
    needed = {"Driver", "Stint", "LapNumber"}
    if enriched.empty or not needed.issubset(enriched.columns):
        return pd.DataFrame(columns=STINT_COLUMNS)

    df = enriched.dropna(subset=["Driver", "Stint", "LapNumber"]).copy()
    if df.empty:
        return pd.DataFrame(columns=STINT_COLUMNS)
    if "Compound" not in df.columns:
        df["Compound"] = "UNKNOWN"
    df["Compound"] = df["Compound"].fillna("UNKNOWN").astype(str).str.upper()
    df = df.sort_values(["Driver", "Stint", "LapNumber"])

    def first_of(col: str):
        return (col, "first") if col in df.columns else ("Driver", "first")

    grouped = df.groupby(["Driver", "Stint"], as_index=False).agg(
        FullName=first_of("FullName"),
        TeamName=first_of("TeamName"),
        TeamColor=first_of("TeamColor"),
        Position=("Position", "first") if "Position" in df.columns else ("Driver", "size"),
        Compound=("Compound", lambda s: s.mode().iloc[0]),
        StartLap=("LapNumber", "min"),
        EndLap=("LapNumber", "max"),
        Laps=("LapNumber", "count"),
        StartTyreAge=("TyreAge", "first") if "TyreAge" in df.columns else ("LapNumber", "min"),
    )
    if "Position" not in df.columns:
        grouped["Position"] = np.nan
    grouped["StartLap"] = grouped["StartLap"].astype(int)
    grouped["EndLap"] = grouped["EndLap"].astype(int)
    grouped["Stint"] = grouped["Stint"].astype(int)
    return grouped[STINT_COLUMNS].sort_values(["Driver", "Stint"]).reset_index(drop=True)


def build_pit_stops(stints: pd.DataFrame) -> pd.DataFrame:
    """One row per pit stop, inferred from consecutive stints of a driver."""
    cols = ["Driver", "FullName", "Lap", "FromCompound", "ToCompound"]
    if stints.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for driver, g in stints.sort_values("Stint").groupby("Driver"):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            rows.append(
                {
                    "Driver": driver,
                    "FullName": g.loc[i, "FullName"],
                    "Lap": int(g.loc[i - 1, "EndLap"]),
                    "FromCompound": g.loc[i - 1, "Compound"],
                    "ToCompound": g.loc[i, "Compound"],
                }
            )
    return pd.DataFrame(rows, columns=cols)


def strategy_string(driver_stints: pd.DataFrame) -> str:
    """``"M 1-20 -> H 21-57"`` for one driver's stints (ordered by stint)."""
    parts = [
        f"{compound_letter(r.Compound)} {int(r.StartLap)}-{int(r.EndLap)}"
        for r in driver_stints.sort_values("Stint").itertuples()
    ]
    return " -> ".join(parts)


def _runs(laps: list[int]) -> list[tuple[int, int]]:
    """Collapse sorted lap numbers into consecutive (start, end) runs."""
    runs: list[tuple[int, int]] = []
    for lap in sorted(set(laps)):
        if runs and lap == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], lap)
        else:
            runs.append((lap, lap))
    return runs


def detect_events(
    laps: pd.DataFrame,
    weather: pd.DataFrame | None = None,
    results: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Detect race-wide events from track status, weather and results.

    FastF1 ``TrackStatus`` is a string of status digits for the lap:
    ``2`` yellow, ``4`` safety car, ``5`` red flag, ``6``/``7`` VSC.
    """
    rows: list[dict] = []

    if not laps.empty and {"TrackStatus", "LapNumber", "Driver"}.issubset(laps.columns):
        n_drivers = max(laps["Driver"].nunique(), 1)
        status = laps.dropna(subset=["TrackStatus", "LapNumber"]).copy()
        status["TrackStatus"] = status["TrackStatus"].astype(str)

        def laps_with(chars: str) -> list[int]:
            hit = status[status["TrackStatus"].apply(lambda t: any(c in t for c in chars))]
            counts = hit.groupby("LapNumber")["Driver"].nunique()
            return [int(l) for l, c in counts.items() if c / n_drivers >= _FIELD_SHARE]

        red = laps_with("5")
        sc = [l for l in laps_with("4") if l not in red]
        vsc = [l for l in laps_with("67") if l not in sc and l not in red]
        for kind, lap_list in (
            ("Red Flag", red),
            ("Safety Car", sc),
            ("Virtual Safety Car", vsc),
        ):
            for start, end in _runs(lap_list):
                rows.append(
                    {
                        "Type": kind,
                        "Detail": f"{kind} on lap {start}" if start == end else f"{kind} laps {start}-{end}",
                        "StartLap": start,
                        "EndLap": end,
                    }
                )

    # Rain: any weather sample flagged Rainfall; map its time span to laps.
    if (
        weather is not None
        and not weather.empty
        and "Rainfall" in weather.columns
        and weather["Rainfall"].fillna(False).astype(bool).any()
    ):
        start_lap = end_lap = np.nan
        if "Time" in weather.columns and {"Time", "LapNumber"}.issubset(laps.columns):
            wet = weather[weather["Rainfall"].fillna(False).astype(bool)]["Time"].dropna()
            if len(wet):
                in_window = laps[(laps["Time"] >= wet.min()) & (laps["Time"] <= wet.max())]
                if not in_window.empty:
                    start_lap, end_lap = int(in_window["LapNumber"].min()), int(in_window["LapNumber"].max())
        rows.append(
            {
                "Type": "Rain",
                "Detail": "Rainfall recorded during the session",
                "StartLap": start_lap,
                "EndLap": end_lap,
            }
        )

    # Retirements: unclassified statuses ("Finished", "+1 Lap", "Lapped" are fine).
    if results is not None and not results.empty and {"Driver", "Status"}.issubset(results.columns):
        for r in results.itertuples():
            status_text = str(getattr(r, "Status", "") or "")
            if status_text.strip() == "" or status_text.lower() == "nan":
                continue
            if status_text.startswith("+") or status_text in {"Finished", "Lapped"}:
                continue
            last_lap = np.nan
            if not laps.empty and {"Driver", "LapNumber"}.issubset(laps.columns):
                mine = laps.loc[laps["Driver"] == r.Driver, "LapNumber"]
                if len(mine):
                    last_lap = int(mine.max())
            name = getattr(r, "FullName", None)
            label = name if isinstance(name, str) and name.strip() else r.Driver
            rows.append(
                {
                    "Type": "Retirement",
                    "Detail": f"{label} ({status_text})",
                    "StartLap": last_lap,
                    "EndLap": last_lap,
                }
            )

    out = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    return out.sort_values("StartLap", na_position="last").reset_index(drop=True)
