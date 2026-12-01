"""
DeltaPace :: Lap-quality filtering
==================================

One definition of a *representative racing lap*, shared by the feature layer
(which stores it as ``IsRepresentative``), the regression model, and the team
aggregations. It lives in its own top-level module (no package-level imports)
so any layer can use it without creating import cycles.
"""

from __future__ import annotations

import pandas as pd

from src.config import ML_SETTINGS, MLSettings


def lap_quality_mask(df: pd.DataFrame, settings: MLSettings = ML_SETTINGS) -> pd.Series:
    """Boolean mask of *representative racing laps* suitable for pace/wear models.

    A lap qualifies when it is a real timed lap AND (per ``settings``):

    * ``green_flag_only``  — ``TrackStatus == "1"`` (no yellow / SC / VSC / red)
    * ``exclude_pit_laps`` — no ``PitInTime`` / ``PitOutTime`` (in- and out-laps)
    * ``exclude_first_lap``— not lap 1 (standing start, traffic)
    * ``require_accurate_laps`` — FastF1 ``IsAccurate`` is not False
    * ``quick_lap_ratio``  — within e.g. 107 % of the fastest clean lap

    Columns that are absent are simply not used, so this works on partial
    frames (tests, older FastF1 versions).
    """
    mask = pd.Series(True, index=df.index)

    if "LapTimeSeconds" in df.columns:
        mask &= df["LapTimeSeconds"].notna()

    if settings.green_flag_only and "TrackStatus" in df.columns:
        mask &= df["TrackStatus"].astype(str).str.strip().eq("1")

    if settings.exclude_pit_laps:
        for col in ("PitInTime", "PitOutTime"):
            if col in df.columns:
                mask &= df[col].isna()

    if settings.exclude_first_lap and "LapNumber" in df.columns:
        mask &= df["LapNumber"] != 1

    if settings.require_accurate_laps and "IsAccurate" in df.columns:
        mask &= df["IsAccurate"].fillna(True).astype(bool)

    if settings.quick_lap_ratio and "LapTimeSeconds" in df.columns and mask.any():
        fastest = df.loc[mask, "LapTimeSeconds"].min()
        mask &= df["LapTimeSeconds"] <= fastest * settings.quick_lap_ratio

    return mask
