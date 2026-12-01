"""
DeltaPace :: Shared pure helpers
================================

Tiny, dependency-free helpers used by several layers (pipeline, models, report,
charts). They live at the top level — importing :mod:`src.pipeline` or
:mod:`src.models` pulls in heavy stacks and can create import cycles.
"""

from __future__ import annotations

import pandas as pd

COMPOUND_LETTER = {
    "SOFT": "S",
    "MEDIUM": "M",
    "HARD": "H",
    "INTERMEDIATE": "I",
    "WET": "W",
}


def compound_letter(compound: object) -> str:
    """Single-letter tyre code (S/M/H/I/W), ``?`` when unknown."""
    return COMPOUND_LETTER.get(str(compound).upper(), "?")


def display_name(full_name: object, driver: object) -> str:
    """Return a printable driver label, safe against NaN / ``pd.NA`` / blanks.

    ``full_name`` when it is a non-empty string, otherwise the driver code.
    (``value or fallback`` is NOT safe here: NaN is truthy and ``pd.NA`` raises.)
    """
    if isinstance(full_name, str) and full_name.strip():
        return full_name.strip()
    if isinstance(driver, str) and driver.strip():
        return driver.strip()
    return "Unknown"


def reliable_fits(degradation: pd.DataFrame) -> pd.DataFrame:
    """Rows of a degradation table that may be ranked / quoted.

    Uses the ``IsReliable`` column when present; frames without it (older
    artifacts, hand-built tests) are treated as fully reliable.
    """
    if degradation is None or degradation.empty:
        return pd.DataFrame() if degradation is None else degradation
    if "IsReliable" in degradation.columns:
        return degradation[degradation["IsReliable"].fillna(False).astype(bool)]
    return degradation


def is_missing(value: object) -> bool:
    """True for None / NaN / pd.NA (scalar check that never raises)."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def fmt(value: object, digits: int = 3, suffix: str = "") -> str:
    """Format a number for prose; ``n/a`` for missing values (never ``nan``)."""
    if is_missing(value):
        return "n/a"
    return f"{float(value):.{digits}f}{suffix}"
