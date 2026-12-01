"""
DeltaPace :: Analysis result container
======================================

``AnalysisResult`` lives in its own module (no FastF1 / boto3 imports) so the
report and chart layers can depend on it without dragging in the ingestion
stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.config import RaceContext


def _empty() -> pd.DataFrame:
    return pd.DataFrame()


@dataclass
class AnalysisResult:
    """Container for every DataFrame produced by a single pipeline run.

    The first six fields are the original contract; the rest default to empty
    frames so older call sites (and tests) keep working.
    """

    race: RaceContext
    laps: pd.DataFrame
    features: pd.DataFrame
    enriched: pd.DataFrame
    degradation: pd.DataFrame
    team_summary: pd.DataFrame
    weather: pd.DataFrame = field(default_factory=_empty)
    stints: pd.DataFrame = field(default_factory=_empty)  # one row per tyre stint
    pit_stops: pd.DataFrame = field(default_factory=_empty)  # one row per stop
    events: pd.DataFrame = field(default_factory=_empty)  # SC / VSC / red / rain / DNF
    compound_params: pd.DataFrame = field(default_factory=_empty)  # field-level pace + wear
    strategy: pd.DataFrame = field(default_factory=_empty)  # best strategy per stop count
