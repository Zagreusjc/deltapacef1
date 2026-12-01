"""Strategy simulator: exactness, crossover behaviour and guard rails."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import MLSettings
from src.models.strategy import estimate_compound_params, simulate_strategies


def _params(rows):
    return pd.DataFrame(
        rows, columns=["Compound", "BasePaceSeconds", "DegradationPerLap", "MaxStintLaps", "FitCount"]
    )


MH = _params([("MEDIUM", 90.0, 0.06, 40, 3), ("HARD", 90.4, 0.03, 50, 3)])


def test_every_strategy_uses_two_compounds_and_covers_the_race():
    out = simulate_strategies(MH, 57, settings=MLSettings())
    assert not out.empty
    for r in out.itertuples():
        assert sum(r.StintLaps) == 57
        assert len(set(r.Compounds)) >= 2
        assert len(r.StintLaps) == r.Stops + 1
        assert min(r.StintLaps) >= MLSettings().min_stint_laps


def test_dp_matches_brute_force_for_one_stop():
    p = MH.set_index("Compound")
    best = np.inf
    for c1, c2 in (("MEDIUM", "HARD"), ("HARD", "MEDIUM")):
        for l1 in range(5, 53):
            l2 = 57 - l1
            if l2 < 5 or l1 > p.loc[c1, "MaxStintLaps"] or l2 > p.loc[c2, "MaxStintLaps"]:
                continue
            cost = sum(
                n * p.loc[c, "BasePaceSeconds"] + p.loc[c, "DegradationPerLap"] * n * (n + 1) / 2
                for c, n in ((c1, l1), (c2, l2))
            )
            best = min(best, cost)
    out = simulate_strategies(MH, 57, settings=MLSettings())
    one = out[out["Stops"] == 1].iloc[0]
    assert one["RaceTimeExclPitSeconds"] == pytest.approx(best)


def test_cheaper_pit_stops_favour_more_stops():
    cheap = simulate_strategies(MH, 57, settings=MLSettings(), pit_loss_seconds=5.0)
    dear = simulate_strategies(MH, 57, settings=MLSettings(), pit_loss_seconds=40.0)
    assert cheap.loc[cheap["DeltaToBestSeconds"] == 0, "Stops"].iloc[0] > \
        dear.loc[dear["DeltaToBestSeconds"] == 0, "Stops"].iloc[0]


def test_breakeven_pit_loss_is_the_true_crossover():
    out = simulate_strategies(MH, 57, settings=MLSettings())
    be = out.loc[out["Stops"] == 1, "ExtraStopBreakevenPitLoss"].iloc[0]
    assert be > 0
    just_below = simulate_strategies(MH, 57, settings=MLSettings(), pit_loss_seconds=be - 0.5)
    just_above = simulate_strategies(MH, 57, settings=MLSettings(), pit_loss_seconds=be + 0.5)
    t = lambda d, s: d.loc[d["Stops"] == s, "TotalSeconds"].iloc[0]  # noqa: E731
    assert t(just_below, 2) < t(just_below, 1)  # 2-stop wins when stops are cheap
    assert t(just_above, 2) > t(just_above, 1)  # 1-stop wins when stops are dear


def test_stint_cap_makes_short_strategies_infeasible():
    capped = _params([("MEDIUM", 90.0, 0.06, 20, 3), ("HARD", 90.4, 0.03, 20, 3)])
    out = simulate_strategies(capped, 57, settings=MLSettings())
    assert 0 not in out["Stops"].tolist() and 1 not in out["Stops"].tolist()  # 2x20 < 57
    assert out["Stops"].min() == 2


def test_single_driver_compound_is_ignored_when_others_exist():
    p = _params([("MEDIUM", 90.0, 0.06, 40, 3), ("HARD", 90.4, 0.03, 50, 3), ("SOFT", 80.0, 0.30, 13, 1)])
    out = simulate_strategies(p, 57, settings=MLSettings())
    assert all("SOFT" not in c for c in out["Compounds"])


def test_empty_or_unusable_input_returns_empty():
    assert simulate_strategies(pd.DataFrame(), 57).empty
    assert simulate_strategies(MH, 0).empty
    tiny = _params([("MEDIUM", 90.0, 0.06, 3, 3), ("HARD", 90.4, 0.03, 3, 3)])
    assert simulate_strategies(tiny, 57, settings=MLSettings()).empty


def test_compound_params_use_within_driver_offsets():
    """A fast driver who only ran MEDIUM must not make MEDIUM look quicker than HARD."""
    deg = pd.DataFrame(
        {
            "Driver": ["FAST", "A", "A", "B", "B"],
            "Compound": ["MEDIUM", "MEDIUM", "HARD", "MEDIUM", "HARD"],
            "BasePaceSeconds": [85.0, 90.0, 90.5, 90.2, 90.7],
            "DegradationPerLap": [0.06, 0.06, 0.03, 0.06, 0.03],
            "MaxTyreAge": [30, 30, 40, 30, 40],
            "IsReliable": [True] * 5,
        }
    )
    p = estimate_compound_params(deg).set_index("Compound")
    assert p.loc["HARD", "BasePaceSeconds"] - p.loc["MEDIUM", "BasePaceSeconds"] == pytest.approx(0.5, abs=0.01)
    assert p.loc["MEDIUM", "FitCount"] == 3
