"""One test per defect found in the repository review (kept as a regression guard).

Numbers in the docstrings come from the original probe: with 3 safety-car laps
the unfiltered model reported MEDIUM wear of 0.24 and 0.58 s/lap for true 0.06.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import AWSSettings, BedrockSettings, MLSettings, RaceContext
from src.models.regression import TireDegradationModel
from src.pipeline.analysis import AnalysisResult
from src.pipeline.features import FeatureEngineer
from src.pipeline.identity import IdentityEnricher
from src.report.writer import ReportWriter
from tests.synthetic import make_race

SC = (10, 11, 12)


def _fit(laps, weather, results, **ml):
    settings = MLSettings(**ml) if ml else MLSettings()
    feats = FeatureEngineer(settings=settings).transform(laps, weather)
    enriched = IdentityEnricher().enrich_laps(feats, results)
    model = TireDegradationModel(settings=settings)
    return feats, enriched, model.fit(enriched)


def test_safety_car_laps_do_not_inflate_wear():
    laps, weather, results = make_race(sc_laps=SC)
    _, _, deg = _fit(laps, weather, results)
    medium = deg[deg["Compound"] == "MEDIUM"]
    assert len(medium) >= 4
    # true MEDIUM wear is 0.06 s/lap; bug produced 0.24 / 0.58
    assert medium["DegradationPerLap"].between(0.03, 0.09).all()
    assert (medium["R2Score"] > 0.5).all()


def test_unfiltered_laps_would_have_been_wrong():
    """Guard that the scenario really is hostile: disabling the filters breaks it."""
    laps, weather, results = make_race(sc_laps=SC)
    loose = dict(
        green_flag_only=False,
        exclude_pit_laps=False,
        exclude_first_lap=False,
        quick_lap_ratio=0.0,
        require_accurate_laps=False,
        min_r2=0.0,
    )
    _, _, deg = _fit(laps, weather, results, **loose)
    assert deg["DegradationPerLap"].max() > 0.15


def test_fuel_assumption_sensitivity_band_brackets_truth():
    laps, weather, results = make_race(true_fuel=0.03)
    _, _, deg = _fit(laps, weather, results)
    row = deg[(deg["Driver"] == "VER") & (deg["Compound"] == "HARD")].iloc[0]
    assert row["DegradationLow"] < row["DegradationPerLap"] < row["DegradationHigh"]
    assert row["DegradationHigh"] - row["DegradationLow"] > 0.02  # the band is wide: be honest


def test_bootstrap_ci_contains_true_slope_and_is_deterministic():
    laps, weather, results = make_race(noise=0.1)
    _, _, d1 = _fit(laps, weather, results)
    _, _, d2 = _fit(laps, weather, results)
    pd.testing.assert_frame_equal(d1, d2)
    row = d1[(d1["Driver"] == "VER") & (d1["Compound"] == "MEDIUM")].iloc[0]
    assert row["SlopeCILow"] < 0.06 < row["SlopeCIHigh"]


def test_negative_or_noisy_slope_is_not_reliable():
    laps, weather, results = make_race(deg={"SOFT": 0.0, "MEDIUM": 0.0, "HARD": 0.0}, true_fuel=0.02, noise=0.2)
    _, _, deg = _fit(laps, weather, results)
    assert not deg["IsReliable"].all()


def test_pace_is_measured_on_clean_laps_only():
    laps, weather, results = make_race(sc_laps=SC)
    _, enriched, _ = _fit(laps, weather, results)
    pace = IdentityEnricher().aggregate_team_pace(enriched)
    assert pace["MedianPaceSeconds"].between(88, 93).all()


def test_roll5_is_per_driver_not_across_interleaved_rows():
    laps, weather, _ = make_race()
    feats = FeatureEngineer().transform(laps, weather)
    ver = feats[feats["Driver"] == "VER"].sort_values("LapNumber").dropna(subset=["TrackTemp"])
    expected = ver["TrackTemp"].rolling(5, min_periods=1).mean()
    np.testing.assert_allclose(ver["TrackTempRoll5"].to_numpy(), expected.to_numpy())


def test_report_survives_missing_results_identity():
    """Was: TypeError 'boolean value of NA is ambiguous'."""
    laps, weather, results = make_race(with_results=False)
    feats, enriched, deg = _fit(laps, weather, results)
    assert enriched["FullName"].notna().all()  # falls back to the driver code
    result = AnalysisResult(RaceContext(), laps, feats, enriched, deg,
                            IdentityEnricher().build_team_summary(enriched, deg))
    md = ReportWriter(BedrockSettings()).generate(result)
    assert "nan" not in md.lower().replace("finan", "")


def test_report_never_prints_nan_for_missing_names_or_gaps():
    laps, weather, results = make_race()
    results.loc[results["Driver"] == "VER", "FullName"] = np.nan
    feats, enriched, deg = _fit(laps, weather, results)
    deg = deg[deg["Driver"] != "PER"]  # RB pair loses a teammate fit -> NaN gap
    result = AnalysisResult(RaceContext(), laps, feats, enriched, deg,
                            IdentityEnricher().build_team_summary(enriched, deg))
    md = ReportWriter(BedrockSettings()).generate(result)
    assert "nan" not in md.lower()


def test_teammate_degradation_compares_common_compounds_only():
    laps, weather, results = make_race()
    _, enriched, deg = _fit(laps, weather, results)
    tm = IdentityEnricher().compare_teammates(enriched, deg)
    # LEC ran S/H/M, SAI ran M/H -> compared on M and H only; delta is finite
    ferrari = tm[tm["TeamName"] == "Ferrari"].iloc[0]
    assert np.isfinite(ferrari["DegradationDelta"])


def test_team_degradation_is_normalised_per_compound():
    deg = pd.DataFrame(
        {
            "Driver": ["A", "B", "C", "D"],
            "TeamName": ["T1", "T1", "T2", "T2"],
            "TeamColor": ["111111"] * 4,
            "Compound": ["SOFT", "SOFT", "HARD", "HARD"],
            "DegradationPerLap": [0.10, 0.10, 0.03, 0.03],
            "IsReliable": [True] * 4,
        }
    )
    team = IdentityEnricher().aggregate_team_degradation(deg).set_index("TeamName")
    # raw seconds would make T1 look 3x worse; like-for-like both are average.
    assert team.loc["T1", "DegradationIndex"] == pytest.approx(1.0)
    assert team.loc["T2", "DegradationIndex"] == pytest.approx(1.0)


def test_use_s3_false_really_disables(monkeypatch):
    monkeypatch.setenv("DELTAPACE_S3_BUCKET", "b")
    monkeypatch.setenv("DELTAPACE_USE_S3", "false")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "y")
    assert AWSSettings().use_s3 is False


def test_live_bedrock_needs_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("DELTAPACE_MOCK_LLM", raising=False)
    monkeypatch.delenv("DELTAPACE_CI", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "y")
    assert BedrockSettings().mock_mode is True  # unset => offline (README default)
    monkeypatch.setenv("DELTAPACE_MOCK_LLM", "false")
    assert BedrockSettings().mock_mode is False
    monkeypatch.setenv("DELTAPACE_CI", "true")
    assert BedrockSettings().mock_mode is True


def test_qualifying_is_not_a_race_like_session():
    assert RaceContext(2023, "Monza", "Q").is_race_like() is False
    assert RaceContext(2023, "Monza", "race").session == "R"
    assert RaceContext(2023, "Monza", "Sprint").is_race_like() is True
