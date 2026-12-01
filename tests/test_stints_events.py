"""Stint table, pit stops, strategy strings and event detection."""

from __future__ import annotations

import pandas as pd

from src.pipeline.features import FeatureEngineer
from src.pipeline.identity import IdentityEnricher
from src.pipeline.stints import (
    build_pit_stops,
    build_stint_table,
    detect_events,
    strategy_string,
)
from tests.synthetic import make_race


def _enriched(**kw):
    laps, weather, results = make_race(**kw)
    feats = FeatureEngineer().transform(laps, weather)
    return laps, weather, results, IdentityEnricher().enrich_laps(feats, results)


def test_stint_table_matches_planned_strategies():
    _, _, _, enriched = _enriched()
    stints = build_stint_table(enriched)
    lec = stints[stints["Driver"] == "LEC"].sort_values("Stint")
    assert lec["Compound"].tolist() == ["SOFT", "HARD", "MEDIUM"]
    assert lec[["StartLap", "EndLap"]].values.tolist() == [[1, 14], [15, 36], [37, 57]]
    nor = stints[(stints["Driver"] == "NOR") & (stints["Stint"] == 1)].iloc[0]
    assert nor["StartTyreAge"] == 4  # started the race on a used set


def test_pit_stops_and_strategy_string():
    _, _, _, enriched = _enriched()
    stints = build_stint_table(enriched)
    stops = build_pit_stops(stints)
    assert (stops["Driver"] == "LEC").sum() == 2
    assert (stops["Driver"] == "VER").sum() == 1
    ver = strategy_string(stints[stints["Driver"] == "VER"])
    assert ver == "M 1-20 -> H 21-57"


def test_detects_safety_car_and_retirement():
    laps, weather, results, _ = _enriched(sc_laps=(10, 11, 12))
    events = detect_events(laps, weather, results)
    sc = events[events["Type"] == "Safety Car"].iloc[0]
    assert (sc["StartLap"], sc["EndLap"]) == (10, 12)
    dnf = events[events["Type"] == "Retirement"].iloc[0]
    assert "Piastri" in dnf["Detail"] and dnf["StartLap"] == 34


def test_no_events_on_a_quiet_race():
    laps, weather, results, _ = _enriched()
    results["Status"] = "Finished"
    assert detect_events(laps, weather, results).empty


def test_single_driver_yellow_is_not_a_race_event():
    laps, weather, results, _ = _enriched()
    laps.loc[(laps["Driver"] == "VER") & (laps["LapNumber"] == 20), "TrackStatus"] = "4"
    results["Status"] = "Finished"
    assert detect_events(laps, weather, results).empty


def test_rain_is_detected_and_mapped_to_laps():
    laps, weather, results, _ = _enriched()
    results["Status"] = "Finished"
    weather["Rainfall"] = (weather["Time"] > pd.Timedelta(seconds=95 * 30)) & (
        weather["Time"] < pd.Timedelta(seconds=95 * 35)
    )
    rain = detect_events(laps, weather, results).query("Type == 'Rain'").iloc[0]
    assert 28 <= rain["StartLap"] <= 32 and rain["EndLap"] >= rain["StartLap"]


def test_empty_inputs_are_safe():
    assert build_stint_table(pd.DataFrame()).empty
    assert build_pit_stops(pd.DataFrame()).empty
    assert detect_events(pd.DataFrame()).empty
