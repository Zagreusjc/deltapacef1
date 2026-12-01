"""SessionLoader tests with a fake FastF1 (no network)."""

from __future__ import annotations

import fastf1
import pandas as pd
import pytest

from src.config import RaceContext
from src.pipeline import ingest
from src.pipeline.ingest import SessionLoader, SessionLoadError
from tests.synthetic import make_race


class DataNotLoadedError(Exception):
    """Stand-in for FastF1's DataNotLoadedError.

    Its import path differs between FastF1 releases (it is not importable from
    ``fastf1.core`` in newer 3.x), and SessionLoader deliberately catches plain
    ``Exception`` so it does not depend on that internal. The tests mirror that.
    """


class FakeSession:
    """Mimics fastf1.core.Session closely enough for SessionLoader."""

    def __init__(self, *, laps=None, results=None, weather=None, laps_error=None,
                 results_error=None, weather_error=None):
        self._laps, self._results, self._weather = laps, results, weather
        self._laps_error, self._results_error, self._weather_error = laps_error, results_error, weather_error
        self.event = {"EventName": "Fake Grand Prix"}
        self.loaded_with = None

    def load(self, **kwargs):
        self.loaded_with = kwargs  # FastF1 itself never raises here when streams fail

    @property
    def laps(self):
        if self._laps_error:
            raise self._laps_error
        return self._laps

    @property
    def results(self):
        if self._results_error:
            raise self._results_error
        return self._results

    @property
    def weather_data(self):
        if self._weather_error:
            raise self._weather_error
        return self._weather


@pytest.fixture()
def patch_fastf1(monkeypatch, tmp_path):
    monkeypatch.setattr(fastf1.Cache, "enable_cache", lambda *_a, **_k: None)

    def install(session):
        monkeypatch.setattr(ingest.fastf1, "get_session", lambda *_a, **_k: session)
        return SessionLoader(RaceContext(2023, "Monza", "R"), cache_dir=tmp_path / "cache")

    return install


def _raw_laps():
    laps, _, _ = make_race()
    return laps[["Driver", "Team", "LapNumber", "LapTime", "Stint", "Compound", "TyreLife",
                 "PitInTime", "PitOutTime", "TrackStatus", "IsAccurate", "Time"]]


def test_constructing_a_loader_has_no_side_effects(tmp_path):
    cache = tmp_path / "never-created"
    SessionLoader(RaceContext(), cache_dir=cache)
    assert not cache.exists()


def test_load_success_converts_lap_times_and_cleans_results(patch_fastf1):
    _, weather, results = make_race()
    raw_results = results.rename(columns={"Driver": "Abbreviation"})
    session = FakeSession(laps=_raw_laps(), results=raw_results, weather=weather)
    loader = patch_fastf1(session).load()
    assert "LapTimeSeconds" in loader.laps.columns
    assert loader.laps["LapTimeSeconds"].notna().all()
    assert "Driver" in loader.results.columns  # Abbreviation harmonised
    assert {"AirTemp", "TrackTemp"}.issubset(loader.weather.columns)
    assert session.loaded_with["telemetry"] is False


def test_stream_failure_becomes_session_load_error(patch_fastf1):
    """Was: a raw DataNotLoadedError escaped because FastF1 only fails on access."""
    session = FakeSession(laps_error=DataNotLoadedError("laps not loaded"))
    with pytest.raises(SessionLoadError) as err:
        patch_fastf1(session).load()
    assert "network" in str(err.value).lower()


def test_empty_laps_is_a_load_error(patch_fastf1):
    session = FakeSession(laps=pd.DataFrame(), results=pd.DataFrame(), weather=pd.DataFrame())
    with pytest.raises(SessionLoadError):
        patch_fastf1(session).load()


def test_missing_results_and_weather_degrade_gracefully(patch_fastf1):
    session = FakeSession(
        laps=_raw_laps(),
        results_error=DataNotLoadedError("no results"),
        weather_error=DataNotLoadedError("no weather"),
    )
    loader = patch_fastf1(session).load()
    assert loader.results.empty
    assert loader.weather.empty
    assert len(loader.laps) > 0


def test_access_before_load_raises(tmp_path):
    with pytest.raises(SessionLoadError):
        _ = SessionLoader(RaceContext(), cache_dir=tmp_path).laps
