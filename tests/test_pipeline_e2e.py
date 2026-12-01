"""End-to-end orchestrator + CLI tests using the synthetic race (no network)."""

from __future__ import annotations

from functools import partial

import pandas as pd
import pytest

import src.run as cli
from src.config import RaceContext
from src.pipeline.analysis import AnalysisPipeline, UnsupportedSessionError
from src.pipeline.ingest import SessionLoadError
from src.report.charts import generate_all_charts
from src.report.writer import ReportWriter
from tests.synthetic import FakeLoader

RACE = RaceContext(2023, "Monza", "R")


def _run(**kw):
    return AnalysisPipeline(loader_factory=partial(FakeLoader, **kw)).run(RACE)


def test_pipeline_produces_every_artifact():
    r = _run(sc_laps=(10, 11, 12))
    assert not r.degradation.empty and r.degradation["IsReliable"].any()
    assert not r.stints.empty and not r.pit_stops.empty
    assert set(r.events["Type"]) >= {"Safety Car", "Retirement"}
    assert not r.compound_params.empty and not r.strategy.empty
    assert r.team_summary["TeamName"].nunique() == 3
    assert r.enriched["FullName"].notna().all()
    assert not r.weather.empty


def test_pipeline_is_deterministic():
    a, b = _run(sc_laps=(10, 11, 12)), _run(sc_laps=(10, 11, 12))
    pd.testing.assert_frame_equal(a.degradation, b.degradation)
    assert ReportWriter().generate(a) == ReportWriter().generate(b)


def test_qualifying_is_rejected_before_any_download():
    created = []

    def factory(race):
        created.append(race)
        return FakeLoader(race)

    with pytest.raises(UnsupportedSessionError):
        AnalysisPipeline(loader_factory=factory).run(RaceContext(2023, "Monza", "Q"))
    assert created == []


def test_all_charts_are_written(tmp_path):
    r = _run(sc_laps=(10, 11, 12))
    paths = generate_all_charts(
        r.enriched, r.degradation, r.team_summary, tmp_path,
        stints=r.stints, events=r.events, strategy=r.strategy,
    )
    names = {p.name for p in paths}
    assert {"stint_timeline.png", "degradation_bars.png", "team_pace.png", "strategy_comparison.png"} <= names
    assert any(n.startswith("tyre_curves_") for n in names)
    assert all(p.stat().st_size > 5_000 for p in paths)


def _patch_cli(monkeypatch, tmp_path, loader):
    monkeypatch.setattr(cli, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(cli, "AnalysisPipeline", lambda: AnalysisPipeline(loader_factory=loader))


def test_cli_writes_report_charts_and_tables(monkeypatch, tmp_path, capsys):
    _patch_cli(monkeypatch, tmp_path, partial(FakeLoader, sc_laps=(10, 11, 12)))
    assert cli.main(["--year", "2023", "--gp", "Monza", "--session", "R"]) == 0
    out = tmp_path / "2023-monza-R"
    assert "DeltaPace Race Report" in (out / "report.md").read_text()
    assert len(list((out / "charts").glob("*.png"))) >= 5
    assert (out / "tables" / "strategy.csv").exists()
    assert "mock" in capsys.readouterr().out


def test_cli_no_charts_flag(monkeypatch, tmp_path):
    _patch_cli(monkeypatch, tmp_path, FakeLoader)
    assert cli.main(["--session", "R", "--no-charts"]) == 0
    assert not (tmp_path / "2023-bahrain-R" / "charts").exists()


def test_cli_rejects_qualifying_with_exit_2(monkeypatch, tmp_path):
    _patch_cli(monkeypatch, tmp_path, FakeLoader)
    assert cli.main(["--session", "Q"]) == 2


def test_cli_reports_load_failure_with_exit_1(monkeypatch, tmp_path):
    class Boom:
        def __init__(self, race): ...
        def load(self, **_):
            raise SessionLoadError("no network")

    _patch_cli(monkeypatch, tmp_path, Boom)
    assert cli.main(["--session", "R"]) == 1
