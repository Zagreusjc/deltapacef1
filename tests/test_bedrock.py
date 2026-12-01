"""Bedrock path with a fake client: grounding check, fallback, mode reporting."""

from __future__ import annotations

import boto3
import pytest

from src.config import BedrockSettings
from src.report.writer import ReportWriter, ungrounded_decimals
from tests.test_regressions_from_review import _fit
from tests.synthetic import make_race
from src.config import RaceContext
from src.pipeline.analysis import AnalysisResult
from src.pipeline.identity import IdentityEnricher
from src.pipeline.stints import build_stint_table, detect_events
from src.models.strategy import estimate_compound_params, simulate_strategies


@pytest.fixture()
def result():
    laps, weather, results = make_race(sc_laps=(10, 11, 12))
    feats, enriched, deg = _fit(laps, weather, results)
    stints = build_stint_table(enriched)
    params = estimate_compound_params(deg, enriched=enriched)
    return AnalysisResult(
        RaceContext(2023, "Monza", "R"), laps, feats, enriched, deg,
        IdentityEnricher().build_team_summary(enriched, deg),
        weather=weather, stints=stints, events=detect_events(laps, weather, results),
        compound_params=params, strategy=simulate_strategies(params, 57),
    )


class FakeBedrock:
    def __init__(self, text):
        self.text, self.calls = text, []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        return {"output": {"message": {"content": [{"text": self.text}]}}}


@pytest.fixture()
def live(monkeypatch):
    monkeypatch.setenv("DELTAPACE_MOCK_LLM", "false")
    monkeypatch.delenv("DELTAPACE_CI", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "y")


def _install(monkeypatch, client):
    monkeypatch.setattr(boto3, "client", lambda *_a, **_k: client)


def test_grounded_text_is_accepted(live, monkeypatch, result):
    writer = ReportWriter(BedrockSettings())
    stats = writer._build_stats(result)
    quoted = stats["strategy_lab"][0]["DeltaToBestSeconds"]
    client = FakeBedrock(f"# Race\nThe winner lost {quoted} seconds but led 12 laps.")
    _install(monkeypatch, client)
    md = writer.generate(result)
    assert md.startswith("# Race") and writer.last_mode == "bedrock"
    prompt = client.calls[0]["messages"][0]["content"][0]["text"]
    assert "Quote decimal numbers EXACTLY" in prompt and '"strategy_lab"' in prompt


def test_invented_numbers_trigger_fallback(live, monkeypatch, result):
    _install(monkeypatch, FakeBedrock("Verstappen gained 7.77 seconds per lap!"))
    writer = ReportWriter(BedrockSettings())
    md = writer.generate(result)
    assert "DeltaPace Race Report" in md  # the offline template
    assert writer.last_mode.startswith("mock (bedrock fallback: BedrockGroundingError")


def test_api_failure_falls_back_and_says_so(live, monkeypatch, result):
    class Down:
        def converse(self, **_):
            raise RuntimeError("throttled")

    _install(monkeypatch, Down())
    writer = ReportWriter(BedrockSettings())
    assert "DeltaPace Race Report" in writer.generate(result)
    assert "fallback" in writer.last_mode


def test_mock_mode_never_calls_boto3(monkeypatch, result):
    monkeypatch.setenv("DELTAPACE_MOCK_LLM", "true")
    monkeypatch.setattr(boto3, "client", lambda *_a, **_k: pytest.fail("boto3 used in mock mode"))
    writer = ReportWriter(BedrockSettings())
    writer.generate(result)
    assert writer.last_mode == "mock"


def test_prompt_contains_no_raw_lap_rows(result):
    prompt = ReportWriter(BedrockSettings())._build_prompt(result)
    assert "FuelCorrectedLapTime" not in prompt and "LapTimeSeconds" not in prompt
    assert len(prompt) < 20_000


def test_ungrounded_decimals_respects_printed_precision():
    stats = {"a": 0.0456, "b": [1.2, {"c": 90.1234}]}
    assert ungrounded_decimals("0.046 and 1.2 and 90.12 and 5", stats) == []
    assert ungrounded_decimals("it was 3.14", stats) == ["3.14"]
