"""
DeltaPace :: End-to-End Analysis Orchestrator
=============================================

``AnalysisPipeline`` wires the deterministic batch flow:

    SessionLoader → FeatureEngineer → IdentityEnricher → TireDegradationModel
    → stints / events → team summary → strategy simulation

into a single :meth:`run` call that returns an :class:`AnalysisResult` bundle
ready for charting (:mod:`src.report.charts`) and narrative reporting
(:mod:`src.report.writer`).

This module deliberately contains **no** LLM or plotting logic — it is pure
data orchestration so the same result object can feed a CLI, a future Streamlit
dashboard, or an AWS Lambda handler without rewrites.
"""

from __future__ import annotations

import logging
from typing import Callable

from src.config import ML_SETTINGS, MLSettings, RaceContext
from src.models.regression import TireDegradationModel
from src.models.strategy import estimate_compound_params, simulate_strategies
from src.pipeline.features import FeatureEngineer
from src.pipeline.identity import IdentityEnricher
from src.pipeline.ingest import SessionLoader
from src.pipeline.result import AnalysisResult
from src.pipeline.stints import build_pit_stops, build_stint_table, detect_events
from src.storage.s3 import S3ArtifactStore

__all__ = ["AnalysisPipeline", "AnalysisResult", "UnsupportedSessionError"]

logger = logging.getLogger(__name__)


class UnsupportedSessionError(ValueError):
    """Raised for sessions the tyre-wear model is not valid for (FP/Quali)."""


class AnalysisPipeline:
    """Run ingest → features → identity → regression → strategy for one session.

    Dependencies are injectable for unit tests; defaults use production classes.
    ``loader_factory`` builds the object that supplies ``laps`` / ``weather`` /
    ``results`` (defaults to :class:`SessionLoader`).
    """

    def __init__(
        self,
        feature_engineer: FeatureEngineer | None = None,
        identity: IdentityEnricher | None = None,
        model: TireDegradationModel | None = None,
        *,
        settings: MLSettings = ML_SETTINGS,
        loader_factory: Callable[[RaceContext], SessionLoader] | None = None,
    ) -> None:
        self._settings = settings
        self._features = feature_engineer or FeatureEngineer(settings=settings)
        self._identity = identity or IdentityEnricher()
        self._model = model or TireDegradationModel(settings=settings)
        self._loader_factory = loader_factory or SessionLoader

    def run(
        self,
        race: RaceContext,
        *,
        with_telemetry: bool = False,
        upload: bool = False,
        store: S3ArtifactStore | None = None,
    ) -> AnalysisResult:
        """Execute the full analysis chain and optionally upload artifacts to S3.

        Parameters
        ----------
        race:
            Which session to analyse (Race or Sprint only).
        with_telemetry:
            Forwarded to :meth:`SessionLoader.load` (off by default).
        upload:
            When True, upload CSV artifacts via ``store`` (no-op if S3 disabled).
        store:
            S3 client wrapper; defaults to a fresh :class:`S3ArtifactStore`.

        Raises
        ------
        UnsupportedSessionError
            If ``race.session`` is not a Race/Sprint.
        SessionLoadError
            If FastF1 cannot supply the session.
        """
        label = race.label()
        if not race.is_race_like():
            raise UnsupportedSessionError(
                f"Session {race.session!r} is not supported: the tyre-degradation "
                "model assumes a race fuel burn-down. Use 'R' (race) or 'S' (sprint)."
            )
        logger.info("Starting analysis pipeline for %s", label)

        # --- Stage 1: ingest ------------------------------------------------
        logger.info("[%s] Stage 1/6 — loading session data", label)
        loader = self._loader_factory(race).load(with_telemetry=with_telemetry)
        laps, weather, results = loader.laps, loader.weather, loader.results
        logger.info("[%s] Loaded %d laps", label, len(laps))

        # --- Stage 2: feature engineering -----------------------------------
        logger.info("[%s] Stage 2/6 — engineering features", label)
        features = self._features.transform(laps, weather)
        if "IsRepresentative" in features.columns:
            logger.info(
                "[%s] %d of %d laps are representative racing laps",
                label,
                int(features["IsRepresentative"].sum()),
                len(features),
            )

        # --- Stage 3: identity enrichment -----------------------------------
        logger.info("[%s] Stage 3/6 — enriching driver/team identity", label)
        enriched = self._identity.enrich_laps(features, results)

        # --- Stage 4: degradation modelling ---------------------------------
        logger.info("[%s] Stage 4/6 — fitting tyre degradation models", label)
        degradation = self._model.fit(enriched)
        n_reliable = int(degradation["IsReliable"].sum()) if "IsReliable" in degradation else 0
        logger.info(
            "[%s] Fit %d degradation row(s), %d reliable", label, len(degradation), n_reliable
        )

        # --- Stage 5: story skeleton + team summary -------------------------
        logger.info("[%s] Stage 5/6 — stints, events, team summary", label)
        stints = build_stint_table(enriched)
        pit_stops = build_pit_stops(stints)
        events = detect_events(laps, weather, results)
        team_summary = self._identity.build_team_summary(enriched, degradation)

        # --- Stage 6: strategy simulation -----------------------------------
        logger.info("[%s] Stage 6/6 — simulating strategies", label)
        compound_params = estimate_compound_params(degradation, enriched=enriched)
        race_laps = int(enriched["LapNumber"].max()) if "LapNumber" in enriched.columns else 0
        strategy = simulate_strategies(
            compound_params, race_laps, settings=self._settings
        )

        result = AnalysisResult(
            race=race,
            laps=laps,
            features=features,
            enriched=enriched,
            degradation=degradation,
            team_summary=team_summary,
            weather=weather,
            stints=stints,
            pit_stops=pit_stops,
            events=events,
            compound_params=compound_params,
            strategy=strategy,
        )

        if upload:
            s3 = store or S3ArtifactStore()
            logger.info("[%s] Uploading session artifacts to S3", label)
            s3.upload_session_artifacts(
                race,
                laps=laps,
                weather=weather,
                features=features,
                degradation=degradation,
                team_summary=team_summary,
                stints=stints,
                strategy=strategy,
            )

        logger.info("Analysis pipeline complete for %s", label)
        return result
