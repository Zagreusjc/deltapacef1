"""
DeltaPace :: CLI Entry Point
============================

Run the full offline-capable pipeline::

    python -m src.run --year 2023 --gp Monza --session R

Produces a Markdown report, PNG charts and CSV tables under
``reports/{slug}/``, optionally uploading artifacts to S3 when configured.

Exit codes: ``0`` success, ``1`` data could not be loaded, ``2`` invalid request
(e.g. a qualifying session, which the tyre-wear model does not support).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.config import (
    AWS_SETTINGS,
    DEFAULT_RACE,
    REPORTS_DIR,
    RaceContext,
    env_flag,
    slugify,
)
from src.pipeline.analysis import AnalysisPipeline, UnsupportedSessionError
from src.pipeline.ingest import SessionLoadError
from src.report.charts import generate_all_charts
from src.report.writer import ReportWriter
from src.storage.s3 import S3ArtifactStore

logger = logging.getLogger(__name__)


def _race_output_dir(race: RaceContext) -> Path:
    slug = f"{race.year}-{slugify(race.grand_prix)}-{race.session}"
    return REPORTS_DIR / slug


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DeltaPace — F1 tyre-strategy analysis pipeline",
    )
    parser.add_argument("--year", type=int, default=DEFAULT_RACE.year, help="Season year")
    parser.add_argument("--gp", default=str(DEFAULT_RACE.grand_prix), help="Grand Prix name or round")
    parser.add_argument("--session", default=DEFAULT_RACE.session, help="Session code (R, Q, FP1, …)")
    parser.add_argument(
        "--upload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Upload artifacts and report to S3 when configured",
    )
    parser.add_argument(
        "--bionic",
        action="store_true",
        help="Apply bionic bold formatting to the Markdown report",
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Skip chart generation",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    return parser


def _write_tables(result, out_dir: Path) -> list[Path]:
    """Save the analysis tables next to the report (handy for notebooks / Excel)."""
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, frame in (
        ("degradation", result.degradation),
        ("team_summary", result.team_summary),
        ("stints", result.stints),
        ("pit_stops", result.pit_stops),
        ("events", result.events),
        ("compound_params", result.compound_params),
        ("strategy", result.strategy),
    ):
        if frame is None or frame.empty:
            continue
        flat = frame.copy()
        for col in flat.columns:  # list-valued cells do not belong in CSV
            if flat[col].map(lambda v: isinstance(v, (list, tuple))).any():
                flat[col] = flat[col].map(lambda v: "|".join(map(str, v)) if isinstance(v, (list, tuple)) else v)
        path = tables_dir / f"{name}.csv"
        flat.to_csv(path, index=False)
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    """Run analysis → report → charts; print summary paths."""
    args = build_parser().parse_args(argv)
    _configure_logging(args.verbose)

    gp: str | int = args.gp
    if isinstance(gp, str) and gp.isdigit():
        gp = int(gp)

    race = RaceContext(year=args.year, grand_prix=gp, session=args.session)
    if not race.is_race_like():
        logger.error(
            "Session %r is not supported: the tyre-degradation model needs a race fuel "
            "burn-down. Use --session R (race) or S (sprint).",
            race.session,
        )
        return 2

    store = S3ArtifactStore()
    upload = args.upload and store.enabled
    if args.upload and not store.enabled:
        logger.warning(
            "--upload requested but S3 is not enabled (set DELTAPACE_S3_BUCKET and "
            "DELTAPACE_USE_S3=true, or provide AWS credentials). Continuing locally."
        )

    out_dir = _race_output_dir(race)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Running DeltaPace for %s", race.label())
    try:
        result = AnalysisPipeline().run(race, upload=upload, store=store)
    except UnsupportedSessionError as exc:
        logger.error("%s", exc)
        return 2
    except SessionLoadError as exc:
        logger.error("%s", exc)
        return 1

    writer = ReportWriter()
    report_md = writer.generate(result, bionic=args.bionic)
    report_path = out_dir / "report.md"
    report_path.write_text(report_md, encoding="utf-8")
    logger.info("Wrote report %s", report_path)
    table_paths = _write_tables(result, out_dir)

    s3_report_uri = ""
    if upload:
        key = f"{AWS_SETTINGS.reports_prefix(race)}/report.md"
        if store.upload_report(race, report_md):
            s3_report_uri = store.s3_uri(key)

    chart_paths: list[Path] = []
    charts_enabled = env_flag("DELTAPACE_ENABLE_CHARTS", default=True) and not args.no_charts
    if charts_enabled:
        charts_dir = out_dir / "charts"
        chart_paths = generate_all_charts(
            result.enriched,
            result.degradation,
            result.team_summary,
            charts_dir,
            stints=result.stints,
            events=result.events,
            strategy=result.strategy,
        )
        if upload:
            reports_prefix = AWS_SETTINGS.reports_prefix(race)
            for chart in chart_paths:
                key = f"{reports_prefix}/charts/{chart.name}"
                store.upload_local_file(chart, key, content_type="image/png")

    print("")
    print("=" * 60)
    print(f"  DeltaPace — {race.label()}")
    print("=" * 60)
    print(f"  Report (local):  {report_path.resolve()}")
    if chart_paths:
        print(f"  Charts (local):  {chart_paths[0].parent.resolve()} ({len(chart_paths)} file(s))")
    else:
        print("  Charts:          skipped or none generated")
    if table_paths:
        print(f"  Tables (local):  {table_paths[0].parent.resolve()} ({len(table_paths)} file(s))")
    print(f"  Report mode:     {writer.last_mode}")
    print(f"  S3 upload:       {'enabled' if upload else 'disabled'}")
    if upload and s3_report_uri:
        print(f"  Report (S3):     {s3_report_uri}")
        processed_prefix = AWS_SETTINGS.processed_prefix(race)
        print(f"  Artifacts (S3):  s3://{AWS_SETTINGS.s3_bucket}/{processed_prefix}/")
    print("=" * 60)
    print("")
    return 0


if __name__ == "__main__":
    sys.exit(main())
