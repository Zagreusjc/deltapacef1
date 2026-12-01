# DeltaPace

**DeltaPace** is a deterministic Formula 1 analytics pipeline that turns raw timing data into a fan-readable race story: tyre-strategy timeline, like-for-like tyre degradation, team pace, a 1/2/3-stop **strategy crossover** simulation, team-coloured charts and a Markdown report — runnable entirely offline on your laptop.

## What it does

For any FastF1 **race or sprint** session (year / Grand Prix / session code), DeltaPace:

1. **Ingests** lap times, weather and results via FastF1 (local cache in `data/`)
2. **Engineers features** — fuel burn-down correction, tyre age, track temperature, and an `IsRepresentative` flag (green-flag, non-pit, not lap 1, within 107 %)
3. **Enriches identity** — real driver names, team colours, grid/finish (falls back to driver codes if results are unavailable)
4. **Models degradation** — per driver and compound, on representative laps only, with bootstrap 95 % CIs, a fuel-assumption sensitivity band and an `IsReliable` flag
5. **Builds the race story** — stint table, pit stops, safety car / VSC / red flag / rain / retirement events
6. **Simulates strategy** — best 1-, 2- and 3-stop plan from this race's measured wear, and the pit-stop cost at which an extra stop stops paying off (the crossover)
7. **Charts** — stint timeline, degradation bars (with CIs), team pace gap, tyre curves with fitted lines, strategy comparison (PNG)
8. **Writes a report** — offline template by default; Amazon Bedrock when configured (its numbers are verified against the data)

## Architecture

```mermaid
flowchart LR
    subgraph local [Local machine]
        FF[FastF1 cache data/]
        ING[SessionLoader]
        FE[FeatureEngineer]
        ID[IdentityEnricher]
        ML[TireDegradationModel]
        ST[stints / events]
        SIM[Strategy simulator]
        AP[AnalysisPipeline]
        CH[Charts PNG]
        RP[report.md + tables/]
    end
    subgraph optional [Optional AWS]
        S3[(S3 artifacts)]
        BR[Bedrock Converse]
    end
    FF --> ING --> FE --> ID --> ML --> ST --> SIM --> AP
    AP --> CH --> RP
    AP --> S3
    RP --> S3
    RP -.-> BR
```

| Layer | Module | Role |
|-------|--------|------|
| Config | `src/config.py` | Paths, AWS, Bedrock, physics, ML thresholds |
| Quality | `src/quality.py` | Single definition of a representative racing lap |
| Ingest | `src/pipeline/ingest.py` | FastF1 fetch + local cache; clear `SessionLoadError` |
| Features | `src/pipeline/features.py` | Fuel + temperature features, `IsRepresentative` |
| Identity | `src/pipeline/identity.py` | Names, colours, like-for-like team/teammate tables |
| ML | `src/models/regression.py` | Degradation regression, CIs, reliability |
| Story | `src/pipeline/stints.py` | Stints, pit stops, race events |
| Strategy | `src/models/strategy.py` | Exact stop-count search + crossover |
| Orchestration | `src/pipeline/analysis.py` | End-to-end `AnalysisPipeline` |
| Report | `src/report/writer.py` | Markdown narrative (template / Bedrock) |
| Charts | `src/report/charts.py` | Matplotlib figures |
| Storage | `src/storage/s3.py` | Optional S3 upload |
| CLI | `src/run.py` | `python -m src.run` / `deltapace` |

## Setup

Python 3.9+ (CI runs 3.9 and 3.12).

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate        # Windows

pip install -r requirements-dev.txt   # runtime + tests
# or: pip install -e ".[dev]"         # also installs the `deltapace` command

cp .env.example .env            # macOS/Linux
# copy .env.example .env        # Windows
```

With no `.env` at all the defaults are **fully offline**:

- Live Bedrock is only used when `DELTAPACE_MOCK_LLM=false` **and** AWS credentials exist
- S3 is only used when `DELTAPACE_S3_BUCKET` is set and `DELTAPACE_USE_S3` is true (or unset with credentials present); `DELTAPACE_USE_S3=false` always disables it
- FastF1 cache writes to `data/` (gitignored)

## Run an analysis

```bash
python -m src.run --year 2023 --gp Monza --session R
```

Options:

| Flag | Description |
|------|-------------|
| `--year`, `--gp`, `--session` | Race selector (defaults: 2023 Bahrain R, or `DELTAPACE_YEAR/GP/SESSION`) |
| `--bionic` | Bionic bold styling on the report |
| `--no-charts` | Skip PNG generation |
| `--upload` / `--no-upload` | S3 upload when bucket + creds configured |
| `-v` | Debug logging |

Only **Race (`R`)** and **Sprint (`S`)** are supported — practice and qualifying run on low/variable fuel, so the tyre-wear model does not apply and the CLI refuses them (exit code 2; exit code 1 means the data could not be loaded).

Output lands in `reports/{year}-{gp}-{session}/`:

- `report.md` — narrative analysis (with a "How this was calculated" section)
- `charts/` — stint timeline, degradation bars, team pace, tyre curves, strategy comparison
- `tables/` — CSVs: degradation, team summary, stints, pit stops, events, compound parameters, strategy

## How to read the numbers (and their limits)

- **Wear rates depend on the fuel assumption.** Fuel burn and tyre age move together within a stint, so the absolute seconds-per-lap figure is only as good as `F1Physics.fuel_time_penalty_s_per_kg` (0.03). Every quoted rate carries the range at 0.02–0.04 s/kg. *Rankings* between drivers are far more robust than the absolute numbers.
- **Like-for-like only.** Team degradation is an index vs the field on the same compound; teammate gaps use compounds both drivers ran; headlines use compounds with ≥ 2 reliable fits.
- **Reliable fit** = R² ≥ `MLSettings.min_r2` (0.25) and a positive slope. Unreliable fits are kept in `tables/degradation.csv` but never ranked or charted.
- **Strategy lab** assumes a constant pit loss (`MLSettings.pit_stop_loss_seconds`, 22 s — circuits range ~18–30 s), straight-line wear (understates the end-of-life "cliff"), and caps stints at the oldest tyre age actually observed. Traffic, safety cars and undercuts are not modelled.
- Synthetic tests cover the maths; the pipeline has **not** yet been validated against a published stint analysis for a real race — treat absolute values as indicative.

## AWS (optional)

| Variable | Purpose |
|----------|---------|
| `DELTAPACE_S3_BUCKET` | Artifact bucket |
| `DELTAPACE_USE_S3` | `true` forces uploads on, `false` forces them off; unset = on only if credentials resolve |
| `DELTAPACE_BEDROCK_MODEL_ID` | Bedrock model for live reports (verify it is enabled in your region/account) |
| `DELTAPACE_MOCK_LLM=false` | Use Bedrock instead of the template (needs credentials) |

When Bedrock is used, the model only sees a compact statistics summary — never raw laps — and any decimal number in its answer that is not in that summary makes the writer fall back to the offline template. The CLI prints the mode that was **actually** used (`mock`, `bedrock`, or `mock (bedrock fallback: …)`).

S3 layout:

```
s3://{bucket}/{prefix}/processed/{year}/{gp}/{session}/  ← CSV artifacts (laps, weather, features, degradation, team_summary, stints, strategy)
s3://{bucket}/{prefix}/reports/{year}/{gp}/{session}/    ← report + charts
```

FastF1 cache **always stays local** — S3 stores finished artifacts only.

## Tests

```bash
pytest
```

All tests use synthetic races (`tests/synthetic.py`) that reproduce the awkward parts of real data — safety car, pit laps, used tyres, a retirement, missing timestamps — plus a fake FastF1 session and fake S3/Bedrock clients. No network or AWS required. CI (`.github/workflows/ci.yml`) runs them on Python 3.9 and 3.12.

## Roadmap

| Phase | Status | Focus |
|-------|--------|-------|
| 1–2 | Done | Pipeline, AWS config, S3 storage |
| 3 | Done | Identity enrichment + degradation ML (clean laps, CIs, reliability) |
| 4 | Done | Orchestration, charts, report, CLI |
| 5 | Done (v1) | Stint/event story, 1/2/3-stop strategy simulation + crossover |
| 5b | Next | Validate against a real race fixture; non-linear (cliff) wear; estimate pit loss from data |
| 6 | Future | Streamlit interactive dashboard |

## License

No license file yet — choose one (e.g. MIT) and add a `LICENSE` file before sharing the code.
