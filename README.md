# AquaTrade MLOps

A local Python data-engineering and time-series forecasting pipeline for monthly US aquaculture trade records. It ingests raw trade CSVs into DuckDB, runs leakage-free recursive multi-step forecasting tournaments against statistical baselines, tracks experiments and versioned model artifacts locally, and compares historical feature distributions with PSI.

> **Scope note:** This is a local, reproducible portfolio prototype—not a hosted service or production deployment. The bundled dataset labels describe US imports and exports (not full bilateral global trade).

**Demo Video (1080p60, 1:24):** [Watch technical walkthrough on YouTube](https://youtu.be/gz_Z0z23Kbw)

---

## Architecture & Workflow

The codebase follows a layered layout inspired by Clean Architecture (`domain`, `use_cases`, `infrastructure`, `adapters`, `mlops`). Pragmatically, `AquaTradePipeline` wires concrete infrastructure directly, `domain/validation.py` operates on pandas DataFrames, and dimensional objects (`dim_commodity`, `dim_geography`) are DuckDB views over `fact_trade` rather than normalized physical tables.

```mermaid
flowchart LR
  CSV[Raw CSV] --> ETL[Monthly ETL & Validation]
  ETL --> Quality[Data Quality Report]
  ETL --> DB[(DuckDB Facts & Views)]
  DB --> Origins[Expanding Forecast Origins]
  Origins --> Candidates[3 Baselines + 4 Recursive ML Regressors]
  Candidates --> Selection[Validation MAE Selection]
  Selection --> Refit[Refit Winner on Full History]
  Refit --> Forecasts[Future Forecasts & Heuristic Bands]
  Forecasts --> Registry[Local Joblib Registry & JSON Reports]
  Forecasts --> DB
  ETL --> PSI[Exploratory PSI Comparison]
```

### Core Capabilities

- **ETL & Data Quality (`src/use_cases/etl_pipeline.py`, `src/domain/validation.py`):** Schema checks, nonnegative/finite measurement enforcement, monthly aggregation preserving nullable `HS_CODE` keys, derived unit prices and trade balances, and IQR outlier profiling.
- **Analytical Storage (`src/infrastructure/db/`, `src/infrastructure/repositories/`):** DuckDB fact persistence (`fact_trade`), dimensional/summary SQL views (`dim_commodity`, `dim_geography`, `v_monthly_commodity_summary`, `v_top_trading_partners`), and append-only forecast history (`fact_forecasts`).
- **Recursive Forecasting Tournament (`src/use_cases/forecast_service.py`):** Compares `Naive`, `SeasonalNaive`, `MovingAverage`, `LinearTrend` (legacy name for `LinearRegression` over all engineered features), `RidgeRegression` (`StandardScaler` + `Ridge`), `RandomForest`, and `GradientBoosting` across identical expanding-window, nonoverlapping $H$-month blocks.
- **Local MLOps Utilities (`src/mlops/`):** Atomic JSON storage (`storage.py`), UUID-versioned `joblib` model registry storing `feature_columns`, `sklearn_version`, and portable relative artifact paths (`registry.py`), run/dataset SHA-256 experiment tracking with portable relative report paths and NaN-safe aggregate `avg_champion_mape` (`tracker.py`), and Population Stability Index comparison (`monitoring.py`).

---

## Project Structure

```text
aquatrade-mlops/
├── LICENSE                              # MIT License (code only; dataset rights separate)
├── main.py                              # CLI entrypoint (--step all|etl|inspect|forecast|stats|models|runs)
├── pyproject.toml                       # pytest and Ruff configuration (Python 3.12)
├── requirements.txt                     # Pinned runtime dependencies (-c constraints.txt)
├── requirements-dev.txt                 # Pinned dev/test/lint dependencies
├── constraints.txt                      # Pinned transitive dependency lock
├── .github/workflows/tests.yml          # CI: Ruff lint/format + pytest on Python 3.12
├── scripts/
│   └── benchmark.py                     # Reproducible single-series comparison without mutating stores
├── src/
│   ├── config.py                        # Central AppConfig dataclass & path resolution
│   ├── domain/                          # Dataclasses, custom exceptions, schema/quality validation
│   ├── infrastructure/                  # CSV loader, DuckDB client, TradeRepository
│   ├── use_cases/                       # ETLService, ForecastService, AquaTradePipeline orchestrator
│   ├── adapters/                        # Domain mappers, DataInspector, ConsoleReporter
│   └── mlops/                           # ModelRegistry, ExperimentTracker, DataDriftMonitor, atomic storage
├── tests/                               # 9 synthetic test suites (66 pytest cases)
├── docs/
│   ├── DATA.md                          # Verified dataset profile, schema dictionary, provenance status
│   ├── BENCHMARK.md                     # Reproducible benchmark protocol and caveats
│   ├── benchmark-example.json           # Checked-in benchmark artifact with input SHA-256
│   └── ENGINEERING_AUDIT.md             # Full audit report and prioritized technical debt
└── data/
    └── raw/Aquaculture_Trade_Filtered.csv  # Bundled raw CSV (runtime DB/models/experiments/reports gitignored)
```

---

## Setup & Usage

Python **3.12** is the validated and CI-supported environment. Keep `constraints.txt` alongside `requirements.txt` and `requirements-dev.txt`.

### Installation & Verification

```bash
git clone https://github.com/karsterr/aquatrade-mlops.git
cd aquatrade-mlops
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt

# Run test suite and code quality checks
python -m pytest -q
ruff check .
ruff format --check .
```

For runtime-only dependencies, install `requirements.txt`.

### Pipeline CLI Commands

Expected input: `data/raw/Aquaculture_Trade_Filtered.csv` (no download service is bundled; see [docs/DATA.md](docs/DATA.md) before reuse).

```bash
python main.py --step etl
python main.py --step inspect
python main.py --step stats
python main.py --step forecast --top-n 1 --horizon 12
python main.py --step models
python main.py --step runs
python main.py --step all --top-n 1 --horizon 12
```

- `--raw-path` and `--db-path` override input CSV and DuckDB paths (relative paths resolve from repo root).
- `--top-n` and `--horizon` require positive integers. `forecast` and `stats` require ETL persistence first.
- `all` runs ETL, inspection, DuckDB persistence, forecasting, and PSI tracking under an experiment run.
- **Data-readiness policy:** Missing observations are never silently zero-filled or imputed. Under the explicit `skip_incomplete_no_imputation` policy, `python main.py --step all` cleanly logs and records incomplete series under a structured `skipped_incomplete` summary (and report artifact) while valid complete series proceed through forecasting, evaluation, registration, and reporting. On the bundled CSV with default settings (`--top-n 5`, `export_vlu` and `import_vlu`), 7 complete series are forecasted and registered while 3 incomplete `export_vlu` series are skipped cleanly.

### Reproducible Single-Series Benchmark

Runs ETL and the 7-model recursive tournament on a complete series without mutating DuckDB, the model registry, or experiment logs:

```bash
python -m scripts.benchmark \
  --commodity "Pacific salmon, frozen" \
  --metric export_vlu \
  --horizon 12 \
  --evaluation-months 24 \
  --output /tmp/aquatrade-benchmark.json
```

---

## Forecasting Methodology & MLOps Notes

- **Recursive Leakage-Free Validation:** The final evaluation window (default 24 months) is split into complete, nonoverlapping $H$-month blocks right-aligned to the last observed month. Features use shifted lags (`1, 2, 3, 6, 12`), shifted rolling stats (`3, 6, 12`), calendar cyclical encodings, and linear trend. At every multi-step horizon step, model predictions are fed back recursively—future actuals never enter features. `RidgeRegression` fits `StandardScaler` strictly on each training prefix; negative outputs are clipped to zero; fixed seed `42` is used where applicable.
- **Metrics & Selection:** Champions are selected by unrounded validation **MAE** (equivalent to **WAPE** ranking when targets are positive; ties favor earlier candidates starting with `Naive`). **MAPE** averages relative error over nonzero actuals only; undefined percentages or $R^2$ persist as `NaN` in Python and `null` in JSON.
- **Heuristic Uncertainty Bands:** Forecast bounds use validation RMSE/MAE scaled by $\sqrt{h}$ and a normal multiplier from `confidence_level`. They are **uncalibrated heuristic bands**, not validated 95% prediction intervals.
- **Storage & Monitoring:** JSON writes use atomic replacement and reject corrupt indexes, assuming a single writer (no file locks or cross-file transactions). Only load trusted `.joblib` artifacts. PSI compares pre-2010 vs. post-2010 feature distributions as an exploratory check (requiring $\ge 10$ finite samples per window), not online drift detection.

---

## Verified Results

### Automated Quality & Real-Data ETL Profile

- **CI & Test Suite:** **66 passed, 0 failed, 0 skipped** across 9 test modules in `tests/` (synthetic fixtures covering E2E pipeline, recursive leakage regression, horizon/zero/missing validation, `skipped_incomplete` data-readiness policy, NaN-safe `avg_champion_mape`, `AppConfig` wiring, portable registry metadata with `feature_columns` and `sklearn_version`, ETL, DuckDB, tracker, PSI, and CLI errors), plus clean `ruff check` and `ruff format --check` (see [docs/ENGINEERING_AUDIT.md](docs/ENGINEERING_AUDIT.md)).
- **Real-Data End-to-End Pipeline (`python main.py --step all`):** Runs cleanly with exit code 0 on the bundled CSV — 283,178 raw rows transformed into **125,453 monthly facts** (retaining 43,237 facts with missing `HS_CODE`), **7 complete series** forecasted and registered, and **3 incomplete series** cleanly recorded in `skipped_incomplete` without silent imputation.

### Illustrative Single-Series Benchmark (`docs/benchmark-example.json`)

Measured on `Pacific salmon, frozen` (`export_vlu`, `World`, 328 monthly observations, two nonoverlapping 12-month origins at Apr 2014 and Apr 2015, 24 scored predictions per candidate):

| Candidate | MAE (U.S.$) | RMSE (U.S.$) | WAPE | MAPE (nonzero) | $R^2$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **GradientBoosting** | **10,355,200** | **16,750,854** | **23.28%** | **24.25%** | **0.9026** |
| RandomForest | 12,076,065 | 19,082,701 | 27.15% | 26.07% | 0.8736 |
| SeasonalNaive | 12,310,049 | 20,228,577 | 27.68% | 29.96% | 0.8580 |
| RidgeRegression | 14,630,546 | 22,564,588 | 32.90% | 43.66% | 0.8233 |
| LinearTrend | 16,498,424 | 23,976,060 | 37.10% | 59.60% | 0.8005 |
| MovingAverage | 35,008,816 | 61,450,454 | 78.72% | 67.89% | -0.3102 |
| Naive | 36,630,883 | 64,565,531 | 82.37% | 55.46% | -0.4464 |

> **Interpretation caveat:** These scores select the champion on the same two validation blocks and therefore carry selection bias. They are an illustrative, reproducible comparison—not an outer-holdout generalization claim or proof of project-wide ML superiority. See [docs/BENCHMARK.md](docs/BENCHMARK.md) for full details.

---

## Limitations & Licensing

- **Dataset provenance:** `data/raw/Aquaculture_Trade_Filtered.csv` has unresolved upstream provenance and redistribution rights; see [docs/DATA.md](docs/DATA.md) before redistributing.
- **Software license:** Licensed under the [MIT License](LICENSE) (© 2026 Efe Can Kara). This license applies to the repository source code only and does not confer rights to the bundled dataset.
- **Detailed audit & roadmap:** See [docs/ENGINEERING_AUDIT.md](docs/ENGINEERING_AUDIT.md) for prioritized next steps (outer holdout evaluation, self-contained inference bundles, causal missing-data policy, and transactional storage).
