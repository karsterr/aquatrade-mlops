"""End-to-End Pipeline Orchestrator coordinating Ingestion, ETL, Validation, DuckDB, Forecasting, and MLOps."""

import math
import time
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from src.mlops.storage import write_json
from src.config import AppConfig, config as default_config
from src.infrastructure.data_loaders.csv_loader import CSVDataLoader
from src.infrastructure.db.duckdb_client import DuckDBClient
from src.infrastructure.repositories.trade_repository import DuckDBTradeRepository
from src.use_cases.etl_pipeline import ETLService
from src.use_cases.forecast_service import ForecastService
from src.adapters.presenters.data_inspector import DataInspector
from src.adapters.presenters.console_reporter import ConsoleReporter
from src.mlops.tracker import ExperimentTracker
from src.mlops.registry import ModelRegistry
from src.mlops.monitoring import DataDriftMonitor
from src.domain.exceptions import InsufficientDataError
from src.domain.models import ForecastResult, DataQualityReport


class AquaTradePipeline:
    """Orchestrates the entire AquaTrade MLOps lifecycle."""

    def __init__(self, cfg: Optional[AppConfig] = None):
        self.config = cfg or default_config
        self.config.resolve_paths()

        # Infrastructure
        self.loader = CSVDataLoader(self.config.raw_data_path)
        self.db_client = DuckDBClient(self.config.processed_db_path)
        self.repository = DuckDBTradeRepository(
            self.db_client,
            fact_table_name=self.config.fact_table_name,
            dim_commodity_table_name=self.config.dim_commodity_table_name,
            dim_geography_table_name=self.config.dim_geography_table_name,
            fact_forecast_table_name=self.config.fact_forecast_table_name,
        )

        # Services & Presenters
        self.etl = ETLService()
        self.inspector = DataInspector()
        self.reporter = ConsoleReporter()
        self.forecaster = ForecastService(
            test_split_months=self.config.default_test_split_months,
            min_series_length=self.config.min_series_length_for_forecast,
            confidence_level=self.config.confidence_level,
            candidate_models=self.config.candidate_models,
        )

        # MLOps
        self.tracker = ExperimentTracker(self.config.experiments_dir)
        self.registry = ModelRegistry(self.config.models_dir)
        self.drift_monitor = DataDriftMonitor()
        self.last_skipped_incomplete: List[Dict[str, Any]] = []

    def _to_portable_path(self, path: Path) -> str:
        """Converts an artifact path to a portable POSIX relative path."""
        resolved = Path(path).resolve()
        try:
            return resolved.relative_to(self.config.base_dir.resolve()).as_posix()
        except ValueError:
            return resolved.name

    @staticmethod
    def _compute_avg_champion_mape(forecast_results: List[ForecastResult]) -> float:
        """Computes mean MAPE across finite/non-NaN series; returns NaN if none are finite."""
        finite_mapes = [
            float(r.evaluation.mape) for r in forecast_results if np.isfinite(r.evaluation.mape)
        ]
        if not finite_mapes:
            return float("nan")
        return float(np.nanmean(finite_mapes))

    def _assess_series_readiness(
        self,
        ts_df: pd.DataFrame,
        series_id: str,
        commodity_desc: str,
        target_metric: str,
        geography_desc: str = "World",
    ) -> Optional[Dict[str, Any]]:
        """Explicit data-readiness gate: skips incomplete or short series without zero-filling."""
        if ts_df.empty:
            return {
                "series_id": series_id,
                "commodity_desc": commodity_desc,
                "geography_desc": geography_desc,
                "target_metric": target_metric,
                "reason": "no_observations",
                "total_months": 0,
                "missing_observations": 0,
                "observed_months": 0,
                "detail": "No monthly observations found for series.",
            }

        total_months = int(len(ts_df))
        missing_count = int(ts_df["value"].isna().sum())
        if missing_count > 0:
            return {
                "series_id": series_id,
                "commodity_desc": commodity_desc,
                "geography_desc": geography_desc,
                "target_metric": target_metric,
                "reason": "missing_observations",
                "total_months": total_months,
                "missing_observations": missing_count,
                "observed_months": total_months - missing_count,
                "detail": (
                    f"Skipped under strict no-imputation policy: "
                    f"{missing_count}/{total_months} monthly observations are missing."
                ),
            }

        dates = pd.to_datetime(ts_df["date"], errors="coerce")
        if dates.isna().any():
            return {
                "series_id": series_id,
                "commodity_desc": commodity_desc,
                "geography_desc": geography_desc,
                "target_metric": target_metric,
                "reason": "invalid_dates",
                "total_months": total_months,
                "missing_observations": int(dates.isna().sum()),
                "observed_months": total_months - int(dates.isna().sum()),
                "detail": "Series contains unparseable dates.",
            }

        sorted_dates = pd.DatetimeIndex(dates.sort_values())
        if not sorted_dates.has_duplicates and sorted_dates.is_month_start.all():
            expected = pd.date_range(sorted_dates.min(), sorted_dates.max(), freq="MS")
            if not sorted_dates.equals(expected):
                missing_months = int(len(expected) - len(sorted_dates))
                return {
                    "series_id": series_id,
                    "commodity_desc": commodity_desc,
                    "geography_desc": geography_desc,
                    "target_metric": target_metric,
                    "reason": "missing_months",
                    "total_months": int(len(expected)),
                    "missing_observations": missing_months,
                    "observed_months": total_months,
                    "detail": (
                        f"Skipped under strict no-imputation policy: "
                        f"{missing_months} calendar months are missing."
                    ),
                }

        if total_months < self.config.min_series_length_for_forecast:
            return {
                "series_id": series_id,
                "commodity_desc": commodity_desc,
                "geography_desc": geography_desc,
                "target_metric": target_metric,
                "reason": "insufficient_history",
                "total_months": total_months,
                "missing_observations": 0,
                "observed_months": total_months,
                "detail": (
                    f"Series has {total_months} consecutive months; minimum required is "
                    f"{self.config.min_series_length_for_forecast}."
                ),
            }

        return None

    def run_etl(self) -> pd.DataFrame:
        """Loads raw CSV and executes ETL transformation."""
        self.reporter.print_step(1, f"Ingesting raw dataset from {self.config.raw_data_path}")
        df_raw = self.loader.load_data()
        print(f"Loaded {len(df_raw):,} raw records.")

        self.reporter.print_step(
            2, "Executing ETL transformations, metric calculations, and pivoting"
        )
        df_transformed = self.etl.transform(df_raw)
        print(f"Transformed into {len(df_transformed):,} monthly aggregated trade facts.")
        return df_transformed

    def run_inspection(self, df_transformed: pd.DataFrame) -> DataQualityReport:
        """Profiles and validates data quality."""
        self.reporter.print_step(3, "Profiling dataset and validating business invariants")
        report = self.inspector.inspect(df_transformed)
        return report

    def run_persistence(self, df_transformed: pd.DataFrame) -> Dict[str, Any]:
        """Saves facts to DuckDB star schema and retrieves summary stats."""
        self.reporter.print_step(
            4,
            f"Persisting {self.config.fact_table_name} into DuckDB ({self.config.processed_db_path.name})",
        )
        self.repository.save_facts(df_transformed)

        summary_stats = self.repository.get_summary_stats()
        self.reporter.print_summary_stats(summary_stats)
        return summary_stats

    def run_forecasting(
        self,
        top_n: Optional[int] = None,
        horizon_months: Optional[int] = None,
        target_metrics: Optional[List[str]] = None,
    ) -> List[ForecastResult]:
        """Runs model tournament and generates multi-step forecasts for data-ready top commodities."""
        resolved_top_n = top_n if top_n is not None else self.config.default_top_n_commodities
        resolved_horizon = (
            horizon_months if horizon_months is not None else self.config.default_forecast_horizon
        )
        metrics = (
            list(target_metrics)
            if target_metrics is not None
            else list(self.config.default_target_metrics)
        )

        self.reporter.print_step(
            5, f"Running Time-Series Forecasting Tournament (Top {resolved_top_n} Commodities)"
        )
        top_commodities = self.repository.get_top_commodities(n=resolved_top_n)

        all_results: List[ForecastResult] = []
        skipped_incomplete: List[Dict[str, Any]] = []

        for comm in top_commodities:
            for metric in metrics:
                series_id = f"{comm}__{metric}__World"
                ts_df = self.repository.get_time_series(
                    commodity_desc=comm, geography_desc="World", metric=metric
                )

                skip_record = self._assess_series_readiness(
                    ts_df=ts_df,
                    series_id=series_id,
                    commodity_desc=comm,
                    target_metric=metric,
                    geography_desc="World",
                )
                if skip_record is not None:
                    skipped_incomplete.append(skip_record)
                    print(f"[SKIPPED:INCOMPLETE] {series_id}: {skip_record['detail']}")
                    continue

                try:
                    result, champion_model_obj = self.forecaster.run_tournament(
                        time_series_df=ts_df,
                        series_id=series_id,
                        commodity_desc=comm,
                        target_metric=metric,
                        horizon_months=resolved_horizon,
                        geography_desc="World",
                    )
                    all_results.append(result)
                    report_path = self.config.reports_dir / f"forecast_{uuid.uuid4().hex}.json"
                    write_json(report_path, result.to_dict())
                    self.tracker.log_artifact(self._to_portable_path(report_path))

                    # Register model in Model Registry with feature columns & portable paths
                    self.registry.register_model(
                        model_object=champion_model_obj,
                        series_id=series_id,
                        commodity_desc=comm,
                        target_metric=metric,
                        champion_model_name=result.champion_model,
                        metrics=result.evaluation.to_dict(),
                        feature_columns=result.feature_columns,
                    )
                except InsufficientDataError as e:
                    skip_record = {
                        "series_id": series_id,
                        "commodity_desc": comm,
                        "geography_desc": "World",
                        "target_metric": metric,
                        "reason": "insufficient_history",
                        "total_months": int(len(ts_df)),
                        "missing_observations": 0,
                        "observed_months": int(len(ts_df)),
                        "detail": str(e),
                    }
                    skipped_incomplete.append(skip_record)
                    print(f"[SKIPPED:INCOMPLETE] {series_id}: {e}")

        self.last_skipped_incomplete = skipped_incomplete

        if skipped_incomplete:
            self.reporter.print_skipped_series(skipped_incomplete)

        # Persist forecasts to DuckDB
        if all_results:
            self.repository.save_forecasts(all_results)
            self.reporter.print_leaderboard(all_results)
            # Show detailed forecast for top champion
            self.reporter.print_forecast_table(all_results[0], limit=resolved_horizon)
        else:
            print(
                "[INFO] No complete series met data-readiness requirements; "
                "no forecasts were generated."
            )

        return all_results

    def run_drift_check(self, df_transformed: pd.DataFrame) -> Any:
        """Compares historical baseline vs recent split to detect distribution shifts."""
        self.reporter.print_step(6, "Evaluating Data Distribution & Drift (PSI)")
        split_date = pd.to_datetime("2010-01-01")
        baseline_df = df_transformed[df_transformed["date"] < split_date]
        target_df = df_transformed[df_transformed["date"] >= split_date]

        drift_report = self.drift_monitor.evaluate_drift(baseline_df, target_df)
        print(f"Overall Data Drift Status: {drift_report.overall_status}")
        for m in drift_report.metrics:
            print(
                f" - {m.feature_name:<20}: PSI={m.psi_score:<6} ({m.status}) | Baseline Mean: {m.baseline_mean:>10.2f} -> Target Mean: {m.target_mean:>10.2f} ({m.mean_change_pct:+.1f}%)"
            )
        return drift_report

    def run_autopilot(self) -> Dict[str, Any]:
        """Executes full pipeline seamlessly from end-to-end with MLOps tracking."""
        start_time = time.time()
        self.reporter.print_banner("AquaTrade MLOps - Automated End-to-End Execution")

        run_id = self.tracker.start_run(
            experiment_name="Aquaculture_Trade_Full_Pipeline",
            tags={"mode": "autopilot", "version": "1.0.0"},
        )
        self.tracker.log_param("forecast_horizon", self.config.default_forecast_horizon)
        self.tracker.log_param("top_n_commodities", self.config.default_top_n_commodities)
        self.tracker.log_param("target_metrics", list(self.config.default_target_metrics))
        self.tracker.log_param("candidate_models", list(self.config.candidate_models))
        self.tracker.log_param("data_readiness_policy", "skip_incomplete_no_imputation")

        try:
            # Step 1 & 2: ETL
            df_transformed = self.run_etl()
            self.tracker.log_dataset_metadata(df_transformed, name="transformed_fact_trade")

            # Step 3: Inspection
            quality_report = self.run_inspection(df_transformed)
            self.tracker.log_metric("total_records", quality_report.total_records)
            self.tracker.log_metric("outlier_count", quality_report.outlier_count)

            # Step 4: DuckDB Storage
            summary_stats = self.run_persistence(df_transformed)

            # Step 5: Forecasting Tournament
            forecast_results = self.run_forecasting(
                top_n=self.config.default_top_n_commodities,
                horizon_months=self.config.default_forecast_horizon,
                target_metrics=self.config.default_target_metrics,
            )
            skipped_incomplete = list(self.last_skipped_incomplete)
            self.tracker.log_metric("total_forecasted_series", len(forecast_results))
            self.tracker.log_metric("skipped_incomplete_series", len(skipped_incomplete))
            if skipped_incomplete:
                self.tracker.log_param(
                    "skipped_incomplete_series_ids",
                    [item["series_id"] for item in skipped_incomplete],
                )
                skipped_report_path = self.config.reports_dir / f"skipped_incomplete_{run_id}.json"
                write_json(
                    skipped_report_path,
                    {
                        "run_id": run_id,
                        "policy": "skip_incomplete_no_imputation",
                        "skipped_count": len(skipped_incomplete),
                        "skipped_incomplete": skipped_incomplete,
                    },
                )
                self.tracker.log_artifact(self._to_portable_path(skipped_report_path))

            avg_mape = float("nan")
            if forecast_results:
                avg_mape = self._compute_avg_champion_mape(forecast_results)
                self.tracker.log_metric("avg_champion_mape", avg_mape)

            # Step 6: Data Drift
            drift_report = self.run_drift_check(df_transformed)
            self.tracker.log_param("drift_status", drift_report.overall_status)

            elapsed_sec = round(time.time() - start_time, 2)
            self.tracker.log_metric("pipeline_runtime_sec", elapsed_sec)

            self.tracker.end_run(status="SUCCESS")

            self.reporter.print_banner(
                f"Pipeline Completed Successfully in {elapsed_sec}s | Run ID: {run_id}"
            )

            return {
                "run_id": run_id,
                "elapsed_sec": elapsed_sec,
                "summary_stats": summary_stats,
                "total_forecasts": len(forecast_results),
                "avg_champion_mape": avg_mape if math.isfinite(avg_mape) else None,
                "skipped_incomplete_count": len(skipped_incomplete),
                "skipped_incomplete": skipped_incomplete,
                "quality_report": quality_report.to_dict(),
            }

        except Exception as e:
            self.tracker.end_run(status=f"FAILED: {e}")
            raise
