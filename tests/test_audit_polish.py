"""Targeted unit and integration tests for audit P0/P1/P2 polish items."""

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.linear_model import Ridge

from src.adapters.presenters.console_reporter import ConsoleReporter
from src.config import AppConfig
from src.domain.models import ForecastPoint, ForecastResult, ModelEvaluation
from src.infrastructure.db.duckdb_client import DuckDBClient
from src.infrastructure.repositories.trade_repository import DuckDBTradeRepository
from src.mlops.registry import ModelRegistry
from src.mlops.tracker import ExperimentTracker
from src.use_cases.forecast_service import FeatureEngineer, ForecastService
from src.use_cases.pipeline_orchestrator import AquaTradePipeline


def _build_continuous_raw_df(sample_raw_df: pd.DataFrame, periods: int = 48) -> pd.DataFrame:
    template = sample_raw_df[(sample_raw_df.YEAR_ID == 2020) & (sample_raw_df.TIMEPERIOD_ID == 1)]
    frames = []
    for idx, dt in enumerate(pd.date_range("2020-01-01", periods=periods, freq="MS")):
        frame = template.copy()
        frame["YEAR_ID"] = dt.year
        frame["TIMEPERIOD_ID"] = dt.month
        # Add mild seasonal variation so regressors have non-trivial signal
        frame["AMOUNT"] = frame["AMOUNT"] + (idx % 12) * 25.0 + idx * 5.0
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _make_dummy_result(series_id: str, mape: float, r2: float = 0.5) -> ForecastResult:
    return ForecastResult(
        series_id=series_id,
        commodity_desc="TestFish",
        geography_desc="World",
        target_metric="export_vlu",
        champion_model="RidgeRegression",
        horizon_months=1,
        evaluation=ModelEvaluation(
            model_name="RidgeRegression",
            mae=10.0,
            rmse=12.0,
            mape=mape,
            wape=0.1,
            r2=r2,
            test_samples=12,
        ),
        predictions=[ForecastPoint(date(2025, 1, 1), 100.0, 80.0, 120.0)],
        feature_columns=FeatureEngineer.get_feature_columns(),
    )


def test_skipped_incomplete_policy_e2e_skips_missing_without_imputation(temp_dir, sample_raw_df):
    raw_df = _build_continuous_raw_df(sample_raw_df, periods=48)
    # Remove 5 months of US Export, VLU for Trout / World -> incomplete series
    drop_mask = (
        (raw_df["COMMODITY_DESC"] == "Trout")
        & (raw_df["GEOGRAPHY_DESC"] == "World")
        & (raw_df["ATTRIBUTE_DESC"] == "US Export, VLU")
        & (raw_df["YEAR_ID"] == 2022)
        & (raw_df["TIMEPERIOD_ID"].isin([1, 2, 3, 4, 5]))
    )
    raw_df = raw_df.loc[~drop_mask].reset_index(drop=True)

    csv_path = temp_dir / "incomplete_raw.csv"
    raw_df.to_csv(csv_path, index=False)

    cfg = AppConfig(
        base_dir=temp_dir,
        raw_data_path=csv_path,
        processed_db_path=temp_dir / "processed" / "aqua.duckdb",
        models_dir=temp_dir / "models",
        experiments_dir=temp_dir / "experiments",
        reports_dir=temp_dir / "reports",
        default_top_n_commodities=2,
        default_forecast_horizon=3,
        min_series_length_for_forecast=36,
        default_test_split_months=12,
    )
    pipeline = AquaTradePipeline(cfg)
    summary = pipeline.run_autopilot()

    # 3 complete series succeed; 1 incomplete series is skipped cleanly without crashing
    assert summary["total_forecasts"] == 3
    assert summary["skipped_incomplete_count"] == 1
    assert len(summary["skipped_incomplete"]) == 1

    skipped = summary["skipped_incomplete"][0]
    assert skipped["series_id"] == "Trout__export_vlu__World"
    assert skipped["reason"] == "missing_observations"
    assert skipped["missing_observations"] == 5
    assert skipped["total_months"] == 48
    assert skipped["observed_months"] == 43

    # Verify tracker recorded skipped count, policy, and portable relative artifact paths
    run_file = cfg.experiments_dir / f"{summary['run_id']}.json"
    run_payload = json.loads(run_file.read_text(encoding="utf-8"))
    assert run_payload["status"] == "SUCCESS"
    assert run_payload["parameters"]["data_readiness_policy"] == "skip_incomplete_no_imputation"
    assert run_payload["metrics"]["skipped_incomplete_series"] == 1.0
    assert run_payload["metrics"]["total_forecasted_series"] == 3.0
    assert any("skipped_incomplete_" in a for a in run_payload["artifacts"])
    for artifact in run_payload["artifacts"]:
        assert not Path(artifact).is_absolute()
        assert "\\" not in artifact


def test_assess_series_readiness_reasons(temp_dir):
    cfg = AppConfig(base_dir=temp_dir, min_series_length_for_forecast=36)
    pipeline = AquaTradePipeline(cfg)

    empty = pd.DataFrame(columns=["date", "value"])
    res_empty = pipeline._assess_series_readiness(empty, "s1", "Fish", "export_vlu")
    assert res_empty is not None and res_empty["reason"] == "no_observations"

    missing_obs = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=40, freq="MS"),
            "value": [10.0] * 39 + [np.nan],
        }
    )
    res_na = pipeline._assess_series_readiness(missing_obs, "s2", "Fish", "export_vlu")
    assert res_na is not None
    assert res_na["reason"] == "missing_observations"
    assert res_na["missing_observations"] == 1

    gap_dates = pd.date_range("2020-01-01", periods=40, freq="MS").delete(10)
    missing_months = pd.DataFrame({"date": gap_dates, "value": [10.0] * len(gap_dates)})
    res_gap = pipeline._assess_series_readiness(missing_months, "s3", "Fish", "export_vlu")
    assert res_gap is not None and res_gap["reason"] == "missing_months"

    short = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=20, freq="MS"),
            "value": [10.0] * 20,
        }
    )
    res_short = pipeline._assess_series_readiness(short, "s4", "Fish", "export_vlu")
    assert res_short is not None and res_short["reason"] == "insufficient_history"

    complete = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=40, freq="MS"),
            "value": [10.0] * 40,
        }
    )
    assert pipeline._assess_series_readiness(complete, "s5", "Fish", "export_vlu") is None


def test_corrupt_negative_series_is_not_silently_skipped(temp_dir, monkeypatch):
    cfg = AppConfig(base_dir=temp_dir, min_series_length_for_forecast=36)
    pipeline = AquaTradePipeline(cfg)

    bad_ts = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=48, freq="MS"),
            "value": [-5.0] + [10.0] * 47,
        }
    )
    monkeypatch.setattr(pipeline.repository, "get_top_commodities", lambda n=5: ["Fish"])
    monkeypatch.setattr(pipeline.repository, "get_time_series", lambda **kwargs: bad_ts)

    with pytest.raises(ValueError, match="nonnegative"):
        pipeline.run_forecasting(top_n=1, horizon_months=6, target_metrics=["export_vlu"])


def test_avg_champion_mape_ignores_nan_and_handles_all_nan(capsys):
    mixed = [
        _make_dummy_result("s1", 0.10),
        _make_dummy_result("s2", float("nan"), r2=float("nan")),
        _make_dummy_result("s3", 0.30),
    ]
    avg_mixed = AquaTradePipeline._compute_avg_champion_mape(mixed)
    assert avg_mixed == pytest.approx(0.20)

    all_nan = [
        _make_dummy_result("s1", float("nan")),
        _make_dummy_result("s2", float("nan")),
    ]
    avg_all_nan = AquaTradePipeline._compute_avg_champion_mape(all_nan)
    assert math.isnan(avg_all_nan)

    # Console reporter handles NaN MAPE/R2 gracefully without crashing
    ConsoleReporter.print_leaderboard(mixed)
    ConsoleReporter.print_forecast_table(mixed[1], limit=1)
    captured = capsys.readouterr().out
    assert "N/A" in captured


def test_autopilot_all_zero_targets_yields_null_avg_mape(temp_dir, sample_raw_df):
    raw_df = _build_continuous_raw_df(sample_raw_df, periods=48)
    raw_df["AMOUNT"] = 0.0
    csv_path = temp_dir / "zero_raw.csv"
    raw_df.to_csv(csv_path, index=False)

    cfg = AppConfig(
        base_dir=temp_dir,
        raw_data_path=csv_path,
        processed_db_path=temp_dir / "zero.duckdb",
        models_dir=temp_dir / "models",
        experiments_dir=temp_dir / "experiments",
        reports_dir=temp_dir / "reports",
        default_top_n_commodities=1,
        default_target_metrics=["export_vlu"],
        default_forecast_horizon=3,
        min_series_length_for_forecast=36,
        default_test_split_months=12,
    )
    pipeline = AquaTradePipeline(cfg)
    summary = pipeline.run_autopilot()

    assert summary["total_forecasts"] == 1
    assert summary["avg_champion_mape"] is None
    runs = pipeline.tracker.get_runs()
    assert runs[0]["metrics"]["avg_champion_mape"] is None


def test_app_config_wiring_candidates_metrics_and_tables(temp_dir, sample_raw_df):
    raw_df = _build_continuous_raw_df(sample_raw_df, periods=48)
    csv_path = temp_dir / "wired_raw.csv"
    raw_df.to_csv(csv_path, index=False)

    cfg = AppConfig(
        base_dir=temp_dir,
        raw_data_path=csv_path,
        processed_db_path=temp_dir / "wired.duckdb",
        models_dir=temp_dir / "models",
        experiments_dir=temp_dir / "experiments",
        reports_dir=temp_dir / "reports",
        fact_table_name="custom_fact_trade",
        dim_commodity_table_name="custom_dim_commodity",
        dim_geography_table_name="custom_dim_geography",
        fact_forecast_table_name="custom_fact_forecasts",
        candidate_models=["SeasonalNaive", "RidgeRegression"],
        default_top_n_commodities=1,
        default_target_metrics=["export_qty"],
        default_forecast_horizon=3,
        min_series_length_for_forecast=36,
        default_test_split_months=12,
    )
    pipeline = AquaTradePipeline(cfg)
    summary = pipeline.run_autopilot()

    # Only 1 commodity x 1 configured metric = 1 forecast
    assert summary["total_forecasts"] == 1
    models = pipeline.registry.list_models()
    assert list(models.keys()) == [
        f"{pipeline.repository.get_top_commodities(1)[0]}__export_qty__World"
    ]

    # Check only configured candidates were evaluated in the saved forecast report
    forecast_reports = list(cfg.reports_dir.glob("forecast_*.json"))
    assert len(forecast_reports) == 1
    report_data = json.loads(forecast_reports[0].read_text(encoding="utf-8"))
    evaluated_names = [c["model_name"] for c in report_data["candidate_evaluations"]]
    assert set(evaluated_names) == {"SeasonalNaive", "RidgeRegression"}
    assert len(evaluated_names) == 2

    # Check custom DuckDB tables & views exist and hold persisted records
    tables_df = pipeline.db_client.execute_query("SELECT table_name FROM information_schema.tables")
    table_names = set(tables_df["table_name"].tolist())
    assert "custom_fact_trade" in table_names
    assert "custom_dim_commodity" in table_names
    assert "custom_dim_geography" in table_names
    assert "custom_fact_forecasts" in table_names

    fc_df = pipeline.repository.get_forecasts()
    assert len(fc_df) == 3
    assert set(fc_df["target_metric"].unique()) == {"export_qty"}


def test_forecast_service_and_repository_reject_invalid_config(temp_dir):
    with pytest.raises(ValueError, match="Unsupported candidate model"):
        ForecastService(candidate_models=["UnknownModel"])
    with pytest.raises(ValueError, match="non-empty"):
        ForecastService(candidate_models=[])

    client = DuckDBClient(temp_dir / "bad.duckdb")
    with pytest.raises(ValueError, match="Invalid SQL table identifier"):
        DuckDBTradeRepository(client, fact_table_name="fact_trade; DROP TABLE x")


def test_registry_persists_feature_columns_sklearn_version_and_portable_paths(
    temp_dir, synthetic_time_series
):
    forecaster = ForecastService(
        test_split_months=12,
        min_series_length=24,
        candidate_models=["RidgeRegression"],
    )
    result, model_obj = forecaster.run_tournament(
        time_series_df=synthetic_time_series,
        series_id="TestSalmon__export_vlu__World",
        commodity_desc="TestSalmon",
        target_metric="export_vlu",
        horizon_months=6,
    )
    assert result.champion_model == "RidgeRegression"
    assert result.feature_columns == FeatureEngineer.get_feature_columns()
    assert len(result.feature_columns) == 21

    registry = ModelRegistry(temp_dir / "models")
    artifact_path = registry.register_model(
        model_object=model_obj,
        series_id=result.series_id,
        commodity_desc=result.commodity_desc,
        target_metric=result.target_metric,
        champion_model_name=result.champion_model,
        metrics=result.evaluation.to_dict(),
        feature_columns=result.feature_columns,
    )

    loaded_model, meta = registry.load_model(result.series_id)
    assert meta["artifact_path"] == artifact_path.name
    assert not Path(meta["artifact_path"]).is_absolute()
    assert "\\" not in meta["artifact_path"]
    assert meta["feature_columns"] == FeatureEngineer.get_feature_columns()
    assert meta["sklearn_version"] == sklearn.__version__
    assert loaded_model is not None

    # Auto-extraction of feature_names_in_ when feature_columns is omitted
    X_df = pd.DataFrame({"feat_a": [1.0, 2.0, 3.0], "feat_b": [4.0, 5.0, 6.0]})
    y = np.array([10.0, 20.0, 30.0])
    est = Ridge().fit(X_df, y)
    registry.register_model(
        model_object=est,
        series_id="AutoFeat__export_vlu__World",
        commodity_desc="AutoFeat",
        target_metric="export_vlu",
        champion_model_name="RidgeRegression",
        metrics={"mae": 0.1},
    )
    _, auto_meta = registry.load_model("AutoFeat__export_vlu__World")
    assert auto_meta["feature_columns"] == ["feat_a", "feat_b"]
    assert auto_meta["sklearn_version"] == sklearn.__version__


def test_tracker_log_artifact_normalizes_absolute_paths(temp_dir):
    tracker = ExperimentTracker(temp_dir / "data" / "experiments")
    run_id = tracker.start_run("portability_check")
    report_path = temp_dir / "data" / "reports" / "forecast_123.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("{}", encoding="utf-8")

    tracker.log_artifact(str(report_path.resolve()))
    completed = tracker.end_run("SUCCESS")

    assert completed["artifacts"] == ["reports/forecast_123.json"]
    run_file = temp_dir / "data" / "experiments" / f"{run_id}.json"
    stored = json.loads(run_file.read_text(encoding="utf-8"))
    assert stored["artifacts"] == ["reports/forecast_123.json"]
