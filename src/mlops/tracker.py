"""MLOps Experiment Tracker for pipeline and model training runs."""

import json
from src.mlops.storage import write_json
import uuid
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd


class ExperimentTracker:
    """Tracks training runs, metrics, parameters, dataset signatures, and artifacts."""

    def __init__(self, experiments_dir: Path):
        self.experiments_dir = Path(experiments_dir)
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.runs_file = self.experiments_dir / "runs.json"
        self._current_run: Optional[Dict[str, Any]] = None

    def start_run(self, experiment_name: str, tags: Optional[Dict[str, str]] = None) -> str:
        """Starts a new experiment run session."""
        if self._current_run is not None:
            raise RuntimeError("A run is already active.")
        run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self._current_run = {
            "run_id": run_id,
            "experiment_name": experiment_name,
            "start_time": datetime.now().isoformat(),
            "end_time": None,
            "status": "RUNNING",
            "tags": tags or {},
            "parameters": {},
            "metrics": {},
            "dataset_info": {},
            "artifacts": [],
        }
        write_json(self.experiments_dir / f"{run_id}.json", self._current_run)
        return run_id

    def log_param(self, key: str, value: Any) -> None:
        """Logs a single parameter to current run."""
        if self._current_run:
            self._current_run["parameters"][key] = value

    def log_params(self, params: Dict[str, Any]) -> None:
        """Logs multiple parameters."""
        if self._current_run:
            self._current_run["parameters"].update(params)

    def log_metric(self, key: str, value: float) -> None:
        """Logs a single metric value."""
        if self._current_run:
            self._current_run["metrics"][key] = float(value)

    def log_metrics(self, metrics: Dict[str, float]) -> None:
        """Logs multiple metrics."""
        if self._current_run:
            for k, v in metrics.items():
                self._current_run["metrics"][k] = float(v)

    def log_dataset_metadata(self, df: pd.DataFrame, name: str = "dataset") -> None:
        """Computes and logs dataset size and hash for data versioning."""
        if self._current_run:
            sample_bytes = df.to_csv(index=False).encode("utf-8")
            data_hash = hashlib.sha256(sample_bytes).hexdigest()
            self._current_run["dataset_info"] = {
                "name": name,
                "shape": list(df.shape),
                "columns": df.columns.tolist(),
                "content_sha256": data_hash,
            }

    def _normalize_artifact_path(self, artifact_path: str) -> str:
        """Converts artifact paths to portable POSIX relative strings."""
        raw_path = Path(artifact_path)
        if not raw_path.is_absolute():
            return raw_path.as_posix()
        resolved = raw_path.resolve()
        for anchor in (self.experiments_dir.resolve(), self.experiments_dir.resolve().parent):
            try:
                return resolved.relative_to(anchor).as_posix()
            except ValueError:
                continue
        return resolved.name

    def log_artifact(self, artifact_path: str) -> None:
        """Registers a saved artifact path as a portable relative POSIX path."""
        if self._current_run:
            self._current_run["artifacts"].append(self._normalize_artifact_path(str(artifact_path)))

    def end_run(self, status: str = "COMPLETED") -> Dict[str, Any]:
        """Finalizes and persists current run record."""
        if not self._current_run:
            raise RuntimeError("No active experiment run to end.")

        self._current_run["end_time"] = datetime.now().isoformat()
        self._current_run["status"] = status

        completed_run = self._current_run
        self._save_run(completed_run)
        self._current_run = None
        return completed_run

    def _save_run(self, run_data: Dict[str, Any]) -> None:
        """Appends run data to global runs.json and individual run file."""
        # Individual run JSON
        run_file = self.experiments_dir / f"{run_data['run_id']}.json"
        write_json(run_file, run_data)

        # Global runs list
        all_runs = []
        if self.runs_file.exists():
            all_runs = json.loads(self.runs_file.read_text(encoding="utf-8"))

        all_runs.append(
            {
                "run_id": run_data["run_id"],
                "experiment_name": run_data["experiment_name"],
                "start_time": run_data["start_time"],
                "end_time": run_data["end_time"],
                "status": run_data["status"],
                "metrics": run_data["metrics"],
                "parameters": run_data["parameters"],
            }
        )

        write_json(self.runs_file, all_runs)

    def get_runs(self) -> List[Dict[str, Any]]:
        """Reads all recorded experiment runs."""
        if self.runs_file.exists():
            return json.loads(self.runs_file.read_text(encoding="utf-8"))
        return []
