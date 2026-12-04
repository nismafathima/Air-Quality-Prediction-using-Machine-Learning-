import copy

import pytest

mlflow = pytest.importorskip("mlflow")

from src.pipeline import train_from_clean_data  # noqa: E402


def test_pipeline_logs_run_to_mlflow(tiny_cfg, clean_frame, tmp_path):
    cfg = copy.deepcopy(tiny_cfg)
    cfg["mlflow"]["enabled"] = True
    cfg["paths"] = {**cfg["paths"],
                    "mlruns_dir": tmp_path / "mlruns",
                    "model_dir": tmp_path / "models",
                    "reports_dir": tmp_path / "reports",
                    "processed_csv": tmp_path / "clean.csv"}
    summary = train_from_clean_data(clean_frame.copy(), cfg)
    run_id = summary["mlflow_run_id"]
    assert run_id
    run = mlflow.get_run(run_id)
    assert "selected_test_MAE" in run.data.metrics
    assert run.data.params["selected_model"] == summary["selected_model"]
