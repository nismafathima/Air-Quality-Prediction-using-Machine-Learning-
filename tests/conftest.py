import copy

import pytest

from src.pipeline import train_from_clean_data
from src.utils.config import load_config
from tests.helpers import make_clean_frame


@pytest.fixture(scope="session")
def tiny_cfg(tmp_path_factory):
    """Configuration pointing every output at a temp folder, with small, fast models."""
    cfg = copy.deepcopy(load_config())
    root = tmp_path_factory.mktemp("aq")
    cfg["paths"] = {
        "raw_dir": root / "raw",
        "processed_csv": root / "processed" / "clean.csv",
        "reports_dir": root / "reports",
        "model_dir": root / "models",
        "mlruns_dir": root / "mlruns",
        "log_path": root / "logs" / "predictions.csv",
    }
    cfg["split"] = {"train_end": "2013-12-31 23:00:00", "val_end": "2014-02-28 23:00:00"}
    cfg["model"]["candidates"] = ["linear_regression", "random_forest"]
    cfg["model"]["random_forest"]["n_estimators"] = 20
    cfg["model"]["permutation_importance_rows"] = 300
    cfg["model"]["permutation_repeats"] = 2
    cfg["mlflow"]["enabled"] = False
    return cfg


@pytest.fixture(scope="session")
def clean_frame():
    return make_clean_frame()


@pytest.fixture(scope="session")
def trained_summary(tiny_cfg, clean_frame):
    return train_from_clean_data(clean_frame.copy(), tiny_cfg)
