"""Run the full training pipeline: download, clean, EDA, train, evaluate, register, track.

Usage:  python -m scripts.run_pipeline [--force-download]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import run_training_pipeline  # noqa: E402
from src.utils.logging_utils import setup_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and register the PM2.5 model.")
    parser.add_argument("--force-download", action="store_true", help="Re-download the dataset.")
    args = parser.parse_args()
    setup_logging()
    summary = run_training_pipeline(force_download=args.force_download)
    printable = {k: summary[k] for k in ("model_version", "selected_model", "selection_metric",
                                         "validation_metrics", "test_metrics", "split_rows",
                                         "mlflow_run_id")}
    print(json.dumps(printable, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
