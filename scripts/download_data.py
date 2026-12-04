"""Download and verify the UCI dataset only (no training).

Usage:  python -m scripts.download_data            # uses the local copy if present
        python -m scripts.download_data --force     # download again
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.download import DatasetDownloadError, download_dataset  # noqa: E402
from src.data.loader import DatasetFileError, load_station_csv  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging_utils import get_logger, setup_logging  # noqa: E402

logger = get_logger("download_data")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify the Beijing air-quality dataset.")
    parser.add_argument("--force", action="store_true", help="Download again even if files exist.")
    args = parser.parse_args()
    setup_logging()
    cfg = load_config()
    station = cfg["dataset"]["station"]
    try:
        raw_dir = download_dataset(cfg["dataset"]["url"], cfg["paths"]["raw_dir"],
                                   force=args.force, station=station)
        raw = load_station_csv(raw_dir, station)
    except (DatasetDownloadError, DatasetFileError, FileNotFoundError) as exc:
        logger.error("Dataset step failed: %s", exc)
        return 1
    dates = raw["year"].astype(str) + "-" + raw["month"].astype(str).str.zfill(2)
    print(f"Station: {station}")
    print(f"Rows: {len(raw):,}")
    print(f"Period: {dates.min()} to {dates.max()}")
    print(f"Files in {raw_dir}: {len(list(Path(raw_dir).rglob('*.csv')))} CSV file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
