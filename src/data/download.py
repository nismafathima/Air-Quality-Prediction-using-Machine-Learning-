"""Automatic dataset download, extraction and integrity checks.

Source
    UCI Machine Learning Repository, dataset id 501, "Beijing Multi-Site Air Quality".
    Dataset page : https://archive.ics.uci.edu/dataset/501
    Download     : https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip
    DOI          : 10.24432/C5RK5G  (licence CC BY 4.0)

Archive layout (verified on the dataset page): the outer ZIP contains an inner ZIP
(PRSA2017_Data_20130301-20170228.zip) which contains one CSV file per station.
"""

from __future__ import annotations

import os
import time
import zipfile
from pathlib import Path

import requests

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)
ZIP_NAME = "air_quality_raw.zip"
CHUNK_SIZE = 64 * 1024


class DatasetDownloadError(RuntimeError):
    """The dataset could not be downloaded, verified or extracted."""


def station_files(raw_dir: str | Path, station: str) -> list[Path]:
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return []
    return sorted(p for p in raw_dir.rglob("*.csv") if station.lower() in p.name.lower())


def dataset_present(raw_dir: str | Path, station: str | None = None) -> bool:
    raw_dir = Path(raw_dir)
    if station:
        return bool(station_files(raw_dir, station))
    return raw_dir.exists() and any(raw_dir.rglob("*.csv"))


def _fetch_to_file(url: str, dest: Path, timeout: int) -> None:
    """Stream the URL into dest and check the byte count against Content-Length when reliable."""
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        expected = response.headers.get("Content-Length")
        encoding = response.headers.get("Content-Encoding", "identity")
        written = 0
        with dest.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    fh.write(chunk)
                    written += len(chunk)
    # Compressed transfers report the compressed size, so only compare when no encoding is applied.
    if expected is not None and encoding in ("identity", "") and written != int(expected):
        raise DatasetDownloadError(f"Incomplete download: received {written} of {expected} bytes.")


def _download_with_retries(url: str, dest: Path, timeout: int, attempts: int, backoff: float) -> None:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            _fetch_to_file(url, dest, timeout)
            return
        except (requests.RequestException, DatasetDownloadError) as exc:
            last_error = exc
            logger.warning("Download attempt %d/%d failed: %s", attempt, attempts, exc)
            if attempt < attempts:
                time.sleep(backoff * attempt)
    raise DatasetDownloadError(
        f"Could not download the dataset from {url} after {attempts} attempts: {last_error}"
    ) from last_error


def _extract_archives(raw_dir: Path, zip_path: Path) -> None:
    """Extract the outer archive and any nested archives (the UCI file contains one)."""
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(raw_dir)
    processed: set[Path] = {zip_path}
    while True:
        pending = [p for p in raw_dir.rglob("*.zip") if p not in processed]
        if not pending:
            break
        for nested in pending:
            processed.add(nested)
            if zipfile.is_zipfile(nested):
                with zipfile.ZipFile(nested) as archive:
                    archive.extractall(nested.parent)
            else:
                logger.warning("Skipping nested file that is not a valid ZIP: %s", nested.name)


def download_dataset(url: str, raw_dir: str | Path, force: bool = False, station: str | None = None,
                     timeout: int = 120, attempts: int = 3, backoff: float = 2.0) -> Path:
    """Download and extract the dataset into raw_dir.

    Skips the download when the station's CSV is already present (unless force=True).
    The file is written to a temporary .part name and only renamed after it is complete,
    so an interrupted download never leaves a half-written ZIP behind.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if dataset_present(raw_dir, station) and not force:
        logger.info("Dataset already present in %s; skipping download.", raw_dir)
        return raw_dir

    zip_path = raw_dir / ZIP_NAME
    part_path = raw_dir / (ZIP_NAME + ".part")
    logger.info("Downloading dataset from %s", url)
    try:
        _download_with_retries(url, part_path, timeout, attempts, backoff)
        if not zipfile.is_zipfile(part_path):
            raise DatasetDownloadError(
                "The downloaded file is not a valid ZIP archive. The link may be wrong or the transfer corrupted.")
        os.replace(part_path, zip_path)
        _extract_archives(raw_dir, zip_path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise DatasetDownloadError(f"The dataset archive could not be extracted: {exc}") from exc
    finally:
        part_path.unlink(missing_ok=True)

    if not dataset_present(raw_dir, station):
        zip_path.unlink(missing_ok=True)
        target = f" for station '{station}'" if station else ""
        raise DatasetDownloadError(f"Archive extracted but no CSV files{target} were found.")
    logger.info("Dataset extracted to %s", raw_dir)
    return raw_dir
