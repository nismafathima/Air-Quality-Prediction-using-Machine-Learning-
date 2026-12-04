"""Versioned model registry.

Layout:
    models/versions/vN/model.joblib + metadata.json   (immutable history)
    models/current/model.joblib + metadata.json        (copy used by the API)
"""

from __future__ import annotations

import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from src.utils.config import config_hash
from src.utils.io_utils import read_json, write_json
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)
MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"


class ModelNotFoundError(FileNotFoundError):
    """No trained model is available in the registry."""


def _next_version(versions_dir: Path) -> str:
    versions_dir.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in versions_dir.iterdir():
        match = re.fullmatch(r"v(\d+)", path.name) if path.is_dir() else None
        if match:
            numbers.append(int(match.group(1)))
    return f"v{max(numbers) + 1 if numbers else 1}"


def save_model_version(model: Any, metadata: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    model_root = Path(cfg["paths"]["model_dir"])
    versions_dir = model_root / "versions"
    version = _next_version(versions_dir)
    version_dir = versions_dir / version
    version_dir.mkdir(parents=True)

    full_metadata = {
        **metadata,
        "model_version": version,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_hash": config_hash(cfg),
    }
    joblib.dump(model, version_dir / MODEL_FILENAME)
    write_json(version_dir / METADATA_FILENAME, full_metadata)

    current = model_root / "current"
    current.mkdir(parents=True, exist_ok=True)
    shutil.copy2(version_dir / MODEL_FILENAME, current / MODEL_FILENAME)
    shutil.copy2(version_dir / METADATA_FILENAME, current / METADATA_FILENAME)
    logger.info("Registered model %s at %s", version, version_dir)
    return {"version": version, "version_dir": version_dir, "current_dir": current,
            "metadata": full_metadata}


def load_current(model_dir: str | Path) -> tuple[Any, dict[str, Any]]:
    current = Path(model_dir) / "current"
    model_path, meta_path = current / MODEL_FILENAME, current / METADATA_FILENAME
    if not model_path.exists() or not meta_path.exists():
        raise ModelNotFoundError(
            f"No trained model found in {current}. Run: python -m scripts.run_pipeline")
    return joblib.load(model_path), read_json(meta_path)


def load_current_metadata(model_dir: str | Path) -> dict[str, Any]:
    meta_path = Path(model_dir) / "current" / METADATA_FILENAME
    if not meta_path.exists():
        raise ModelNotFoundError(f"No model metadata found at {meta_path}.")
    return read_json(meta_path)
