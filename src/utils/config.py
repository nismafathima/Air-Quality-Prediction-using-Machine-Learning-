"""Configuration loading with environment-variable overrides."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

load_dotenv(PROJECT_ROOT / ".env")


def resolve_path(value: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration. MODEL_DIR and LOG_PATH environment variables override paths."""
    config_path = resolve_path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    cfg["paths"] = {key: resolve_path(value) for key, value in cfg["paths"].items()}
    if os.getenv("MODEL_DIR"):
        cfg["paths"]["model_dir"] = resolve_path(os.environ["MODEL_DIR"])
    if os.getenv("LOG_PATH"):
        cfg["paths"]["log_path"] = resolve_path(os.environ["LOG_PATH"])
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """Short fingerprint of the modelling configuration (paths and MLflow settings excluded)."""
    payload = {k: v for k, v in cfg.items() if k not in ("paths", "mlflow")}
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]
