"""Application paths and offline-by-default Hugging Face settings."""

from __future__ import annotations

import os
import sys
from pathlib import Path


APP_NAME = "LinguaLive"


def configure_environment() -> None:
    """Keep model downloads local and disable Hugging Face telemetry.

    This must run before ``huggingface_hub`` is imported.
    """
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    cache = models_dir()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_CACHE", str(cache))


def app_dir() -> Path:
    if sys.platform == "win32":
        root = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
        return root / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "lingualive"


def models_dir() -> Path:
    return app_dir() / "models"


def config_path() -> Path:
    return app_dir() / "config.json"


def log_path() -> Path:
    return app_dir() / "lingualive.log"
