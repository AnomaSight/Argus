"""Repo-wide path defaults shared by the CLI and the data modules.

``ARGUS_DATA_DIR``, ``ARGUS_ARTIFACTS_DIR`` and ``ARGUS_FEATURES_DIR`` come from the
environment; a relative value is taken relative to the repo root, as in ``.env.example``.
Unset, they default to ``<repo>/data``, ``<repo>/artifacts`` and ``<artifacts>/features``.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _env_dir(name: str, default: str) -> Path:
    value = os.environ.get(name) or default
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def data_dir() -> Path:
    """``$ARGUS_DATA_DIR``, else ``<repo>/data``."""
    return _env_dir("ARGUS_DATA_DIR", "data")


def artifacts_dir() -> Path:
    """``$ARGUS_ARTIFACTS_DIR``, else ``<repo>/artifacts``."""
    return _env_dir("ARGUS_ARTIFACTS_DIR", "artifacts")


def features_dir() -> Path:
    """``$ARGUS_FEATURES_DIR``, else ``artifacts_dir()/features`` (A1.4's feature cache)."""
    if os.environ.get("ARGUS_FEATURES_DIR"):
        return _env_dir("ARGUS_FEATURES_DIR", "")
    return artifacts_dir() / "features"
