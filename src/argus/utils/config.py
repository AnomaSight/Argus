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


# --- Run configs (A2.6) ------------------------------------------------------------------------

DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
# Keys the dataset config (A1.1) and an experiment config may add to the defaults.
DATASET_KEYS = {"dataset", "root", "source", "preprocess", "seeds", "categories"}
EXPERIMENT_KEYS = {"name", "split"}
# c1: the study's C1 splits. full_train: A2.7's paper-comparison baseline (every train/good
# image as support, the original test set as test), MVTec AD only; protocol rule 6.
SPLITS = ("c1", "full_train")
FULL_TRAIN_DATASETS = ("mvtec_ad",)


def _merge(base: dict, over: dict) -> dict:
    """Deep merge: dicts merge key by key, everything else (lists too) is replaced."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else v
    return out


def _yaml(path: Path) -> dict:
    import yaml

    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_run_config(
    experiment: str | Path,
    dataset: str,
    overrides: dict | None = None,
    *,
    dataset_config: str | Path | None = None,
) -> dict:
    """default.yaml <- configs/datasets/{dataset}.yaml <- ``experiment`` <- ``overrides``.

    Raises ValueError for unknown keys or settings, protocol constants that differ from the
    code (k = 1, sigma = heatmap.SIGMA, float16 storage), ``reweight_b`` other than None or an
    int >= 2, or bad timing counts. Changing a protocol constant is a code and protocol
    change, not a config edit.
    """
    from argus.data import verify

    cfg = _merge(_yaml(DEFAULT_CONFIG), verify.load_config(dataset, dataset_config))
    cfg = _merge(cfg, _yaml(Path(experiment)))
    cfg = _merge(cfg, overrides or {})
    validate_run_config(cfg)
    return cfg


def validate_run_config(cfg: dict) -> None:
    import numpy as np

    from argus.features.cache import STORAGE_DTYPE
    from argus.memory.bank import SETTINGS
    from argus.scoring.heatmap import SIGMA

    allowed = set(_yaml(DEFAULT_CONFIG)) | DATASET_KEYS | EXPERIMENT_KEYS
    if unknown := sorted(set(cfg) - allowed):
        raise ValueError(f"unknown config keys {unknown}; allowed: {sorted(allowed)}")
    settings = cfg.get("settings") or []
    if not settings or not set(settings) <= set(SETTINGS):
        raise ValueError(f"settings must be a non-empty subset of {SETTINGS}, got {settings}")
    split = cfg.get("split", "c1")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "full_train" and cfg.get("dataset") not in FULL_TRAIN_DATASETS:
        raise ValueError(
            f"split full_train is the MVTec AD paper-comparison baseline (A2.7) only, not "
            f"{cfg.get('dataset')!r}; ISP-AD's Deng reproduction (A3.2) uses the C1 splits"
        )
    root = (cfg.get("outputs") or {}).get("root", "")
    if not isinstance(root, str) or Path(root).is_absolute() or ".." in Path(root).parts:
        raise ValueError(
            f"outputs.root must be a relative path under the artifacts dir with no '..', "
            f"got {root!r}"
        )
    s = cfg["scoring"]
    constants = {
        "k": (s.get("k"), 1),
        "sigma": (s.get("sigma"), SIGMA),
        "feature_storage": (s.get("feature_storage"), np.dtype(STORAGE_DTYPE).name),
    }
    for name, (got, want) in constants.items():
        if got != want:
            raise ValueError(
                f"scoring.{name} is {got!r}, but the code and the protocol fix it at {want!r}; "
                "changing it is a code and protocol change, not a config edit"
            )
    b = s.get("reweight_b")
    if b is not None and (not isinstance(b, int) or isinstance(b, bool) or b < 2):
        raise ValueError(f"scoring.reweight_b must be null or an int >= 2, got {b!r}")
    bs = s.get("batch_size")
    if not isinstance(bs, int) or isinstance(bs, bool) or bs < 1:
        raise ValueError(f"scoring.batch_size must be an int >= 1, got {bs!r}")
    t = cfg["timing"]
    if not (isinstance(t.get("warmup"), int) and t["warmup"] >= 0):
        raise ValueError(f"timing.warmup must be an int >= 0, got {t.get('warmup')!r}")
    if not (isinstance(t.get("images"), int) and t["images"] >= 1):
        raise ValueError(f"timing.images must be an int >= 1, got {t.get('images')!r}")


def config_digest(cfg: dict) -> str:
    """sha256 of the canonical JSON of ``cfg``, first 12 hex: for logs and run.json's
    ``pipeline`` block. Not C2's config_hash, which is copied from the bank (A2.3)."""
    import hashlib
    import json

    text = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:12]
