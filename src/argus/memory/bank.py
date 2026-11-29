"""Memory banks for every setting from one greedy run, saved per C3 (task A2.3).

m100 keeps every support patch. m10 is the first int(0.1 N) of the greedy order, m1 the first
int(0.01 N) and aso the first k* (A2.2, the protocol's ASO rule): all prefixes of one
selection, so one greedy run (A2.1) gives all four banks.

Folder (C3): artifacts/banks/{dataset}/{category}/{setting}/seed{n}/
  bank.json       C3 info minus device; the only file other code may read (written last)
  features.npy    float16 (coreset_size, dim), the selected support patches
  meta.json       internal (layout_version 2): sizes, timings, split and feature keys,
                  greedy info, the full config behind config_hash, support image ids
  greedy.npz      m10 only: order, d, seconds of the greedy run (``load_greedy``)
  aso_curve.csv   aso only: ASO's curve with k* marked, plus aso_curve.json (P4.2)

**config_hash** (per setting) is sha256 of a canonical JSON config (``bank_config``) over what
determines that bank: the split manifest's SHA-256, the feature cache key (backbone weights,
preset geometry, FEATURE_VERSION), the preprocess, and for the sampled settings the greedy
parameters and the rounding of k, plus the ASO rule for ``aso``. Changing the ASO rule
changes only ``aso``'s hash, so only its thresholds go stale (C4). **A2.6 must copy the bank's
config_hash from bank.json into run.json, not compute its own**, so C3's "same as the matching
C2 run.json" holds by construction.

**Timing** (C2 setup_s): seconds of greedy selection to reach the bank's size, excluding
support feature extraction (cached, the same for every setting); 0 for m100. ASO only knows k*
after the full 10% run, so its meta.json also records ``aso_search_s = seconds[k10 - 1]``.

**Devices**: greedy is reproducible only for the same device and method (A2.1), so banks are
saved and never rebuilt implicitly; meta.json records the device. On a Mac, ``device="cpu"``
is about 3 times faster than MPS for greedy (hazelnut: 23 s against 72 s).
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from argus.data import splits, verify
from argus.data.transforms import input_size
from argus.memory.aso import DEFAULT as ASO_NORMALISATION
from argus.memory.aso import AsoResult, aso
from argus.memory.greedy_coreset import PROJECTION_DIM, Coreset, greedy_coreset
from argus.utils import config as paths

SCHEMA_VERSION = 1  # bank.json (C3)
LAYOUT_VERSION = 2  # meta.json and the internal files (not C3)
SETTINGS = ("m100", "m10", "m1", "aso")
INFO_KEYS = (
    "dataset category setting seed config_hash preprocess input_size coreset_size bank_mb"
).split()
FRACTIONS = {"m10": 0.10, "m1": 0.01}
_PERCENT = {"m10": 10, "m1": 1}  # exact integer arithmetic for int(N * p)
ROUNDING = "int"  # k = max(1, int(N * p)), as the official PatchCore code
GREEDY_METHOD = "matvec"
META_KEYS = (
    "layout_version setting setup_s coreset_fraction n_support_patches k feature_key "
    "manifest_sha256 support_ids patches_per_image greedy rounding config config_hash"
).split()


def setting_sizes(n: int) -> dict[str, int]:
    """{"m10": max(1, int(0.1 n)), "m1": max(1, int(0.01 n))}, in exact integer arithmetic."""
    return {s: max(1, n * pct // 100) for s, pct in _PERCENT.items()}


def bank_config(
    dataset: str,
    category: str,
    seed: int,
    setting: str,
    preprocess: str,
    *,
    manifest_sha256: str | None,
    feature_key: str | None,
    greedy: dict | None = None,
    aso_normalisation: str | None = None,
) -> dict:
    """The canonical config behind a bank's config_hash: only what determines that bank.

    ``greedy``: {"projection_dim", "method"}; defaults to this module's greedy call. Ignored
    for m100. ``aso_normalisation`` defaults to the protocol's rule; used only for aso.
    """
    if setting not in SETTINGS:
        raise ValueError(f"setting must be one of {SETTINGS}, got {setting!r}")
    cfg = {
        "layout_version": LAYOUT_VERSION,
        "dataset": dataset,
        "category": category,
        "seed": int(seed),
        "setting": setting,
        "preprocess": preprocess,
        "manifest_sha256": manifest_sha256,
        "feature_key": feature_key,
    }
    if setting != "m100":
        g = greedy or {"projection_dim": PROJECTION_DIM, "method": GREEDY_METHOD}
        cfg["greedy"] = {
            "projection_dim": int(g["projection_dim"]),
            "method": g["method"],
            "k10_fraction": FRACTIONS["m10"],
            "rounding": ROUNDING,
        }
        if setting in FRACTIONS:
            cfg["fraction"] = FRACTIONS[setting]
        else:
            cfg["aso"] = {"normalisation": aso_normalisation or ASO_NORMALISATION}
    return cfg


def bank_configs(dataset, category, seed, preprocess, **kw) -> dict[str, dict]:
    """``bank_config`` for every setting."""
    return {s: bank_config(dataset, category, seed, s, preprocess, **kw) for s in SETTINGS}


def config_hash(config: dict) -> str:
    """sha256 of the canonical JSON (sorted keys, compact) of ``config``, first 12 hex."""
    text = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


@dataclass(frozen=True, eq=False)
class Bank:
    info: dict  # C3 info keys except device
    features: np.ndarray  # float16 (coreset_size, dim)
    setup_s: float
    coreset_fraction: float
    meta: dict = field(default_factory=dict)  # internal; see the module docstring
    aso: AsoResult | None = None  # aso bank only, after build_banks (not reloaded)


def build_banks(
    support: np.ndarray,
    *,
    dataset: str,
    category: str,
    seed: int,
    preprocess: str,
    manifest_sha256: str | None = None,
    feature_key: str | None = None,
    support_ids: list[str] | None = None,
    device: str = "auto",
) -> tuple[dict[str, Bank], Coreset]:
    """support: (N, D) float16/float32 patch features of every support image, image by image
    (``support_ids`` order, if given). One greedy run to k10, four banks."""
    support = np.asarray(support)
    if support.ndim != 2 or 0 in support.shape:
        raise ValueError(f"support must be a non-empty (N, D) array, got shape {support.shape}")
    if support.dtype not in (np.float16, np.float32):
        raise ValueError(f"support must be float16 or float32, got {support.dtype}")
    n, dim = support.shape
    patches_per_image = None
    if support_ids is not None:
        support_ids = [str(i) for i in support_ids]
        if not support_ids or n % len(support_ids):
            raise ValueError(
                f"{n} support patches do not split evenly over {len(support_ids)} images"
            )
        patches_per_image = n // len(support_ids)

    sizes = setting_sizes(n)
    k10 = sizes["m10"]
    coreset = greedy_coreset(support, k10, seed=seed, device=device, method=GREEDY_METHOD)
    greedy = {"projection_dim": PROJECTION_DIM, "method": coreset.info["method"]}
    result = aso(coreset.d, n_total=n, normalisation=ASO_NORMALISATION)
    sizes = {"m100": n, **sizes, "aso": result.k}
    configs = bank_configs(
        dataset,
        category,
        seed,
        preprocess,
        manifest_sha256=manifest_sha256,
        feature_key=feature_key,
        greedy=greedy,
        aso_normalisation=ASO_NORMALISATION,
    )
    greedy_meta = {
        **coreset.info,
        "projection_dim": PROJECTION_DIM,
        "k10": k10,
        "seconds_total": float(coreset.seconds[-1]),
    }
    banks = {}
    for setting in SETTINGS:
        k = sizes[setting]
        rows = support if setting == "m100" else support[coreset.order[:k]]
        h = config_hash(configs[setting])
        info = {
            "dataset": dataset,
            "category": category,
            "setting": setting,
            "seed": int(seed),
            "config_hash": h,
            "preprocess": preprocess,
            "input_size": list(input_size(preprocess)),
            "coreset_size": int(k),
            "bank_mb": round(k * dim * 4 / 2**20, 2),  # as held for search: float32
        }
        setup_s = 0.0 if setting == "m100" else coreset.setup_s(k)
        meta = {
            "layout_version": LAYOUT_VERSION,
            "setting": setting,
            "setup_s": setup_s,
            "coreset_fraction": k / n,
            "n_support_patches": n,
            "k": dict(sizes),
            "feature_key": feature_key,
            "manifest_sha256": manifest_sha256,
            "support_ids": support_ids,
            "patches_per_image": patches_per_image,
            "greedy": greedy_meta,
            "rounding": ROUNDING,
            "config": configs[setting],
            "config_hash": h,
        }
        if setting == "aso":
            meta["aso_search_s"] = float(coreset.seconds[k10 - 1])
            meta["aso"] = result.summary()
        banks[setting] = Bank(
            info={key: info[key] for key in INFO_KEYS},
            features=rows.astype(np.float16, copy=False),
            setup_s=setup_s,
            coreset_fraction=k / n,
            meta=meta,
            aso=result if setting == "aso" else None,
        )
    return banks, coreset


def bank_dir(artifacts: Path, info: dict) -> Path:
    return (
        Path(artifacts)
        / "banks"
        / info["dataset"]
        / info["category"]
        / info["setting"]
        / f"seed{info['seed']}"
    )


def _dump(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def _existing_hash(folder: Path) -> str | None:
    try:
        return read_bank_json(folder)["config_hash"]
    except (FileNotFoundError, ValueError):
        return None


def _write_folder(tmp: Path, setting: str, bank: Bank, coreset: Coreset) -> None:
    """Into a fresh temporary folder: features, meta, extras, then bank.json last."""
    np.save(tmp / "features.npy", bank.features)
    (tmp / "meta.json").write_text(_dump(bank.meta), encoding="utf-8")
    if setting == "m10":
        np.savez(tmp / "greedy.npz", order=coreset.order, d=coreset.d, seconds=coreset.seconds)
    if setting == "aso" and bank.aso is not None:
        bank.aso.save_curve(tmp / "aso_curve.csv")  # + aso_curve.json
    body = {"schema_version": SCHEMA_VERSION, **bank.info}
    (tmp / "bank.json").write_text(_dump(body), encoding="utf-8")


def save_banks(
    banks: dict[str, Bank], coreset: Coreset, artifacts: Path, *, force: bool = False
) -> dict[str, Path]:
    """Write each bank's C3 folder atomically: built in a temporary sibling with bank.json
    last, then swapped in. An existing folder with the same config_hash is replaced (a
    rebuild); a different or unreadable one raises FileExistsError unless ``force``.
    Every folder is checked before anything is written."""
    targets = {s: bank_dir(artifacts, b.info) for s, b in banks.items()}
    for setting, folder in targets.items():
        if folder.exists() and not force:
            old, new = _existing_hash(folder), banks[setting].info["config_hash"]
            if old != new:
                raise FileExistsError(
                    f"{folder} holds a bank with config_hash {old} (None: unreadable), not "
                    f"{new}; pass force=True (argus banks --force) to replace it"
                )
    for setting, bank in banks.items():
        folder = targets[setting]
        folder.parent.mkdir(parents=True, exist_ok=True)
        token = secrets.token_hex(4)
        tmp = folder.parent / f".{folder.name}.tmp-{token}"
        old = folder.parent / f".{folder.name}.old-{token}"
        tmp.mkdir()
        moved = False
        try:
            _write_folder(tmp, setting, bank, coreset)
            if folder.exists():
                os.replace(folder, old)  # a directory cannot replace a non-empty one
                moved = True
            os.replace(tmp, folder)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            if moved and not folder.exists():
                os.replace(old, folder)
            raise
        if moved:
            shutil.rmtree(old, ignore_errors=True)
    return targets


def read_bank_json(folder: Path) -> dict:
    """bank.json, checked. Raises FileNotFoundError or ValueError (C3)."""
    path = Path(folder) / "bank.json"
    if not path.is_file():
        raise FileNotFoundError(f"no bank.json in {folder}")
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"unreadable bank.json in {folder}: {e}") from e
    if body.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported bank.json schema_version {body.get('schema_version')!r} in {folder}"
        )
    missing = [k for k in INFO_KEYS if k not in body]
    if missing:
        raise ValueError(f"bank.json in {folder} is missing {missing}")
    return {k: body[k] for k in INFO_KEYS}


def load_bank(folder: Path) -> Bank:
    """A saved bank, validated: bank.json matches the folder path, meta.json is complete and
    agrees, features.npy is float16 (coreset_size, D). Features are returned as stored.
    FileNotFoundError for a missing folder or bank.json; ValueError otherwise."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"no bank folder at {folder}")
    info = read_bank_json(folder)
    described = (info["dataset"], info["category"], info["setting"], f"seed{info['seed']}")
    if folder.resolve().parts[-4:] != described:
        raise ValueError(
            f"bank.json in {folder} describes {'/'.join(described)}, which does not match "
            "the folder path"
        )
    meta_path = folder / "meta.json"
    if not meta_path.is_file():
        raise ValueError(f"no meta.json in {folder}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"unreadable meta.json in {folder}: {e}") from e
    missing = [k for k in META_KEYS if k not in meta]
    if missing:
        raise ValueError(f"meta.json in {folder} is missing {missing}")
    if meta["config_hash"] != info["config_hash"] or meta["setting"] != info["setting"]:
        raise ValueError(f"meta.json and bank.json in {folder} disagree")
    try:
        features = np.load(folder / "features.npy", allow_pickle=False)
    except (OSError, ValueError) as e:
        raise ValueError(f"unreadable features.npy in {folder}: {e}") from e
    if features.dtype != np.float16 or features.ndim != 2:
        raise ValueError(
            f"features.npy in {folder} must be 2-D float16, got {features.dtype} {features.shape}"
        )
    if len(features) != info["coreset_size"]:
        raise ValueError(
            f"features.npy in {folder} has {len(features)} rows, bank.json says "
            f"coreset_size {info['coreset_size']}"
        )
    return Bank(info, features, meta["setup_s"], meta["coreset_fraction"], meta)


def load_greedy(folder: Path) -> dict[str, np.ndarray]:
    """order, d (d[0] = inf) and seconds of the greedy run, from the m10 folder."""
    path = Path(folder) / "greedy.npz"
    if not path.is_file():
        raise FileNotFoundError(f"no greedy.npz in {folder} (it is in the m10 folder)")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in ("order", "d", "seconds")}


def saved_hashes(artifacts: Path, dataset: str, category: str, seed: int) -> dict:
    """{setting: config_hash of the saved bank, or None if missing or unreadable}."""
    out = {}
    for s in SETTINGS:
        info = {"dataset": dataset, "category": category, "setting": s, "seed": seed}
        out[s] = _existing_hash(bank_dir(artifacts, info))
    return out


# --- Real banks: support features from the C1 manifest -----------------------------------------


@dataclass(frozen=True, eq=False)
class SupportSet:
    features: np.ndarray  # (N, D) float16, image by image in manifest order
    image_ids: list[str]
    manifest_sha256: str
    patches_per_image: int
    feature_key: str  # the feature cache folder, e.g. patchcore-fda740ca555e
    preset: str
    manifest: Path


def manifest_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def support_features(
    dataset: str,
    category: str,
    seed: int,
    *,
    cache=None,
    artifacts_dir: Path | None = None,
    data_dir: Path | None = None,
    config_path: Path | None = None,
) -> SupportSet:
    """The C1 manifest's ``support`` rows, in manifest order, through the feature cache (A1.4).

    ``cache``: a FeatureCache for the dataset's preset (default: a new one, device "auto").
    """
    preset = verify.load_config(dataset, config_path)["preprocess"]
    path = splits.manifest_path(artifacts_dir or paths.artifacts_dir(), dataset, category, seed)
    if not path.is_file():
        raise FileNotFoundError(f"no split manifest at {path}; run `make splits` first")
    sha = manifest_sha256(path)
    rows = [r for r in splits.read_manifest(path) if r["role"] == "support"]
    if not rows:
        raise ValueError(f"no support rows in {path}")
    if cache is None:
        from argus.features.cache import FeatureCache

        cache = FeatureCache(preset, data_dir=data_dir)
    if cache.preset != preset:
        raise ValueError(f"{dataset} uses preset {preset!r}, the cache is {cache.preset!r}")
    ids = [r["image_id"] for r in rows]
    feats = cache.get_features(ids, [r["path"] for r in rows])
    return SupportSet(
        features=feats.reshape(-1, feats.shape[-1]),
        image_ids=ids,
        manifest_sha256=sha,
        patches_per_image=int(feats.shape[1]),
        feature_key=cache.root.name,
        preset=preset,
        manifest=path,
    )
