"""Per-image patch-feature cache (task A1.4).

Features depend only on the image and the feature configuration (backbone, weights, layers,
patch size, dimension, preprocessing preset), so each image is computed once and shared by
every seed, split and memory setting. One float16 ``.npy`` per image:

    {features_dir}/{preset}-{sha256(config)[:12]}/{image_id}.npy     (P, 1024) float16
    {features_dir}/{preset}-{sha256(config)[:12]}/config.json        the full configuration

``features_dir`` defaults to ``argus.utils.config.features_dir()``: ``$ARGUS_FEATURES_DIR``,
else ``artifacts/features``. P is 784 for ``patchcore`` (224 px, 1.6 MB per image) and 1,024 for
``deng`` (256 px, 2.1 MB). On Colab the cache lives on the local disk and is regenerated each
session (the setup notebook sets ``ARGUS_FEATURES_DIR``).

Never served silently:

- **A different configuration.** The folder name hashes ``feature_config(preset)``, which holds
  the preset's actual geometry and normalisation, the weights' URL and ``FEATURE_VERSION``;
  ``config.json`` is compared on every open and a mismatch raises.
- **Features from another extractor.** An injected ``extractor=`` needs its own ``config=``,
  which may not equal a real configuration; random weights (``weights=None``) are part of the
  configuration, so they get their own folder.
- **A bad file.** Every array is checked on load (shape, dtype, finite) and before writing;
  a bad file raises ValueError naming it instead of being recomputed.

Writes go to a unique temporary file in the target folder and then ``os.replace``, so parallel
writers and interrupted runs never leave a half-written ``.npy``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import Wide_ResNet50_2_Weights

from argus.data.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_preset,
    image_transform,
    input_size,
    load_image,
)
from argus.features.backbone import WEIGHTS, Backbone, device_name, resolve_device
from argus.features.patch_features import DIM, PATCH, patch_features
from argus.utils import config as paths

log = logging.getLogger(__name__)

# Bump whenever patch_features, Backbone or the transforms change what they compute, so that
# features cached by the old code get a new folder instead of being served.
FEATURE_VERSION = 1
STRIDE = 8  # layer2's stride: P = (input side / 8) ** 2
LOAD_WORKERS = 4  # threads decoding the next batch while the current one runs
# check(): cached and fresh features agree when every value is within one float16 step plus
# this. Devices differ by up to ~5e-6 in float32 (A1.3), which near zero spans several float16
# steps; measured Mac MPS vs Colab T4: at most one step + 9.5e-7.
CHECK_ATOL = 1e-5
CONFIG_FILE = "config.json"
# How features are stored. as_stored() applies the same rounding to fresh features, so the
# detector (A2.5) scores exactly what the pipeline reads from the cache (C3 rule 1).
STORAGE_DTYPE = np.float16
STORAGE_TORCH_DTYPE = torch.float16


def as_stored(feats: torch.Tensor) -> torch.Tensor:
    """Fresh features rounded to the cache's storage dtype and back to float32, on their device:
    the values the cache would hold. Raises ValueError if any value is not finite afterwards
    (NaN, inf or float16 overflow), the same inputs the cache refuses to write."""
    out = feats.to(STORAGE_TORCH_DTYPE).to(torch.float32)
    if not torch.isfinite(out).all():
        raise ValueError(
            "features contain NaN or inf, or overflow the cache's storage dtype "
            f"({np.dtype(STORAGE_DTYPE).name})"
        )
    return out


Extractor = Callable[[list[Image.Image]], np.ndarray]  # images -> (B, P, D)


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _backbone_part(weights: str | None) -> dict:
    url = Wide_ResNet50_2_Weights[weights].url if weights else None
    return {
        "backbone": "wide_resnet50_2",
        "weights": weights,
        "weights_url": url,  # contains the file's hash prefix
        "layers": ["layer2", "layer3"],
        "patch": PATCH,
        "dim": DIM,
        "normalize": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "storage": np.dtype(STORAGE_DTYPE).name,  # "float16": part of the key
        "feature_version": FEATURE_VERSION,
    }


# The preset-independent part, as canonical JSON. memory/bank.py keys banks on the full
# folder name (cache.root.name), which covers this plus the preset geometry.
BACKBONE_CONFIG = _canonical(_backbone_part(WEIGHTS))


def feature_config(preset: str, weights: str | None = WEIGHTS) -> dict:
    """Everything that determines a cached array: backbone part plus the preset's geometry."""
    return {
        **_backbone_part(weights),
        "preset": preset,
        "geometry": dataclasses.asdict(get_preset(preset)),
        "input_size": list(input_size(preset)),
    }


def folder_name(preset: str, config: dict) -> str:
    return f"{preset}-{hashlib.sha256(_canonical(config).encode()).hexdigest()[:12]}"


def feature_shape(preset: str) -> tuple[int, int]:
    h, w = input_size(preset)
    return (h // STRIDE) * (w // STRIDE), DIM


def backbone_extractor(
    preset: str, device: str = "auto", weights: str | None = WEIGHTS
) -> Extractor:
    """The real extractor: transform, ``Backbone``, ``patch_features``, float32 numpy."""
    dev = resolve_device(device)
    net = Backbone(weights).to(dev)
    transform = image_transform(preset)

    def extract(images: list[Image.Image]) -> np.ndarray:
        x = torch.stack([transform(im) for im in images]).to(dev)
        feats, _ = patch_features(net, x)
        return feats.cpu().numpy()

    extract.device = dev  # for config.json's written_by
    return extract


def _atomic_write(path: Path, write: Callable) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class FeatureCache:
    """Cached features for one preset and configuration (see the module docstring).

    ``device`` (through ``resolve_device``) and ``batch_size`` (default 16 on CUDA and MPS, 4 on
    CPU, where batch 16 was about 4x slower per image) only matter when something is computed,
    and are not part of the key: devices differ by at most 5e-6, below float16 rounding. The
    devices that wrote into a folder are listed in its ``config.json`` under ``written_by``.
    ``workers``: threads that load the next batch's images while the current batch runs.
    """

    def __init__(
        self,
        preset: str,
        *,
        data_dir: Path | None = None,
        features_dir: Path | None = None,
        device: str = "auto",
        batch_size: int | None = None,
        extractor: Extractor | None = None,
        config: dict | None = None,
        workers: int = LOAD_WORKERS,
    ):
        self.preset = preset
        self.shape = feature_shape(preset)
        if extractor is None:
            if config is not None:
                raise ValueError("config= is only for an injected extractor=")
            self.config = json.loads(_canonical(feature_config(preset)))  # tuples -> lists
        else:
            if config is None:
                raise ValueError(
                    "an injected extractor= needs its own config= (for example "
                    "feature_config(preset, weights=None) or {'test': ...}), so that its "
                    "features can never be filed under the real backbone's key"
                )
            if config == json.loads(_canonical(feature_config(preset))):
                raise ValueError("an injected extractor= cannot use the real feature_config")
            self.config = json.loads(_canonical(config))
        self.device = resolve_device(device)
        self.batch_size = batch_size or (4 if self.device.type == "cpu" else 16)
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        self.workers = workers
        self.data_dir = Path(data_dir) if data_dir is not None else paths.data_dir()
        base = Path(features_dir) if features_dir is not None else paths.features_dir()
        self.root = base / folder_name(preset, self.config)
        self._extractor = extractor
        self._written_by_recorded = False
        self.hits = self.misses = 0
        self.computed_s = 0.0
        self._check_config_file()

    # --- configuration file ------------------------------------------------------------------

    def _check_config_file(self) -> None:
        path = self.root / CONFIG_FILE
        if not path.is_file():
            return
        try:
            stored = json.loads(path.read_text())["config"]
        except (ValueError, KeyError) as e:
            raise ValueError(f"{path} is unreadable ({e}); delete the folder to rebuild it") from e
        if stored != self.config:
            diff = sorted(k for k in stored.keys() | self.config.keys()
                          if stored.get(k) != self.config.get(k))  # fmt: skip
            raise ValueError(
                f"{path} does not match the current feature configuration (differs in: "
                f"{', '.join(diff)}). The folder name should have changed; something edited "
                "the file or the hash. Delete the folder to rebuild it."
            )

    def _record_writer(self) -> None:
        if self._written_by_recorded:
            return
        path = self.root / CONFIG_FILE
        writer = getattr(self._extractor, "device", None)
        name = device_name(writer) if writer is not None else "injected extractor"
        doc = {"config": self.config, "written_by": []}
        if path.is_file():
            doc = json.loads(path.read_text())
        if name not in doc.setdefault("written_by", []):
            doc["written_by"].append(name)
            text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
            _atomic_write(path, lambda f: f.write(text.encode()))
        self._written_by_recorded = True

    # --- extraction -------------------------------------------------------------------------

    @property
    def extractor(self) -> Extractor:
        if self._extractor is None:  # only build the CNN if something is missing
            self._extractor = backbone_extractor(self.preset, str(self.device))
        return self._extractor

    def path(self, image_id: str) -> Path:
        return self.root / f"{image_id}.npy"

    def _image_path(self, image_id: str, given: dict[str, str]) -> Path:
        return self.data_dir / given.get(image_id, f"{image_id}.png")

    def _load_image(self, image_id: str, given: dict[str, str]) -> Image.Image:
        path = self._image_path(image_id, given)
        if not path.is_file():
            raise FileNotFoundError(f"image {image_id!r} not found at {path}")
        return load_image(self.data_dir, path.relative_to(self.data_dir).as_posix())

    def _compute(self, missing: list[str], given: dict[str, str]) -> None:
        batches = [
            missing[s : s + self.batch_size] for s in range(0, len(missing), self.batch_size)
        ]
        start = time.perf_counter()
        pool = ThreadPoolExecutor(self.workers) if self.workers > 0 else None
        try:

            def submit(batch):
                if pool is None:
                    return [self._load_image(i, given) for i in batch]
                return [pool.submit(self._load_image, i, given) for i in batch]

            pending = submit(batches[0])
            for n, batch in enumerate(batches):
                images = pending if pool is None else [f.result() for f in pending]
                if n + 1 < len(batches):  # decode the next batch while this one runs
                    pending = submit(batches[n + 1])
                feats = np.asarray(self.extractor(images))
                if feats.shape != (len(batch), *self.shape):
                    raise ValueError(
                        f"extractor returned {feats.shape} for {len(batch)} images, expected "
                        f"{(len(batch), *self.shape)}"
                    )
                if not np.isfinite(feats).all():
                    bad = [i for i, f in zip(batch, feats, strict=True) if not np.isfinite(f).all()]
                    raise ValueError(f"extractor returned NaN or inf for {bad}; nothing written")
                with np.errstate(over="ignore"):  # overflow is caught just below
                    halves = feats.astype(STORAGE_DTYPE)
                if not np.isfinite(halves).all():
                    raise ValueError(f"features of {batch} overflow float16; nothing written")
                self._record_writer()
                for image_id, f16 in zip(batch, halves, strict=True):
                    _atomic_write(self.path(image_id), lambda f, a=f16: np.save(f, a))
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
        self.computed_s += time.perf_counter() - start

    def _load(self, image_id: str, out: np.ndarray) -> None:
        path = self.path(image_id)
        hint = "delete it so that it is recomputed"
        try:
            arr = np.load(path, allow_pickle=False)
        except (ValueError, OSError, EOFError) as e:
            raise ValueError(f"cannot read cached features {path} ({e}); {hint}") from e
        if arr.dtype != STORAGE_DTYPE or arr.shape != self.shape:
            raise ValueError(
                f"cached features {path} are {arr.dtype} {arr.shape}, expected float16 "
                f"{self.shape}; {hint}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"cached features {path} contain NaN or inf; {hint}")
        out[...] = arr

    def _given(self, ids: list[str], paths: Sequence[str] | None) -> dict[str, str]:
        if paths is None:
            return {}
        if len(paths) != len(ids):
            raise ValueError(f"{len(paths)} paths for {len(ids)} image ids")
        return dict(zip(ids, paths, strict=True))

    def fill(self, image_ids: Sequence[str], paths: Sequence[str] | None = None) -> int:
        """Compute and store whatever is not cached yet, without loading anything; returns how
        many images were computed. ``paths`` as in ``get_features``."""
        ids = list(image_ids)
        given = self._given(ids, paths)
        unique = list(dict.fromkeys(ids))
        missing = [i for i in unique if not self.path(i).is_file()]
        hits = len(unique) - len(missing)
        self.hits += hits
        self.misses += len(missing)
        if not missing:
            log.debug("feature cache %s: %d hits, nothing computed", self.root.name, hits)
            return 0
        t0 = time.perf_counter()
        self._compute(missing, given)
        el = time.perf_counter() - t0
        log.info(
            "feature cache %s: %d hits, %d computed in %.1f s (%.1f images/s), folder %.2f GB",
            self.root.name,
            hits,
            len(missing),
            el,
            len(missing) / el if el else float("inf"),
            self.size_bytes() / 1e9,
        )
        return len(missing)

    def get_features(
        self, image_ids: Sequence[str], paths: Sequence[str] | None = None
    ) -> np.ndarray:
        """float16 (len(image_ids), P, D) in the given order (duplicates allowed), computing
        only what is not cached. ``paths``: the C1 ``path`` of each id, relative to the data
        directory (default ``{image_id}.png``). Missing images raise FileNotFoundError."""
        ids = list(image_ids)
        self.fill(ids, paths)
        out = np.empty((len(ids), *self.shape), STORAGE_DTYPE)  # filled in place: no np.stack
        for k, image_id in enumerate(ids):
            self._load(image_id, out[k])
        return out

    def check(self, image_ids: Sequence[str], paths: Sequence[str] | None = None) -> dict:
        """Recompute cached images without writing and compare with the cache.

        Returns the number of images, how many are bit-identical, the largest absolute
        difference, the largest difference in float16 steps (spacing at the larger magnitude),
        the largest excess over one float16 step, and ``ok``: every value within one float16
        step plus CHECK_ATOL. The same device should be bit-identical.
        """
        ids = list(dict.fromkeys(image_ids))
        given = self._given(list(image_ids), paths)
        exact, max_steps, max_abs, excess = 0, 0.0, 0.0, 0.0
        for s in range(0, len(ids), self.batch_size):
            batch = ids[s : s + self.batch_size]
            cached = np.empty((len(batch), *self.shape), STORAGE_DTYPE)
            for k, image_id in enumerate(batch):
                if not self.path(image_id).is_file():
                    raise FileNotFoundError(f"{image_id!r} is not cached in {self.root}")
                self._load(image_id, cached[k])
            fresh = np.asarray(self.extractor([self._load_image(i, given) for i in batch]))
            fresh = fresh.astype(STORAGE_DTYPE)
            for a, b in zip(fresh, cached, strict=True):
                exact += bool(np.array_equal(a, b))
                a32, b32 = a.astype(np.float32), b.astype(np.float32)
                diff = np.abs(a32 - b32)
                step = np.spacing(np.maximum(np.abs(a), np.abs(b))).astype(np.float32)
                max_steps = max(max_steps, float((diff / step).max()))
                max_abs = max(max_abs, float(diff.max()))
                excess = max(excess, float((diff - step).max()))
        return {
            "images": len(ids),
            "exact": exact,
            "max_abs": max_abs,
            "max_steps": max_steps,
            "max_excess": excess,
            "ok": excess <= CHECK_ATOL,
        }

    # --- reporting --------------------------------------------------------------------------

    def _files(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        return [p for p in self.root.rglob("*.npy") if not p.name.endswith(".tmp")]

    def size_bytes(self) -> int:
        """Bytes of cached ``.npy`` files plus ``config.json``; temporary files are ignored."""
        cfg = self.root / CONFIG_FILE
        return sum(p.stat().st_size for p in self._files()) + (
            cfg.stat().st_size if cfg.is_file() else 0
        )

    def stats(self) -> dict:
        """Counts since this object was created, plus the folder's current size."""
        return {
            "hits": self.hits,
            "misses": self.misses,
            "computed_s": self.computed_s,
            "images_per_s": self.misses / self.computed_s if self.computed_s else None,
            "size_bytes": self.size_bytes(),
            "files": len(self._files()),
        }
