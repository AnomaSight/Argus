"""The public detector API (contract C3, task A2.5).

    det = argus.load_detector("artifacts/banks/mvtec_ad/hazelnut/m10/seed20260801")
    score, heatmap = det.score(image)

**C3 rule 1 (same scores as the pipeline).** Each chunk goes through the pipeline's own steps:
``image_transform`` (RGB, the bank's preset), ``patch_features``, then **``as_stored``**, which
rounds the features to the feature cache's storage dtype (float16) exactly as A1.4 stores them,
then ``score_images`` (A2.4's one scoring path). A2.6 scores from the cache, so both score the
same float16 features: identical on the device that wrote the cache, within about 2e-5 across
devices. Without the rounding, fresh float32 features differ by up to 1.5e-4 (screw m100,
m10), outside rule 1's ``rtol=1e-4``.

**Rule 2.** ``batch_size`` only chunks the work. **Rule 3.** A detector is not thread-safe and
has no lock: callers serialise calls per detector (the backend keeps its own lock). **Rule 4.**
Scoring never writes files and never changes the bank or the input image.

The bank is loaded through A2.3's ``load_bank`` (dtype, length, folder and ``meta.json``
checks) and held as float32 on the device. One backbone per process and normalised device
(``"cuda"`` and ``"cuda:0"`` share one), created under a lock, is shared by every bank.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from PIL import Image

from argus.data.transforms import image_transform, view_transform
from argus.features.backbone import Backbone, device_name, resolve_device
from argus.features.cache import as_stored
from argus.features.patch_features import patch_features
from argus.memory.bank import load_bank
from argus.scoring.patchcore import score_images

BACKBONE_WEIGHTS: str | None = "IMAGENET1K_V1"  # tests set None to avoid the download


class Detector(Protocol):
    @property
    def info(self) -> dict: ...

    def score(self, image: Image.Image) -> tuple[float, np.ndarray]: ...

    def score_batch(
        self, images: list[Image.Image], batch_size: int = 16
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def input_view(self, image: Image.Image) -> Image.Image: ...


_BACKBONES: dict[tuple[str | None, str], Backbone] = {}
_BACKBONE_LOCK = threading.Lock()


def _device_key(device: str | torch.device) -> str:
    """One key per physical device: cuda becomes cuda:<current index>, mps:0 becomes mps."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    if dev.type in ("cpu", "mps"):
        dev = torch.device(dev.type)
    return str(dev)


def _backbone(weights: str | None, device: str | torch.device) -> Backbone:
    """One backbone per process, weights and device, shared by every loaded bank."""
    key = (weights, _device_key(device))
    with _BACKBONE_LOCK:  # the backend may load banks from worker threads
        net = _BACKBONES.get(key)
        if net is None:
            net = _BACKBONES[key] = Backbone(weights).to(key[1])
    return net


def _check_images(images) -> None:
    if isinstance(images, (str, bytes)) or not isinstance(images, Sequence):
        raise TypeError(f"images must be a list of PIL images, got {type(images).__name__}")
    for i, im in enumerate(images):
        if not isinstance(im, Image.Image):
            raise TypeError(f"images[{i}] is {type(im).__name__}, expected a PIL image")


class PatchCoreDetector:
    """A memory bank plus the shared backbone. Not thread-safe: one call at a time (C3 rule 3)."""

    def __init__(self, folder: Path, device: torch.device):
        bank = load_bank(folder)  # FileNotFoundError / ValueError, as C3 says
        info = bank.info
        self._device = device
        self._info = {**info, "device": device_name(device)}
        self._size = tuple(info["input_size"])
        self._bank = torch.from_numpy(bank.features).to(device, torch.float32)
        self._net = _backbone(BACKBONE_WEIGHTS, device)
        self._transform = image_transform(info["preprocess"])
        self._view = view_transform(info["preprocess"])

    @property
    def info(self) -> dict:
        return dict(self._info)

    def input_view(self, image: Image.Image) -> Image.Image:
        _check_images([image])
        return self._view(image)

    def score(self, image: Image.Image) -> tuple[float, np.ndarray]:
        scores, maps = self.score_batch([image], batch_size=1)
        return float(scores[0]), maps[0]

    def score_batch(
        self, images: list[Image.Image], batch_size: int = 16
    ) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}")
        _check_images(images)
        if not images:
            return np.zeros(0, np.float32), np.zeros((0, *self._size), np.float32)
        all_scores, all_maps = [], []
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            x = torch.stack([self._transform(im) for im in chunk]).to(self._device)
            scores, maps = self._score_tensor(x)
            all_scores.append(scores)
            all_maps.append(maps)
        return np.concatenate(all_scores), np.concatenate(all_maps)

    def _score_tensor(
        self, x: torch.Tensor, *, reweight_b: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Preprocessed (B, 3, H, W) on the device -> scores and heatmaps (internal).

        The detector's whole scoring path after preprocessing; A2.6 times exactly this for
        C2's ``ms_per_image``. ``reweight_b`` is only for non-protocol pipeline runs."""
        feats, grid = patch_features(self._net, x)
        return score_images(as_stored(feats), grid, self._bank, self._size, reweight_b=reweight_b)


def load_detector(path: str | Path, device: str = "auto") -> Detector:
    """Load a saved bank folder (C3). FileNotFoundError if it or its bank.json is missing,
    ValueError for an unsupported schema_version or an invalid bank (A2.3's checks)."""
    folder = Path(path)
    if not folder.is_dir():
        raise FileNotFoundError(f"no bank folder at {folder}")
    return PatchCoreDetector(folder, resolve_device(device))
