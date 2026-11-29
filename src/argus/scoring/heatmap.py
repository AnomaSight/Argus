"""Heatmaps from patch scores (task A2.4), as the official PatchCore ``RescaleSegmentor``.

Reshape to the patch grid, bilinearly upsample to the input size (``align_corners=False``) on
the scores' device, then Gaussian-smooth each map on the CPU with scipy (sigma = 4,
``mode="reflect"``, ``truncate=4.0``: scipy's defaults, pinned so a future scipy cannot change
them). Values stay in the units of the image score; bilinear upsampling and the Gaussian are
both convex combinations, so ``heatmap.max() <= score`` and is usually lower (C2).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

SIGMA = 4
MODE = "reflect"
TRUNCATE = 4.0


def _pair(name: str, value) -> tuple[int, int]:
    try:
        h, w = value
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be two positive ints, got {value!r}") from None
    ok = all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v > 0 for v in (h, w))
    if not ok:
        raise ValueError(f"{name} must be two positive ints, got {value!r}")
    return int(h), int(w)


def heatmaps(
    patch_scores: torch.Tensor, grid: tuple[int, int], size: tuple[int, int]
) -> np.ndarray:
    """patch_scores (B, h*w) -> float32 (B, H, W), with (h, w) = ``grid``, (H, W) = ``size``."""
    gh, gw = _pair("grid", grid)
    size = _pair("size", size)
    if patch_scores.ndim != 2 or patch_scores.shape[-1] != gh * gw:
        raise ValueError(
            f"patch_scores must be (B, {gh * gw}) for grid {gh} x {gw}, "
            f"got {tuple(patch_scores.shape)}"
        )
    if len(patch_scores) == 0:
        return np.zeros((0, *size), np.float32)
    x = patch_scores.reshape(-1, 1, gh, gw).float()
    with torch.inference_mode():
        up = F.interpolate(x, size=size, mode="bilinear", align_corners=False)[:, 0]
    up = up.cpu().numpy()
    return np.stack(
        [gaussian_filter(m, sigma=SIGMA, mode=MODE, truncate=TRUNCATE) for m in up]
    ).astype(np.float32, copy=False)
