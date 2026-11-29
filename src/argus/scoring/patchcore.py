"""PatchCore scoring (task A2.4, PatchCore paper Sec. 3.3, Eqs. 6-7).

Patch score: the Euclidean distance to the nearest memory-bank patch (k = 1, exact, through
A1.5's ``knn``). Image score: the largest patch score. Heatmap: ``heatmaps`` (bilinear
upsampling, Gaussian sigma = 4). ``score_images`` runs both and is **the one scoring path**
shared by the detector (A2.5) and the pipeline (A2.6), so they give identical scores (C3 rule 1).

Differences from the official patchcore-inspection code (fcaa92f), both documented choices:

- **Squared distances.** ``NearestNeighbourScorer`` uses ``faiss.IndexFlatL2``, which returns
  *squared* L2. We keep Euclidean distances, as PatchCore Eq. 6 (||.||_2), Deng and the C2
  units do. The max commutes with squaring, so the image score is the square root of the
  official one: the image ranking, image AUROC and which images a calibrated (order-statistic)
  threshold flags are identical. Heatmaps are not a monotone transform of each other after
  smoothing, so pixel AUROC and PRO can differ slightly from the official numbers (A2.7).
- **k = 1.** The official CLI's ``--anomaly_scorer_num_nn`` defaults to 5 (the mean over the 5
  nearest squared distances), but every command in its README passes 1, as do the paper's
  results and Deng. We use k = 1 and a plain max.

Eq. 7's reweighting (``reweight_b``, b >= 2) is off by default: the official code has none, and
the experiment protocol (D1) does not use it.
"""

from __future__ import annotations

import numpy as np
import torch

from argus.memory.search import knn
from argus.scoring.heatmap import heatmaps


def _check(features: torch.Tensor, bank: torch.Tensor, reweight_b: int | None) -> None:
    if features.ndim != 3 or bank.ndim != 2 or features.shape[-1] != bank.shape[-1]:
        raise ValueError(
            f"features {tuple(features.shape)} and bank {tuple(bank.shape)} must be "
            "(B, P, D) and (N, D) with the same D"
        )
    if len(bank) == 0:
        raise ValueError("the bank is empty")
    if features.device != bank.device:
        raise ValueError(f"features are on {features.device}, the bank on {bank.device}")
    if reweight_b is not None and (
        not isinstance(reweight_b, (int, np.integer)) or isinstance(reweight_b, bool)
        or reweight_b < 2
    ):  # fmt: skip
        raise ValueError(
            f"reweight_b must be None (off) or an int >= 2, got {reweight_b!r} "
            "(b = 1 would make every Eq. 7 weight 0)"
        )


@torch.inference_mode()
def score_patches(
    features: torch.Tensor, bank: torch.Tensor, reweight_b: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """features (B, P, D), bank (N, D) on the same device (any float dtype; pass the bank as a
    float32 tensor already on the device for speed). Returns image scores (B,) and patch
    scores (B, P), both float32 on that device. ``reweight_b``: Eq. 7 with b nearest
    neighbours of the matched bank patch (capped at N). Raises ValueError for bad shapes, an
    empty bank, mixed devices, a bad ``reweight_b`` or non-finite scores."""
    _check(features, bank, reweight_b)
    b, p, d = features.shape
    dist, idx = knn(features.reshape(b * p, d), bank, k=1)
    patch = dist[:, 0].reshape(b, p)
    image, where = patch.max(dim=1) if p else (patch.new_zeros(b), None)
    if reweight_b is not None and b and p:
        image = image * _eq7_weights(features, bank, where, idx[:, 0].reshape(b, p), reweight_b)
    if not torch.isfinite(image).all():
        raise ValueError("non-finite image score (C2 requires finite scores)")
    return image.float(), patch.float()


def _eq7_weights(features, bank, where, nn_idx, b_nn: int) -> torch.Tensor:
    """w = 1 - exp(|m_test - m*|) / sum over N_b(m*) of exp(|m_test - m|), per image."""
    rows = torch.arange(len(features), device=features.device)
    m_test = features[rows, where].float()  # (B, D) the most anomalous test patch
    bank32 = bank.float()
    m_star = bank32[nn_idx[rows, where]]  # (B, D) its nearest bank patch
    _, nb = knn(m_star, bank32, k=min(b_nn, len(bank)))  # N_b(m*), includes m* itself
    d_all = torch.linalg.vector_norm(m_test[:, None, :] - bank32[nb], dim=-1)  # (B, b)
    d_star = torch.linalg.vector_norm(m_test - m_star, dim=-1)
    # Softmax form, numerically safe: exp(d*) / sum exp(d) = exp(d* - logsumexp(d)).
    return 1 - torch.exp(d_star - torch.logsumexp(d_all, dim=1))


@torch.inference_mode()
def score_images(
    features: torch.Tensor,
    grid: tuple[int, int],
    bank: torch.Tensor,
    size: tuple[int, int],
    *,
    reweight_b: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The shared scoring path: ``score_patches`` then ``heatmaps``.

    features (B, P, D) and grid from ``patch_features``; bank (N, D) on the same device; size
    the input (H, W). Returns image scores float32 (B,) and heatmaps float32 (B, H, W), as numpy
    on the CPU. No feature extraction: the detector and the pipeline each do their own.
    """
    image, patch = score_patches(features, bank, reweight_b)
    maps = heatmaps(patch, grid, size)
    return image.cpu().numpy().astype(np.float32, copy=False), maps
