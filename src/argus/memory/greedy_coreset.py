"""Greedy coreset that records its selection order and d(k) (task A2.1).

PatchCore's greedy k-center selection (Algorithm 1) on a random projection of the features to
128 dimensions (Johnson-Lindenstrauss), used for selection only: the returned indices point
into the original features. Points are added one at a time, so the 1% and ASO coresets are
prefixes of the 10% run's order: one run gives every setting.

d(k), exactly as the ASO paper defines it (Sec. 3.2, Eqs. 2-4): with C_k the first k points and
delta(x; C) = min over c in C of |x - c|,

    d(k) = max over x not in C_{k-1} of delta(x; C_{k-1}),

the distance at which the k-th point is picked. ``Coreset.d[i] = d(i + 1)``: ``d[0]`` is +inf
(the first point is random; delta to the empty set is infinite) and ``d[1:]`` is
non-increasing. ``d[-1]`` is ASO's d_10% (Eq. 5) for a run to k_10%. ``Coreset.radius(k)`` is the
covering radius of the first k points (= d(k + 1), and ``final_radius`` for the last k).

Differences from the official patchcore-inspection sampler (``ApproximateGreedyCoresetSampler``
at fcaa92f), both valid choices; ASO normalises away the scale of d:

- **Start**: one seeded random point, as the ASO paper says, instead of initialising the
  distances as the mean distance to 10 random points.
- **Projection**: a Gaussian N(0, 1/128) matrix drawn on the CPU from the seed (identical on
  every device; preserves distances in expectation), instead of ``torch.nn.Linear(D, 128)``'s
  Kaiming-uniform initialisation. Skipped when D <= 128, as in the official code.

Distances are updated with the matrix-vector form |x|^2 - 2 x.c + |c|^2 (``method="matvec"``),
the arithmetic of the official ``_compute_batchwise_differences``, 2-2.5x faster than the direct
|x - c| (``method="direct"``). Two guards keep it close to exact: the projected features are
centred (a translation, so every distance is unchanged, but the norms shrink and the formula
cancels less), and squared distances below the formula's own rounding error count as 0, so
exact duplicates are at distance 0. Greedy selection is chaotic: any two arithmetics (matvec or
direct, CPU or GPU) eventually resolve a near-tie differently and then follow different, equally
valid paths. A run is reproducible for the same method on the same device.

Selected points are excluded explicitly, so ``order`` is always unique, even when every
remaining point duplicates a selected one (then d = 0 and the lowest unselected index is
taken). ``seconds`` includes the projection and setup (C2 setup_s).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from argus.features.backbone import device_name, resolve_device
from argus.utils.memory import sync

log = logging.getLogger(__name__)
PROJECTION_DIM = 128
TIMING_EVERY = 256  # steps between synchronised timestamps
CHUNK_ROWS = 65536  # rows projected at a time (only the N x 128 result is kept)
METHODS = ("matvec", "direct")
ZERO_TOL = 8  # matvec: squared distances below ZERO_TOL * eps * (|x|^2 + |c|^2) are 0


@dataclass(frozen=True)
class Coreset:
    order: np.ndarray  # (K,) int64 indices into the features, in selection order, unique
    d: np.ndarray  # (K,) float32: d[i] = ASO's d(i + 1); d[0] = inf
    seconds: np.ndarray  # (K,) float64: elapsed time, setup included, after 1..K points
    final_radius: float = 0.0  # covering radius of all K points
    info: dict = field(default_factory=dict)  # n, dim, projected, device, method

    def setup_s(self, k: int) -> float:
        """Seconds of greedy selection needed to reach k points (C2's setup_s)."""
        return float(self.seconds[k - 1])

    def radius(self, k: int) -> float:
        """Covering radius of the first k points: max over all x of delta(x; C_k)."""
        if not 1 <= k <= len(self.order):
            raise ValueError(f"k must be between 1 and {len(self.order)}, got {k}")
        return float(self.d[k]) if k < len(self.order) else self.final_radius


def _project(features, proj: torch.Tensor | None, device: torch.device, chunk_rows: int):
    """(N, D) float16/float32 -> centred (N, P) float32 on ``device``, chunk by chunk, checking
    that every value is finite. Only the result is kept: the input is never cast whole."""
    n = len(features)
    width = proj.shape[1] if proj is not None else features.shape[1]
    out = torch.empty(n, width, dtype=torch.float32, device=device)
    for s in range(0, n, chunk_rows):
        chunk = torch.as_tensor(features[s : s + chunk_rows]).to(device=device)
        chunk = chunk.to(torch.float32)
        if not torch.isfinite(chunk).all():
            raise ValueError(f"features contain NaN or inf (rows {s}..{s + len(chunk) - 1})")
        out[s : s + len(chunk)] = chunk @ proj if proj is not None else chunk
    out -= out.mean(0)  # over the whole result, so it does not depend on chunk_rows
    return out


@torch.inference_mode()
def greedy_coreset(
    features,
    k: int,
    seed: int,
    device: str | torch.device = "auto",
    method: str = "matvec",
    projection_dim: int = PROJECTION_DIM,
    chunk_rows: int = CHUNK_ROWS,
    stop: Callable[[int, float], bool] | None = None,
) -> Coreset:
    """Select k of the N rows of ``features`` (N, D) greedily, from a seeded random start.

    ``features``: a numpy array or tensor, float16 or float32 (cast to float32 chunk by
    chunk). ``device``: through ``resolve_device`` ("auto", "cpu", "mps", "cuda[:N]").
    Raises ValueError for non-2-D or empty input, k outside 1..N, NaN or inf, or an unknown
    method. See the module docstring for d(k), radius(k) and the timing.

    ``stop`` (A4.3): an optional ``stop(k, d_k) -> bool``, called after each step with the
    number of points selected and d(k) as a Python float (the stored float32 value). When it
    returns True, greedy ends there and returns that prefix of the run it would have made
    (order, d, seconds), with ``info["stopped_at"] = k``. ``CertifiedStop(k10)`` from
    ``argus.memory.aso`` is one. With ``stop=None`` nothing changes.
    """
    start_clock = time.perf_counter()
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    shape = tuple(features.shape)
    if len(shape) != 2 or shape[0] == 0 or shape[1] == 0:
        raise ValueError(f"features must be a non-empty (N, D) array, got shape {shape}")
    n, dim = shape
    if not 1 <= k <= n:
        raise ValueError(f"k must be between 1 and {n}, got {k}")
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")
    dev = resolve_device(device)

    gen = torch.Generator().manual_seed(seed)  # on the CPU: the same draw on every device
    projected = dim > projection_dim
    proj = None
    if projected:
        proj = torch.randn(dim, projection_dim, generator=gen) / projection_dim**0.5
        proj = proj.to(dev)
    first = int(torch.randint(n, (1,), generator=gen))
    x = _project(features, proj, dev, chunk_rows)
    sq = (x * x).sum(1) if method == "matvec" else None
    eps = torch.finfo(torch.float32).eps

    order = torch.empty(k, dtype=torch.long, device=dev)
    d = torch.empty(k, dtype=torch.float32, device=dev)
    min_d = torch.full((n,), float("inf"), device=dev)
    idx = torch.tensor(first, device=dev)
    current = torch.tensor(float("inf"), device=dev)  # d(1): distance to the empty set
    sync(dev)
    stamps: list[tuple[int, float]] = [(0, time.perf_counter() - start_clock)]
    stopped_at = None
    for j in range(k):
        order[j] = idx
        d[j] = current
        c = x[idx]
        if method == "matvec":
            d2 = sq - 2 * (x @ c) + sq[idx]
            d2.masked_fill_(d2 <= ZERO_TOL * eps * (sq + sq[idx]), 0.0)  # rounding noise -> 0
            dist = d2.sqrt_()
        else:
            dist = torch.linalg.vector_norm(x - c, dim=1)
        torch.minimum(min_d, dist, out=min_d)
        min_d[idx] = -1.0  # selected: never picked again (distances are >= 0)
        # First maximum: if every unselected point is at distance 0 (duplicates), this is
        # the lowest unselected index, so order stays unique.
        current, idx = torch.max(min_d, dim=0)
        if stop is not None and stop(j + 1, float(d[j])):
            stopped_at = j + 1
            sync(dev)
            stamps.append((j + 1, time.perf_counter() - start_clock))
            order, d = order[: j + 1], d[: j + 1]
            break
        if (j + 1) % TIMING_EVERY == 0 or j + 1 == k:
            sync(dev)
            stamps.append((j + 1, time.perf_counter() - start_clock))
    if stopped_at is not None:
        k = stopped_at  # the stop's stamp replaces the regular one (the loop broke first)
    steps, secs = zip(*stamps, strict=True)
    seconds = np.interp(np.arange(1, k + 1), steps, secs)
    final_radius = max(float(current), 0.0)  # all N selected: every min_d is -1
    info = {
        "n": n,
        "dim": dim,
        "projected": projected,
        "device": device_name(dev),
        "method": method,
    }
    if stopped_at is not None:
        info["stopped_at"] = stopped_at
    log.info(
        "greedy coreset: %d / %d points in %.1f s (%.2f ms per step) on %s, %s",
        k,
        n,
        seconds[-1],
        1000 * (seconds[-1] - stamps[0][1]) / k,
        info["device"],
        method,
    )
    return Coreset(order.cpu().numpy(), d.cpu().numpy(), seconds, final_radius, info)
