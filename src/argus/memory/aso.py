"""ASO: automatic memory size from the greedy curve (task A2.2, ASO paper Sec. 3.2, Eqs. 5-8).

Input: d(k) for k = 1..k10 from one greedy run (``Coreset.d``, ASO Eq. 4: ``d[0]`` is d(1),
usually +inf, and ``d[-1]`` is d_10%). Both axes are normalised, R(k) = sqrt(k~^2 + d~^2) is
the distance to the ideal corner (small and well covered), and k* = argmin R(k) over
1 <= k <= k10 (Eq. 8); p* = k* / N is ``fraction``.

Normalisations (``normalisation=``):

- ``"minmax"`` (default): both axes rescaled to [0, 1]: k~ = (k - 1) / (k10 - 1) and
  d~ = (d(k) - d_10%) / (d_first - d_10%), with d_first the first finite value (d(1) if
  finite, else d(2)). A flat curve (d_first == d_10% with two or more finite points) raises;
  with k10 == 2 and d(1) = inf, k* = 2. **The experiment protocol's ASO rule** (change log,
  2026-11-29): it reproduces the paper's reported sizes (k*/k10 about 0.15 on hazelnut and
  0.13 on screw, against Table 2's 0.168 and 0.130). Changing the default needs a protocol
  change (Memory settings line plus a change-log entry).
- ``"d10"``: k~ = k / k10, d~ = d(k) / d_10%, **Eq. 6 as the paper writes it.** On our curves
  it picks about half of the 10% bank (k*/k10 about 0.56 on hazelnut, 0.47 on screw), because
  d~ >= 1 everywhere pulls the optimum to the far end. Kept for comparison.
- ``"first"``: k~ = k / k10, d~ = d(k) / d_first, so d~ is in (0, 1]. For comparison.
- ``"none"``: raw k and d; k dwarfs d and the rule collapses to k* <= 2 or so (the paper's
  point).

R(1) is +inf when d(1) is, and non-finite entries of R are never chosen. On ties the smallest
k wins. With k10 == 1, k* = 1.
"""

from __future__ import annotations

import csv
import json
import numbers
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NORMALISATIONS = ("minmax", "d10", "first", "none")
DEFAULT = "minmax"  # the protocol's rule; see the module docstring


@dataclass(frozen=True)
class AsoResult:
    k: int  # k*, 1-based coreset size
    fraction: float  # k* / n_total (C3 coreset_fraction; ASO's p*)
    k10: int
    d10: float  # d(k10)
    n_total: int
    normalisation: str
    d: np.ndarray  # (k10,) float64 raw d(k) for k = 1..k10; d[0] may be inf
    k_tilde: np.ndarray  # (k10,)
    d_tilde: np.ndarray  # (k10,)
    r: np.ndarray  # (k10,) R(k); inf where d is inf

    def summary(self) -> dict:
        return {
            "k": self.k,
            "fraction": self.fraction,
            "k10": self.k10,
            "d10": self.d10,
            "n_total": self.n_total,
            "normalisation": self.normalisation,
            "k_over_k10": self.k / self.k10,
            "r_min": float(self.r[self.k - 1]),
            "d_tilde_at_k": float(self.d_tilde[self.k - 1]),
        }

    def save_curve(self, path: str | Path) -> Path:
        """Write the curve as CSV (k,d,k_tilde,d_tilde,r,chosen) and ``summary()`` as JSON next
        to it (same name, ``.json``), for the write-up figure (P4.2). Byte-deterministic."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(["k", "d", "k_tilde", "d_tilde", "r", "chosen"])
            rows = zip(self.d, self.k_tilde, self.d_tilde, self.r, strict=True)
            for i, row in enumerate(rows):
                out.writerow([i + 1, *(f"{v:.9g}" for v in row), int(i + 1 == self.k)])
        summary = json.dumps(self.summary(), indent=2, sort_keys=True) + "\n"
        path.with_suffix(".json").write_text(summary, encoding="utf-8")
        return path


def _first_finite(d: np.ndarray) -> float:
    return float(d[0]) if np.isfinite(d[0]) else float(d[1])


def aso(d, n_total: int, *, k10: int | None = None, normalisation: str = DEFAULT) -> AsoResult:
    """Pick ASO's k* from ``d`` = d(1..K) (``Coreset.d``); ``n_total``: all support patches.

    ``k10`` (default ``len(d)``) is the 10% end point: ``d[:k10]`` is used and d_10% =
    ``d[k10 - 1]``. The caller owns its rounding. Raises ValueError for a malformed curve:
    not 1-D or empty, d(1) NaN or negative, d(2..k10) not finite, negative or increasing,
    d_10% == 0, ``n_total`` not an int >= k10, ``k10`` outside 1..len(d), an unknown
    normalisation, or a flat curve under ``"minmax"``.
    """
    if normalisation not in NORMALISATIONS:
        raise ValueError(f"normalisation must be one of {NORMALISATIONS}, got {normalisation!r}")
    d = np.asarray(d, dtype=np.float64)
    if d.ndim != 1 or len(d) == 0:
        raise ValueError(f"d must be a non-empty 1-D array, got shape {d.shape}")
    if k10 is None:
        k10 = len(d)
    if not isinstance(k10, numbers.Integral) or isinstance(k10, bool) or not 1 <= k10 <= len(d):
        raise ValueError(f"k10 must be an int between 1 and len(d) = {len(d)}, got {k10!r}")
    k10 = int(k10)
    if not isinstance(n_total, numbers.Integral) or isinstance(n_total, bool) or n_total < k10:
        raise ValueError(f"n_total must be an int >= k10 = {k10}, got {n_total!r}")
    n_total = int(n_total)
    d = d[:k10].copy()
    if np.isnan(d[0]) or d[0] < 0:
        raise ValueError(f"d(1) must be +inf or finite and >= 0, got {d[0]}")
    rest = d[1:]
    if not np.all(np.isfinite(rest)):
        bad = int(np.nonzero(~np.isfinite(rest))[0][0]) + 2
        raise ValueError(f"d(2..k10) must be finite; d({bad}) = {d[bad - 1]}")
    if np.any(rest < 0):
        raise ValueError("d(2..k10) must be >= 0")
    if np.any(np.diff(rest) > 0):
        bad = int(np.nonzero(np.diff(rest) > 0)[0][0]) + 2
        raise ValueError(
            f"d(2..k10) must be non-increasing (a greedy curve); d({bad + 1}) > d({bad}). "
            "Was the right array passed?"
        )
    d10 = float(d[-1])
    if d10 == 0:
        raise ValueError(
            "d_10% = d(k10) is 0 (every point duplicates a selected one), so d~ is undefined"
        )

    k = np.arange(1, k10 + 1, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        if k10 == 1:
            k_tilde, d_tilde = (k, d) if normalisation == "none" else (np.ones(1), np.ones(1))
        elif normalisation == "d10":
            k_tilde, d_tilde = k / k10, d / d10
        elif normalisation == "first":
            k_tilde, d_tilde = k / k10, d / _first_finite(d)
        elif normalisation == "minmax":
            first = _first_finite(d)
            k_tilde = (k - 1) / (k10 - 1)
            if np.isfinite(d).sum() == 1:  # k10 == 2 with d(1) = inf: d(2) is the only point
                d_tilde = np.where(np.isfinite(d), 0.0, np.inf)
            elif first == d10:
                raise ValueError(f"minmax needs a non-flat curve; d_first = d_10% = {d10}")
            else:
                d_tilde = (d - d10) / (first - d10)
        else:
            k_tilde, d_tilde = k, d.copy()
    r = np.hypot(k_tilde, d_tilde)
    r[~np.isfinite(r)] = np.inf
    best = 1 if k10 == 1 else int(np.argmin(r)) + 1  # first minimum: ties go to the smaller k
    return AsoResult(
        k=best,
        fraction=best / n_total,
        k10=k10,
        d10=d10,
        n_total=n_total,
        normalisation=normalisation,
        d=d,
        k_tilde=k_tilde,
        d_tilde=d_tilde,
        r=r,
    )
