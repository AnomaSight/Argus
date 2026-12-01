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
import math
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


def _check_curve(d: np.ndarray, end: str) -> None:
    """A greedy curve d(1..K) as ``aso`` takes it; ``end`` names K in the messages."""
    if np.isnan(d[0]) or d[0] < 0:
        raise ValueError(f"d(1) must be +inf or finite and >= 0, got {d[0]}")
    rest = d[1:]
    if not np.all(np.isfinite(rest)):
        bad = int(np.nonzero(~np.isfinite(rest))[0][0]) + 2
        raise ValueError(f"d(2..{end}) must be finite; d({bad}) = {d[bad - 1]}")
    if np.any(rest < 0):
        raise ValueError(f"d(2..{end}) must be >= 0")
    if np.any(np.diff(rest) > 0):
        bad = int(np.nonzero(np.diff(rest) > 0)[0][0]) + 2
        raise ValueError(
            f"d(2..{end}) must be non-increasing (a greedy curve); d({bad + 1}) > d({bad}). "
            "Was the right array passed?"
        )


def _minmax_axes(d: np.ndarray, k10: int, d_end: float) -> tuple[np.ndarray, np.ndarray]:
    """The protocol's axes for d(1..len(d)): k~ = (k - 1) / (k10 - 1) and
    d~ = (d(k) - d_end) / (d_first - d_end). ``aso`` passes d_end = d_10%, ``aso_early_stop``
    its estimate. The caller checks d_first != d_end."""
    k = np.arange(1, len(d) + 1, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (k - 1) / (k10 - 1), (d - d_end) / (_first_finite(d) - d_end)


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
    _check_curve(d, "k10")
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
            if np.isfinite(d).sum() == 1:  # k10 == 2 with d(1) = inf: d(2) is the only point
                k_tilde = (k - 1) / (k10 - 1)
                d_tilde = np.where(np.isfinite(d), 0.0, np.inf)
            elif first == d10:
                raise ValueError(f"minmax needs a non-flat curve; d_first = d_10% = {d10}")
            else:
                k_tilde, d_tilde = _minmax_axes(d, k10, d10)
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


# --- Early stopping (A4.3, optional side study) ------------------------------------------------
#
# ASO needs d(k) up to k10, so greedy must run to the 10% bank before k* is known: ASO saves
# inference time, not setup time. The certified stop ends greedy as soon as the running curve
# proves that the full rule's k* is already behind it. It has no free parameter.
#
# Proof (min-max rule). k10 = int(0.1 N) is known before greedy starts, so k~(k) is known
# exactly at every step; only d10 = d(k10) is not, and it lies in [0, d(k)]. For d(j) <= d_first,
# d~(j) = (d(j) - d10) / (d_first - d10) has derivative (d(j) - d_first) / (d_first - d10)^2 <= 0
# in d10, so d~(j) <= d(j) / d_first, its value at d10 = 0. Hence
#
#     U(k) = min over j <= k of sqrt(k~(j)^2 + (d(j) / d_first)^2)
#
# bounds the true min over j <= k of R(j) from above, whatever d10 turns out to be. Every later
# j > k has R(j) >= k~(j) > k~(k). So at the first k_stop with U(k_stop) <= k~(k_stop), every
# j > k_stop has R(j) > min over j <= k_stop of R(j) (strictly), and full ASO's k* <= k_stop,
# ties included (they go to the smaller k). The selection order up to k* is then known.


class CertifiedStop:
    """The certified stop, fed one d(k) per greedy step: ``update(d_k)`` returns True at the
    first k with U(k) <= k~(k), or at k = k10 if there is none (full ASO is then the special
    case). O(1) per step. ``k_stop`` is None until then; ``u`` is U(k) so far.

    The instance is ``greedy_coreset``'s ``stop(k, d_k)`` hook: ``stop=CertifiedStop(k10)``.
    Raises ValueError for a malformed d(k) (as ``aso`` would, and also d(2) > d(1) when d(1) is
    finite, which the bound needs) and RuntimeError for an update after the stop."""

    def __init__(self, k10: int):
        if not isinstance(k10, numbers.Integral) or isinstance(k10, bool) or k10 < 1:
            raise ValueError(f"k10 must be an int >= 1, got {k10!r}")
        self.k10 = int(k10)
        self.k = 0
        self.u = math.inf
        self.k_stop: int | None = None
        self.certified = False  # True when U(k) <= k~(k) fired, False when k10 was reached
        self._first: float | None = None
        self._last = math.inf

    def update(self, d_k) -> bool:
        if self.k_stop is not None:
            raise RuntimeError(f"already stopped at k = {self.k_stop}")
        d_k = float(d_k)
        k = self.k + 1
        if k == 1:
            if math.isnan(d_k) or d_k < 0:
                raise ValueError(f"d(1) must be +inf or finite and >= 0, got {d_k}")
        elif not math.isfinite(d_k) or d_k < 0:
            raise ValueError(f"d({k}) must be finite and >= 0, got {d_k}")
        elif self._first is not None and d_k > self._last:
            raise ValueError(f"d(2..) must be non-increasing (a greedy curve); d({k}) > d({k - 1})")
        self.k, self._last = k, d_k
        if self._first is None and math.isfinite(d_k):
            if d_k == 0:
                raise ValueError(f"d_first = d({k}) is 0, so d~ is undefined")
            self._first = d_k
        if self.k10 > 1 and self._first is not None:
            k_tilde = (k - 1) / (self.k10 - 1)
            self.u = min(self.u, math.hypot(k_tilde, d_k / self._first))
            if self.u <= k_tilde:
                self.k_stop, self.certified = k, True
                return True
        if k >= self.k10:
            self.k_stop = k
            return True
        return False

    def __call__(self, k: int, d_k) -> bool:
        """``greedy_coreset``'s ``stop(k, d_k)`` hook: ``update(d_k)``, checking that k is the
        next step."""
        if k != self.k + 1:
            raise ValueError(f"stop called for k = {k} after {self.k} updates")
        return self.update(d_k)


@dataclass(frozen=True)
class EarlyStopResult:
    k: int  # k*_es, 1-based coreset size
    k_stop: int  # where greedy stopped (k10 if the certified stop never fired)
    k10: int
    d10_hat: float  # the estimate of d(k10) used as the min-max end point
    fraction: float  # k / n_total
    n_total: int
    fit_slope: float  # b in log d = a + b log k; NaN when no fit (k_stop = k10)
    fit_window: tuple[int, int] | None  # (first k, last k) of the fit; None when no fit

    def summary(self) -> dict:
        return {
            "k": self.k,
            "k_stop": self.k_stop,
            "k10": self.k10,
            "d10_hat": self.d10_hat,
            "fraction": self.fraction,
            "n_total": self.n_total,
            "fit_slope": self.fit_slope,
            "fit_window": list(self.fit_window) if self.fit_window else None,
            "k_over_k10": self.k / self.k10,
            "k_stop_over_k10": self.k_stop / self.k10,
        }


def find_stop(d, k10: int) -> CertifiedStop:
    """Run ``CertifiedStop(k10)`` over a recorded curve, stopping where greedy would."""
    stop = CertifiedStop(k10)
    for d_k in d:
        if stop.update(d_k):
            break
    return stop


def aso_early_stop(d_prefix, n_total: int, k10: int, *, fit_from: float = 0.5) -> EarlyStopResult:
    """ASO's k* from a greedy run stopped by ``CertifiedStop`` (A4.3, D1).

    ``d_prefix``: d(1..K) of the run, K >= its certified k_stop (a longer curve, up to k10, is
    cut at k_stop: what an early-stopped run sees). Then:

    1. d10_hat: least squares of log d(k) = a + b log k over k in [floor(fit_from k_stop),
       k_stop] (k >= 2), evaluated at k10 and clipped to <= d(k_stop); it must be > 0.
    2. k*_es: the min-max argmin over 1 <= k <= k_stop with d10 := d10_hat (``aso``'s formula
       with the end point replaced; ties to the smaller k, R(1) = inf when d(1) is).

    When the stop never fires before k10, k_stop = k10 and this is ``aso()`` exactly (no fit).
    Raises ValueError for a malformed curve (as ``aso``), a ``d_prefix`` that ends before the
    stop ("keep running"), a fit window of fewer than two points or with d = 0, or d10_hat <= 0.
    """
    d = np.asarray(d_prefix, dtype=np.float64)
    if d.ndim != 1 or len(d) == 0:
        raise ValueError(f"d_prefix must be a non-empty 1-D array, got shape {d.shape}")
    if not isinstance(k10, numbers.Integral) or isinstance(k10, bool) or k10 < 1:
        raise ValueError(f"k10 must be an int >= 1, got {k10!r}")
    k10 = int(k10)
    if not isinstance(n_total, numbers.Integral) or isinstance(n_total, bool) or n_total < k10:
        raise ValueError(f"n_total must be an int >= k10 = {k10}, got {n_total!r}")
    if not 0 < fit_from < 1:
        raise ValueError(f"fit_from must be in (0, 1), got {fit_from!r}")
    n_total = int(n_total)
    d = d[:k10]
    _check_curve(d, "K")
    stop = find_stop(d, k10)
    if stop.k_stop is None:
        raise ValueError(
            f"d_prefix has {len(d)} points and the certified stop has not fired: keep running "
            f"greedy (k10 = {k10})"
        )
    k_stop = stop.k_stop
    if not stop.certified:  # ran to k10: full ASO
        full = aso(d, n_total, k10=k10)
        return EarlyStopResult(full.k, k_stop, k10, full.d10, full.fraction, n_total,
                               math.nan, None)  # fmt: skip
    d = d[:k_stop]
    lo = max(2, math.floor(fit_from * k_stop))
    ks = np.arange(lo, k_stop + 1, dtype=np.float64)
    window = d[lo - 1 : k_stop]
    if len(ks) < 2 or np.any(window <= 0):
        raise ValueError(
            f"cannot fit log d over k in [{lo}, {k_stop}]: needs two or more points with d > 0"
        )
    slope, intercept = np.polyfit(np.log(ks), np.log(window), 1)
    d10_hat = min(float(np.exp(intercept + slope * math.log(k10))), float(d[-1]))
    if not d10_hat > 0:
        raise ValueError(f"d10_hat = {d10_hat} must be > 0")
    if _first_finite(d) == d10_hat:
        raise ValueError(f"minmax needs a non-flat curve; d_first = d10_hat = {d10_hat}")
    k_tilde, d_tilde = _minmax_axes(d, k10, d10_hat)
    r = np.hypot(k_tilde, d_tilde)
    r[~np.isfinite(r)] = np.inf
    best = int(np.argmin(r)) + 1  # first minimum: ties go to the smaller k
    return EarlyStopResult(best, k_stop, k10, d10_hat, best / n_total, n_total, float(slope),
                           (lo, k_stop))  # fmt: skip
