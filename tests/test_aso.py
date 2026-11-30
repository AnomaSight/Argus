"""ASO automatic memory size (A2.2): Eqs. 6-8, normalisations, validation, saved curve; and
A4.3's certified early stop (CertifiedStop, aso_early_stop, greedy_coreset(stop=...))."""

import hashlib
import json
import math
import platform

import numpy as np
import pytest

from argus.memory import aso as A
from argus.memory.aso import (
    DEFAULT,
    NORMALISATIONS,
    CertifiedStop,
    EarlyStopResult,
    aso,
    aso_early_stop,
    find_stop,
)
from argus.memory.greedy_coreset import greedy_coreset


def _power_curve(k10, p, first_inf):
    k = np.arange(1, k10 + 1)
    d = (k10 / k) ** p
    if first_inf:
        d[0] = np.inf
    return d


# --- Pratyush's tests, on the new API ----------------------------------------------------------


@pytest.mark.parametrize("first_inf", [False, True])
@pytest.mark.parametrize("p", [0.1, 0.25, 0.5])  # all interior optima
def test_synthetic_curve_gives_known_optimum(p, first_inf):
    # Eq. 6 ("d10"): d(k) = (k10 / k)^p, so d~ = x^-p with x = k / k10. Minimising
    # x^2 + x^(-2p) gives x* = p^(1 / (2p + 2)).
    k10 = 1000
    r = aso(_power_curve(k10, p, first_inf), n_total=10 * k10, normalisation="d10")
    expected = p ** (1 / (2 * p + 2)) * k10
    assert expected < k10 - 50
    assert abs(r.k - expected) <= 1
    assert r.fraction == pytest.approx(r.k / (10 * k10)) and r.k10 == k10 and r.d10 == 1.0


def test_without_normalisation_it_collapses_towards_zero():
    # Real-sized d (about 1 to 4) against k up to 1,000: raw k dominates (the paper's point).
    k10 = 1000
    d = _power_curve(k10, 0.2, first_inf=True)  # d(2) = 3.47 ... d(k10) = 1
    raw, eq6 = aso(d, 10 * k10, normalisation="none"), aso(d, 10 * k10, normalisation="d10")
    assert raw.k <= 2
    assert eq6.k / k10 > 0.3
    assert 0.05 < aso(d, 10 * k10).k / k10 < eq6.k / k10  # minmax: interior, below Eq. 6


def test_on_a_real_greedy_curve_picks_inside_the_range():
    x = np.random.default_rng(0).standard_normal((3000, 64), dtype=np.float32)
    c = greedy_coreset(x, 300, seed=1, device="cpu")
    assert c.d[0] == np.inf  # main's Coreset.d (ASO Eq. 4)
    r = aso(c.d, n_total=3000)
    assert 1 < r.k < 300
    assert r.r[r.k - 1] == np.nanmin(r.r[np.isfinite(r.r)])
    assert r.d10 == c.d[-1] and r.r[0] == np.inf


def test_save_curve(tmp_path):
    d = np.r_[np.inf, np.linspace(2, 1, 9)]
    r = aso(d, n_total=100)
    path = r.save_curve(tmp_path / "curve.csv")
    lines = path.read_text().splitlines()
    assert lines[0] == "k,d,k_tilde,d_tilde,r,chosen" and len(lines) == 11
    assert r.normalisation == "minmax"
    assert lines[1] == "1,inf,0,inf,inf,0"
    assert lines[2] == "2,2,0.111111111,1,1.0061539,0"  # .9g
    assert sum(line.endswith(",1") for line in lines[1:]) == 1
    assert lines[r.k].startswith(f"{r.k},") and lines[r.k].endswith(",1")
    summary = json.loads((tmp_path / "curve.json").read_text())
    assert summary == r.summary()
    assert set(summary) == {
        "k",
        "fraction",
        "k10",
        "d10",
        "n_total",
        "normalisation",
        "k_over_k10",
        "r_min",
        "d_tilde_at_k",
    }
    first = (path.read_bytes(), (tmp_path / "curve.json").read_bytes())
    r.save_curve(path)
    assert (path.read_bytes(), (tmp_path / "curve.json").read_bytes()) == first
    assert first[1].endswith(b"}\n")


# --- Hand-computed and edge cases --------------------------------------------------------------


def test_hand_computed_example():
    d = [np.inf, 4, 2, 1.5, 1]  # k10 = 4: d_10% = 1.5, the last value is ignored
    r = aso(d, n_total=40, k10=4, normalisation="d10")
    assert r.d10 == 1.5 and r.k10 == 4 and len(r.r) == 4
    expect = [np.inf, np.sqrt(0.25 + (8 / 3) ** 2), np.sqrt(0.5625 + (4 / 3) ** 2), np.sqrt(2)]
    np.testing.assert_allclose(r.r, expect, rtol=1e-15)
    assert r.k == 4 and r.fraction == 0.1  # R = inf, 2.713, 1.530, 1.414
    first = aso(d, n_total=40, k10=4, normalisation="first")  # d~ = d / 4
    expect = [np.inf, np.sqrt(0.25 + 1), np.sqrt(0.5625 + 0.25), np.sqrt(1 + 0.375**2)]
    np.testing.assert_allclose(first.r, expect, rtol=1e-15)
    assert first.k == 3  # R = inf, 1.118, 0.901, 1.068
    mm = aso(d, n_total=40, k10=4)  # default minmax: k~ = (k-1)/3, d~ = (d-1.5)/2.5
    expect = [np.inf, np.sqrt(1 / 9 + 1), np.sqrt(4 / 9 + 0.04), 1.0]
    np.testing.assert_allclose(mm.r, expect, rtol=1e-15)
    assert mm.k == 3


def test_first_and_minmax_use_d1_when_finite():
    d = [5.0, 4, 2, 1.5]
    first = aso(d, n_total=4, normalisation="first")
    np.testing.assert_allclose(first.d_tilde, np.array(d) / 5)
    mm = aso(d, n_total=4, normalisation="minmax")
    assert mm.k_tilde[0] == 0 and mm.d_tilde[0] == 1 and mm.r[0] == 1.0


def test_k10_argument():
    d = _power_curve(500, 0.3, first_inf=True)
    for m in (2, 137, 500):
        a, b = aso(d, 1000, k10=m), aso(d[:m], 1000)
        assert a.k == b.k and a.k10 == m and np.array_equal(a.r, b.r) and a.d10 == d[m - 1]
    for bad in (0, 501, 2.0, True):
        with pytest.raises(ValueError, match="k10"):
            aso(d, 1000, k10=bad)


def test_k10_of_one():
    for norm in NORMALISATIONS:
        assert aso([np.inf], 10, normalisation=norm).k == 1
        assert aso([2.0, 1.0], 10, k10=1, normalisation=norm).k == 1


def test_default_is_minmax_the_protocol_rule():
    assert DEFAULT == "minmax"
    d = _power_curve(1000, 0.3, first_inf=True)
    a, b = aso(d, 10_000), aso(d, 10_000, normalisation="minmax")
    assert a.k == b.k and np.array_equal(a.r, b.r) and a.summary()["normalisation"] == "minmax"


def test_minmax_with_one_finite_point():
    # k10 == 2 and d(1) = inf (a tiny bank): d(2) is the only point, so k* = 2, no error.
    r = aso([np.inf, 3.0], n_total=20)
    assert r.k == 2 and r.d_tilde[1] == 0 and r.r[1] == 1.0
    with pytest.raises(ValueError, match="flat"):
        aso([np.inf, 3.0, 3.0], n_total=20)


def test_ties_go_to_the_smallest_k():
    r = aso([np.inf, 10, 4, 3], n_total=10, normalisation="none")  # R = inf, 10.2, 5, 5
    assert r.r[2] == r.r[3] == 5.0 and r.k == 3


@pytest.mark.parametrize(
    "d, n_total, kwargs, match",
    [
        ([], 10, {}, "non-empty"),
        ([[np.inf, 1.0]], 10, {}, "1-D"),
        ([np.inf, 2.0, np.nan, 1.0], 10, {}, "finite"),
        ([np.inf, 2.0, np.inf, 1.0], 10, {}, r"finite; d\(3\)"),
        ([np.nan, 2.0, 1.0], 10, {}, r"d\(1\)"),
        ([-1.0, 2.0, 1.0], 10, {}, r"d\(1\)"),
        ([np.inf, 2.0, -1.0], 10, {}, ">= 0"),
        ([np.inf, 1.0, 2.0, 0.5], 10, {}, "non-increasing"),
        ([np.inf, 1.0, 0.0], 10, {}, "is 0"),
        ([np.inf, 2.0, 1.0], 2, {}, "n_total"),
        ([np.inf, 2.0, 1.0], 10.0, {}, "n_total"),
        ([np.inf, 2.0, 1.0], 10, {"normalisation": "max"}, "normalisation"),
        ([np.inf, 1.0, 1.0], 10, {"normalisation": "minmax"}, "flat"),
    ],
)
def test_rejects_bad_curve(d, n_total, kwargs, match):
    with pytest.raises(ValueError, match=match):
        aso(d, n_total, **kwargs)


def test_bank_py_call_is_unchanged():
    # memory/bank.py (#81): k_aso = aso(coreset.d, n_total=n).k
    x = np.random.default_rng(3).standard_normal((2000, 32), dtype=np.float32)
    k10 = int(0.1 * len(x))
    c = greedy_coreset(x, k10, seed=2, device="cpu")
    k = aso(c.d, n_total=len(x)).k
    assert isinstance(k, int) and 2 <= k <= k10


# --- A4.3: certified early stop ----------------------------------------------------------------


def _power(k10, p):
    d = np.arange(1, k10 + 1, dtype=np.float64) ** -p
    d[0] = np.inf
    return d


@pytest.mark.parametrize("p", [0.2, 0.5, 1.0, 2.0])
def test_power_law_stops_early_and_finds_full_k(p):
    # An exact power law: the log-log fit is exact, so d10_hat = d10 and k*_es = full k*.
    k10 = 2000
    d = _power(k10, p)
    full, es = aso(d, 10 * k10), aso_early_stop(d, 10 * k10, k10)
    assert es.k == full.k and full.k <= es.k_stop < k10
    assert es.d10_hat == pytest.approx(full.d10, rel=1e-12)
    assert es.fit_slope == pytest.approx(-p, rel=1e-12)
    assert es.fit_window == (es.k_stop // 2, es.k_stop)
    assert es.fraction == es.k / (10 * k10) and es.n_total == 10 * k10 and es.k10 == k10
    # The stop itself, step by step: U(k) <= k~(k) first holds at k_stop.
    k = np.arange(1, k10 + 1)
    k_tilde = (k - 1) / (k10 - 1)
    u = np.minimum.accumulate(np.hypot(k_tilde, d / d[1]))
    assert np.nonzero(u <= k_tilde)[0][0] + 1 == es.k_stop
    expected = {"k", "k_stop", "k10", "d10_hat", "fraction", "n_total", "fit_slope",
                "fit_window", "k_over_k10", "k_stop_over_k10"}  # fmt: skip
    assert set(es.summary()) == expected and es.summary()["fit_window"] == list(es.fit_window)
    json.dumps(es.summary())


def _random_curve(rng):
    k10 = int(rng.integers(2, 1500))
    kind = rng.integers(4)
    if kind == 0:  # random positive steps
        d = np.cumsum(rng.exponential(1.0, k10)[::-1])[::-1]
    elif kind == 1:  # sorted noise, with plateaus
        d = np.sort(np.round(rng.uniform(0, 10, k10), int(rng.integers(0, 3))))[::-1]
    elif kind == 2:  # a power law with noise in the exponent
        d = np.arange(1, k10 + 1) ** -rng.uniform(0.05, 3)
        d = np.minimum.accumulate(d * rng.uniform(0.9, 1.0, k10))
    else:  # a cliff somewhere
        d = np.where(np.arange(k10) < rng.integers(1, k10 + 1), 1.0, rng.uniform(0, 1))
    d = d.astype(np.float64) + rng.uniform(0, 1e-3)  # d10 > 0
    if rng.random() < 0.8:
        d[0] = np.inf
    return d, k10


def test_guarantee_full_k_never_beyond_the_stop():
    rng = np.random.default_rng(45)
    checked = certified = 0
    for _ in range(200):
        d, k10 = _random_curve(rng)
        try:
            full = aso(d, 10 * k10)
        except ValueError:  # a flat curve: minmax is undefined, nothing to certify
            continue
        stop = find_stop(d, k10)
        assert full.k <= stop.k_stop
        if stop.certified:  # every later R is strictly above the best R up to the stop
            assert np.all(full.r[stop.k_stop :] > full.r[: stop.k_stop].min())
            certified += 1
        checked += 1
    assert checked >= 150 and certified >= 50


def test_no_stop_runs_to_k10_and_equals_aso():
    d = np.r_[np.inf, np.ones(98), 0.5]  # d~ stays at 1 until k10: U(k) > k~(k) throughout
    stop = find_stop(d, 100)
    assert stop.k_stop == 100 and not stop.certified
    es, full = aso_early_stop(d, 1000, 100), aso(d, 1000)
    assert (es.k, es.k_stop, es.d10_hat, es.fraction) == (full.k, 100, full.d10, full.fraction)
    assert math.isnan(es.fit_slope) and es.fit_window is None
    for k10 in (1, 2):  # tiny banks: the special cases of aso()
        d = np.r_[np.inf, 3.0][:k10] if k10 == 2 else np.array([np.inf])
        assert aso_early_stop(d, 20, k10).k == aso(d, 20).k


def test_too_short_prefix_says_keep_running():
    d = _power(2000, 0.5)
    k_stop = find_stop(d, 2000).k_stop
    with pytest.raises(ValueError, match="keep running"):
        aso_early_stop(d[: k_stop - 1], 20_000, 2000)
    full = aso_early_stop(d, 20_000, 2000)
    assert aso_early_stop(d[:k_stop], 20_000, 2000) == full  # what a stopped run sees


def test_d10_hat_is_clipped_and_must_be_positive():
    # A plateau, then a cliff to 1e-12: the stop fires on the cliff, and the fitted line at
    # k10 lies above d(k_stop), so d10_hat = d(k_stop).
    d = np.r_[np.inf, np.ones(58), 1e-12, np.full(40, 1e-12)]
    es = aso_early_stop(d, 1000, 100)
    assert es.k_stop == 60 and es.fit_window == (30, 60) and es.d10_hat == 1e-12
    # The same cliff to 1e-300 with k10 = 10^6: the fit underflows to 0 at k10.
    d = np.r_[np.inf, np.ones(58), 1e-300]
    with pytest.raises(ValueError, match="must be > 0"):
        aso_early_stop(d, 10**7, 10**6)
    d = np.r_[np.inf, np.ones(58), 0.0]  # d = 0 in the window: no log
    with pytest.raises(ValueError, match="cannot fit"):
        aso_early_stop(d, 10**7, 10**6)


def test_ties_go_to_the_smaller_k(monkeypatch):
    # The stop fires on U(k) == k~(k) (<=, not <): d(3) = 0 gives hypot(k~, 0) = k~ exactly.
    stop = CertifiedStop(5)
    assert [stop.update(x) for x in (np.inf, 1.0, 0.0)] == [False, False, True]
    assert stop.k_stop == 3 and stop.certified and stop.u == 0.5
    with pytest.raises(RuntimeError, match="already stopped"):
        stop.update(0.0)
    # k*_es: equal R at two k picks the first (axes patched to force an exact tie).
    d = _power(2000, 0.5)
    k_stop = find_stop(d, 2000).k_stop

    def tied(d, k10, d_end):
        k_tilde = np.full(len(d), 0.5)
        d_tilde = np.full(len(d), 0.5)
        k_tilde[0] = np.inf
        return k_tilde, d_tilde

    monkeypatch.setattr(A, "_minmax_axes", tied)
    assert aso_early_stop(d[:k_stop], 20_000, 2000).k == 2


def test_certified_stop_validates_like_aso():
    for bad, match in [([np.nan], r"d\(1\)"), ([-1.0], r"d\(1\)"), ([np.inf, np.inf], "finite"),
                       ([np.inf, -1.0], "finite and >= 0"), ([np.inf, 1.0, 2.0], "non-increasing"),
                       ([1.0, 2.0], "non-increasing"), ([np.inf, 0.0], "is 0")]:  # fmt: skip
        stop = CertifiedStop(100)
        with pytest.raises(ValueError, match=match):
            for x in bad:
                stop.update(x)
    for bad in (0, 2.0, True):
        with pytest.raises(ValueError, match="k10"):
            CertifiedStop(bad)
    with pytest.raises(ValueError, match="k = 3 after 0"):
        CertifiedStop(10)(3, 1.0)
    assert CertifiedStop(1).update(np.inf)  # k10 = 1: stop at once, as aso() picks k* = 1
    d = _power(100, 0.5)
    for args, match in [((d, 1000, 0), "k10"), ((d, 50, 100), "n_total"),
                        (([], 10, 5), "non-empty"),
                        ((np.r_[np.inf, 1.0, 2.0], 100, 10), "non-increasing")]:  # fmt: skip
        with pytest.raises(ValueError, match=match):
            aso_early_stop(*args)
    for f in (0, 1, -0.5):
        with pytest.raises(ValueError, match="fit_from"):
            aso_early_stop(d, 1000, 100, fit_from=f)


def _digest(c):
    h = hashlib.sha256()
    for a in (c.order, c.d):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(np.float64(c.final_radius).tobytes())
    h.update(json.dumps(c.info, sort_keys=True).encode())
    return h.hexdigest()


# Recorded from main's greedy_coreset (1a7d3eb, before the stop argument) on macOS arm64.
GOLDEN = {
    "matvec": "5e88669074a4fed4bd296979a463ef0a441c69dfe14c634a732692d7fede0426",
    "direct": "fa43d3d0a191d83c2366d893089dfc20ffde6c03d74e805474a2e78bbbd508df",
}


@pytest.mark.parametrize("method", ["matvec", "direct"])
def test_greedy_without_stop_is_unchanged(method):
    x = np.random.default_rng(11).standard_normal((1500, 200), dtype=np.float32)
    a = greedy_coreset(x, 150, seed=5, device="cpu", method=method)
    never = greedy_coreset(x, 150, seed=5, device="cpu", method=method, stop=lambda k, d: False)
    assert _digest(a) == _digest(never) and "stopped_at" not in a.info
    assert len(a.seconds) == 150
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        pytest.skip("golden digest recorded on macOS arm64; CPU arithmetic differs elsewhere")
    assert _digest(a) == GOLDEN[method]


def test_greedy_with_certified_stop_is_a_prefix_of_the_full_run():
    x = np.random.default_rng(0).standard_normal((3000, 8), dtype=np.float32)
    k10 = 300
    full = greedy_coreset(x, k10, seed=1, device="cpu")
    stop = CertifiedStop(k10)
    c = greedy_coreset(x, k10, seed=1, device="cpu", stop=stop)
    k = stop.k_stop
    assert stop.certified and k < k10 and c.info["stopped_at"] == k == len(c.order)
    assert np.array_equal(c.order, full.order[:k]) and np.array_equal(c.d, full.d[:k])
    assert len(c.seconds) == k and np.all(np.diff(c.seconds) >= 0)
    assert c.final_radius == float(full.d[k])  # covering radius of the prefix = d(k + 1)
    assert find_stop(full.d, k10).k_stop == k and aso(full.d, len(x)).k <= k
    es = aso_early_stop(c.d, len(x), k10)
    assert isinstance(es, EarlyStopResult) and es.k_stop == k
