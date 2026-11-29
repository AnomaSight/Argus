"""ASO automatic memory size (A2.2): Eqs. 6-8, normalisations, validation, saved curve."""

import json

import numpy as np
import pytest

from argus.memory.aso import DEFAULT, NORMALISATIONS, aso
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
