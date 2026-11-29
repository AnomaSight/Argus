"""Greedy coreset (A2.1): ASO's d(k), unique order, prefixes, methods, devices, timing."""

import time

import numpy as np
import pytest
import torch

from argus.memory import greedy_coreset as G
from argus.memory.greedy_coreset import greedy_coreset

HAS_MPS = torch.backends.mps.is_available()
ACCEL = "cuda" if torch.cuda.is_available() else "mps" if HAS_MPS else None


def _rand(n, d, seed, offset=0.0):
    return np.random.default_rng(seed).standard_normal((n, d), dtype=np.float32) + offset


def _brute(x, k, first):
    """Naive k-center in float64: order and d(k) per ASO Eq. 4 (d(1) = inf)."""
    x = x.astype(np.float64)
    order, d = [first], [np.inf]
    min_d = np.linalg.norm(x - x[first], axis=1)
    for _ in range(k - 1):
        m = min_d.copy()
        m[order] = -1
        nxt = int(np.argmax(m))
        d.append(m[nxt])
        order.append(nxt)
        min_d = np.minimum(min_d, np.linalg.norm(x - x[nxt], axis=1))
    return np.array(order), np.array(d), float(np.max(np.delete(min_d, order), initial=0))


# --- Pratyush's tests, on the new d ----------------------------------------------------------


def test_d_is_non_increasing_and_order_unique():
    x = _rand(2000, 256, 0)
    c = greedy_coreset(x, 200, seed=1, device="cpu")
    assert len(c.order) == 200 and len(set(c.order.tolist())) == 200
    assert c.d[0] == np.inf and np.all(np.diff(c.d[1:]) <= 0)  # exactly, no tolerance
    assert np.all(np.diff(c.seconds) >= 0) and c.setup_s(200) == c.seconds[-1]


def test_every_separated_cluster_is_covered():
    # Five far-apart 2-D clusters (cf. PatchCore Fig. 3): five picks land in five clusters.
    rng = np.random.default_rng(2)
    centres = np.array([[0, 0], [50, 0], [0, 50], [50, 50], [25, 100]], np.float32)
    x = np.concatenate([c + rng.normal(0, 1, (200, 2)) for c in centres]).astype(np.float32)
    c = greedy_coreset(x, 5, seed=3, device="cpu")
    assert sorted(set(c.order // 200)) == [0, 1, 2, 3, 4]


def test_same_seed_same_order_different_seed_different_start():
    x = _rand(500, 256, 4)  # D > 128: the projection depends on the seed too
    a, b, other = (greedy_coreset(x, 50, seed=s, device="cpu") for s in (7, 7, 8))
    assert np.array_equal(a.order, b.order) and np.array_equal(a.d, b.d)
    assert a.order[0] != other.order[0]
    gen_a, gen_b = (torch.Generator().manual_seed(s) for s in (7, 8))
    pa, pb = (torch.randn(256, 128, generator=g) for g in (gen_a, gen_b))
    assert not torch.equal(pa, pb)  # a different seed draws a different projection


def test_prefix_property():
    # A 1% coreset is exactly the start of the 10% run, with the same d and timings' shape.
    x = _rand(1000, 32, 5)
    small, big = (greedy_coreset(x, k, seed=9, device="cpu") for k in (10, 100))
    assert np.array_equal(small.order, big.order[:10]) and np.array_equal(small.d, big.d[:10])
    assert len(small.seconds) == 10 and np.all(np.diff(big.seconds) >= 0)


def test_rejects_bad_input():
    for x, k in [(np.zeros((3, 2), np.float32), 4), (np.zeros((3, 2), np.float32), 0)]:
        with pytest.raises(ValueError, match="k must be between"):
            greedy_coreset(x, k, seed=0, device="cpu")
    for x in (np.zeros(5, np.float32), np.zeros((0, 4), np.float32), np.zeros((3, 0))):
        with pytest.raises(ValueError, match="non-empty"):
            greedy_coreset(x, 1, seed=0, device="cpu")
    bad = _rand(50, 8, 0)
    bad[17, 3] = np.nan
    with pytest.raises(ValueError, match="NaN or inf"):
        greedy_coreset(bad, 5, seed=0, device="cpu", chunk_rows=10)
    with pytest.raises(ValueError, match="method"):
        greedy_coreset(_rand(5, 2, 0), 2, seed=0, device="cpu", method="faiss")


# --- ASO's definition --------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["matvec", "direct"])
@pytest.mark.parametrize("n, dim, k", [(300, 16, 40), (120, 128, 120)])  # k = N: every point
def test_d_matches_aso_eq4_against_float64_brute_force(method, n, dim, k):
    x = _rand(n, dim, n + dim)
    c = greedy_coreset(x, k, seed=11, device="cpu", method=method)
    assert not c.info["projected"]  # D <= 128: no projection, so the brute force applies
    order, d, final = _brute(x, k, int(c.order[0]))
    assert np.array_equal(c.order, order)
    assert c.d[0] == np.inf and np.allclose(c.d[1:], d[1:], atol=1e-5)
    for kk in (1, 2, k // 2, k):
        expect = d[kk] if kk < k else final
        assert c.radius(kk) == pytest.approx(expect, abs=1e-5)
    with pytest.raises(ValueError):
        c.radius(k + 1)


def test_matvec_matches_direct():
    x = _rand(3000, 256, 12)
    a = greedy_coreset(x, 400, seed=1, device="cpu")
    b = greedy_coreset(x, 400, seed=1, device="cpu", method="direct")
    assert np.array_equal(a.order, b.order)
    assert np.allclose(a.d[1:], b.d[1:], atol=1e-5)


def test_matvec_with_a_large_common_offset(monkeypatch):
    # Large norms make |x|^2 - 2 x.c + |c|^2 cancel badly (norms ~3,200, distances ~12-20).
    # Centring the projected features removes the offset, so matvec and direct agree fully.
    x = _rand(3000, 64, 13, offset=400.0)
    a = greedy_coreset(x, 300, seed=1, device="cpu")
    b = greedy_coreset(x, 300, seed=1, device="cpu", method="direct")
    assert np.array_equal(a.order, b.order) and np.allclose(a.d[1:], b.d[1:], atol=1e-5)
    # Without centring the formula diverges early: this is what the centring guards against.
    real = G._project

    def uncentred(features, proj, device, chunk_rows):
        out = real(features, proj, device, chunk_rows)
        return out + torch.as_tensor(features, dtype=torch.float32).mean(0)  # undo centring

    monkeypatch.setattr(G, "_project", uncentred)
    u_ = greedy_coreset(x, 300, seed=1, device="cpu")
    diff = np.nonzero(u_.order != b.order)[0]
    assert len(diff) and diff[0] < 100, "the uncentred formula now matches direct at offset 400"


def test_no_duplicates_with_heavy_duplication():
    distinct = _rand(20, 8, 14)
    x = np.repeat(distinct, 50, axis=0)  # 20 distinct rows, each 50 times
    for method in ("matvec", "direct"):
        c = greedy_coreset(x, 100, seed=2, device="cpu", method=method)
        assert len(set(c.order.tolist())) == 100
        assert {int(i) // 50 for i in c.order[:20]} == set(range(20))
        assert np.all(c.d[20:] == 0) and np.all(c.d[1:20] > 0) and c.final_radius == 0


def test_k_equal_to_n_selects_every_point_once():
    c = greedy_coreset(_rand(37, 5, 15), 37, seed=3, device="cpu")
    assert sorted(c.order.tolist()) == list(range(37)) and c.final_radius == 0.0


# --- Projection, devices, timing --------------------------------------------------------------


def test_chunked_projection_and_float16_input():
    x = _rand(1000, 256, 16)
    gen = torch.Generator().manual_seed(5)
    proj = torch.randn(256, 128, generator=gen) / 128**0.5
    whole = G._project(x, proj, torch.device("cpu"), 1000)
    for rows in (7, 333):  # BLAS kernels differ by batch size: float32 rounding (values ~6)
        assert torch.allclose(G._project(x, proj, torch.device("cpu"), rows), whole, atol=1e-5)
    ref = greedy_coreset(x, 100, seed=5, device="cpu", chunk_rows=1000)
    for rows in (7, 1000, 4096):
        c = greedy_coreset(x, 100, seed=5, device="cpu", chunk_rows=rows)
        assert np.array_equal(c.order, ref.order)
    x16 = x.astype(np.float16)
    a = greedy_coreset(x16, 100, seed=5, device="cpu")
    b = greedy_coreset(x16.astype(np.float32), 100, seed=5, device="cpu")
    assert np.array_equal(a.order, b.order) and np.array_equal(a.d, b.d)
    t = greedy_coreset(torch.from_numpy(x16), 100, seed=5, device="cpu")  # tensors work too
    assert np.array_equal(t.order, a.order)


def test_timing_includes_setup(monkeypatch):
    monkeypatch.setattr(G, "TIMING_EVERY", 16)
    c = greedy_coreset(_rand(2000, 256, 17), 100, seed=1, device="cpu")
    assert c.seconds[0] > 0 and np.all(np.diff(c.seconds) >= 0)
    assert c.setup_s(1) == c.seconds[0] and c.setup_s(100) == c.seconds[99]
    assert c.info == {
        "n": 2000,
        "dim": 256,
        "projected": True,
        "device": "cpu",
        "method": "matvec",
    }


def test_device_auto():
    c = greedy_coreset(_rand(200, 16, 18), 10, seed=1, device="auto")
    assert c.info["device"] == G.device_name(G.resolve_device("auto"))


@pytest.mark.skipif(ACCEL is None, reason="no CUDA or MPS")
def test_accelerator_matches_cpu():
    x = _rand(20_000, 256, 19)
    cpu = greedy_coreset(x, 500, seed=4, device="cpu")
    acc = greedy_coreset(x, 500, seed=4, device=ACCEL)
    assert np.array_equal(cpu.order, acc.order)
    assert np.allclose(cpu.d[1:], acc.d[1:], atol=1e-4)


def test_seconds_include_the_projection(monkeypatch):
    real = G._project

    def slow(*args):
        time.sleep(0.2)
        return real(*args)

    monkeypatch.setattr(G, "_project", slow)
    c = greedy_coreset(_rand(300, 256, 20), 5, seed=1, device="cpu")
    assert c.seconds[0] >= 0.2  # setup_s counts the projection (C2)
