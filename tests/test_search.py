"""Exact k-NN search (A1.5): brute-force agreement, near-ties, ties, chunking, devices, budget."""

import logging

import numpy as np
import pytest
import torch

from argus.memory import search
from argus.memory.search import chunk_sizes, knn

HAS_MPS = torch.backends.mps.is_available()
ACCEL = "cuda" if torch.cuda.is_available() else "mps" if HAS_MPS else None


def _brute(q, b, k):
    d = np.sqrt(((q[:, None, :].astype(np.float64) - b[None, :, :]) ** 2).sum(-1))
    idx = np.argsort(d, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(d, idx, 1), idx


# --- Pratyush's tests -----------------------------------------------------------------------


@pytest.mark.parametrize("k, qc, bc", [(1, 4096, 65536), (1, 7, 13), (3, 5, 11), (5, 64, 2)])
def test_matches_brute_force(k, qc, bc):
    rng = np.random.default_rng(k + qc)
    bank = rng.standard_normal((300, 32), dtype=np.float32)
    queries = rng.standard_normal((40, 32), dtype=np.float32)
    d, i = knn(queries, bank, k=k, query_chunk=qc, bank_chunk=bc)
    bd, bi = _brute(queries, bank, k)
    assert np.array_equal(i.numpy(), bi)
    assert np.allclose(d.numpy(), bd, atol=1e-4)


def test_query_in_bank_finds_itself_at_zero():
    bank = torch.randn(50, 8)
    d, i = knn(bank[[3, 17]], bank, bank_chunk=7)
    assert i[:, 0].tolist() == [3, 17] and torch.all(d[:, 0] < 1e-3)


def test_rejects_bad_shapes_and_k():
    with pytest.raises(ValueError):
        knn(np.zeros((2, 3)), np.zeros((4, 5)))
    with pytest.raises(ValueError):
        knn(np.zeros((2, 3)), np.zeros((4, 3)), k=5)


def test_small_distances_are_exact_despite_large_norms():
    # Large-norm vectors make cdist's matrix-multiply path inexact near zero.
    bank = torch.randn(5000, 1024) * 0.3 + 5
    d, i = knn(bank[:100], bank)
    assert torch.equal(i[:, 0], torch.arange(100)) and d.max().item() == 0.0


# --- Exact ranking ----------------------------------------------------------------------------


def _near_ties(n=200, dim=32, seed=0):
    """Per query, two bank rows at distances 0.1 and 0.10001: a gap of 2e-6 in squared
    distance, far below the matrix-multiply path's error at norms of about 57 (|q|^2 ~ 3200).
    Other queries' rows are about 8 away, well outside that error."""
    g = torch.Generator().manual_seed(seed)
    q = 10 + torch.randn(n, dim, generator=g)
    u = torch.nn.functional.normalize(torch.randn(n, dim, generator=g), dim=1)
    v = torch.nn.functional.normalize(torch.randn(n, dim, generator=g), dim=1)
    bank = torch.cat([q + 0.10001 * v, q + 0.1 * u])  # the nearest row is n + i, not i
    return q, bank, torch.arange(n) + n


def test_near_tie_that_the_matrix_multiply_path_gets_wrong():
    q, bank, nearest = _near_ties()
    old = torch.cdist(q, bank).topk(1, largest=False).indices[:, 0]  # the old ranking
    assert (old != nearest).sum() > 10, "the test data no longer fools cdist's fast path"
    d, i = knn(q, bank)
    assert torch.equal(i[:, 0], nearest)
    assert torch.allclose(d[:, 0], torch.full((len(q),), 0.1), atol=1e-5)
    # The float64 brute force agrees.
    _, bi = _brute(q.numpy(), bank.numpy(), 1)
    assert np.array_equal(i.numpy(), bi)


def test_exact_mode_without_rerank():
    q, bank, nearest = _near_ties(n=50, seed=1)
    _, i = knn(q, bank, rerank=None)
    assert torch.equal(i[:, 0], nearest)


@pytest.mark.parametrize("qc, bc", [(None, None), (1, 1), (3, 5), (7, 64), (1000, 2)])
def test_ties_go_to_the_lowest_index(qc, bc):
    g = torch.Generator().manual_seed(2)
    bank = torch.randn(60, 8, generator=g)
    bank[[30, 45]] = bank[7].clone()  # three copies of row 7
    bank[[50, 59]] = bank[12].clone()  # three copies of row 12
    queries = torch.stack([bank[7], bank[12], bank[7] + 1e-3, bank[45], bank[59]])
    d, i = knn(queries, bank, k=1, query_chunk=qc, bank_chunk=bc)
    assert i[:, 0].tolist() == [7, 12, 7, 7, 12]
    d3, i3 = knn(bank[[7]], bank, k=3, query_chunk=qc, bank_chunk=bc)
    assert i3[0].tolist() == [7, 30, 45] and d3[0].tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if HAS_MPS else []))
@pytest.mark.parametrize("width", [7, 1030])  # 1030: MPS's grouped top-k plus a tail
def test_candidate_selection_orders_ties_by_index(device, width):
    d = torch.full((2, width), 5.0)
    d[0, [6, 1, 3, 4]] = 0.0  # four tied minima
    d[0, 2] = 1.0
    d[1, [width - 1, width - 2]] = -1.0  # ties at the very end (MPS: in the tail)
    d = d.to(device)
    vals, pos = search._chunk_candidates(d, 2)  # boundary inside the tie: stable fallback
    assert pos.tolist() == [[1, 3], [width - 2, width - 1]]
    vals, pos = search._chunk_candidates(d, 5)
    assert pos[0].tolist() == [1, 2, 3, 4, 6] and vals[0].tolist() == [0, 1, 0, 0, 0]
    sd, si = search._select(torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[2, 5, 9]]), 2)
    assert si.tolist() == [[5, 9]] and sd.tolist() == [[0.0, 0.0]]


def test_many_copies_still_give_an_exact_distance():
    # More copies than k + rerank: the distance is exact; the copy is documented as any one.
    bank = torch.randn(300, 16, generator=torch.Generator().manual_seed(3))
    copies = [5, 40, 77, 120, 151, 199, 230, 260, 299]
    bank[copies] = bank[5].clone()
    d, i = knn(bank[[5]], bank)
    assert d[0, 0].item() == 0.0 and i[0, 0].item() in copies


@pytest.mark.parametrize("k", [1, 3])
def test_chunking_does_not_change_results(k):
    g = torch.Generator().manual_seed(4)
    bank, queries = torch.randn(1000, 48, generator=g), torch.randn(130, 48, generator=g)
    ref = knn(queries, bank, k=k)
    for qc, bc in [(1, 1000), (7, 13), (130, 3), (64, 999), (17, 257), (500, 5000)]:
        out = knn(queries, bank, k=k, query_chunk=qc, bank_chunk=bc)
        assert torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1]), (qc, bc)
    tiny = knn(queries, bank, k=k, budget_mb=0.05)  # the budget forces small chunks
    assert torch.equal(tiny[0], ref[0]) and torch.equal(tiny[1], ref[1])


def test_same_call_twice_is_identical():
    g = torch.Generator().manual_seed(5)
    bank, queries = torch.randn(2000, 64, generator=g), torch.randn(300, 64, generator=g)
    a, b = knn(queries, bank, k=2), knn(queries, bank, k=2)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_float16_and_numpy_inputs():
    rng = np.random.default_rng(6)
    bank = rng.standard_normal((400, 32)).astype(np.float16)
    queries = rng.standard_normal((50, 32)).astype(np.float16)
    bd, bi = _brute(queries.astype(np.float64), bank.astype(np.float64), 3)
    for qq, bb in [(queries, bank), (torch.from_numpy(queries), torch.from_numpy(bank))]:
        d, i = knn(qq, bb, k=3)
        assert d.dtype == torch.float32 and i.dtype == torch.int64
        assert np.array_equal(i.numpy(), bi) and np.allclose(d.numpy(), bd, atol=1e-4)


def test_large_bank_conversion_warns_once(monkeypatch, caplog):
    monkeypatch.setattr(search, "WARN_COPY_MB", 0)
    monkeypatch.setattr(search, "_warned_copy", False)
    bank = np.random.default_rng(7).standard_normal((100, 8)).astype(np.float16)
    with caplog.at_level(logging.WARNING, logger="argus.memory.search"):
        knn(bank[:3], bank)
        knn(bank[:3], bank)
    assert sum("converting" in r.message for r in caplog.records) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="argus.memory.search"):
        knn(torch.randn(3, 8), torch.randn(100, 8))  # float32 tensors: no conversion, no warning
    assert not caplog.records


# --- Edge cases -------------------------------------------------------------------------------


def test_zero_queries():
    d, i = knn(torch.zeros(0, 8), torch.randn(10, 8), k=3)
    assert d.shape == (0, 3) and i.shape == (0, 3) and i.dtype == torch.int64


def test_k_equal_to_bank_size_and_rerank_capped():
    g = torch.Generator().manual_seed(8)
    bank, queries = torch.randn(10, 4, generator=g), torch.randn(6, 4, generator=g)
    _, bi = _brute(queries.numpy(), bank.numpy(), 10)
    for rerank in (0, 4, 100, None):
        d, i = knn(queries, bank, k=10, rerank=rerank)
        assert np.array_equal(i.numpy(), bi) and torch.all(d[:, 1:] >= d[:, :-1])


def test_empty_bank_and_bad_arguments():
    with pytest.raises(ValueError, match="empty"):
        knn(torch.zeros(2, 4), torch.zeros(0, 4))
    with pytest.raises(ValueError, match="rerank"):
        knn(torch.zeros(2, 4), torch.zeros(5, 4), rerank=-1)
    with pytest.raises(ValueError, match="chunk sizes"):
        knn(torch.zeros(2, 4), torch.zeros(5, 4), query_chunk=-1)


def test_device_auto():
    d, i = knn(torch.randn(5, 8), torch.randn(20, 8), device="auto")
    expected = search.resolve_device("auto")
    assert d.device.type == expected.type and i.device.type == expected.type


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("where", ["queries", "bank"])
def test_non_finite_input_is_rejected(bad, where):
    q, b = torch.randn(4, 8), torch.randn(20, 8)
    (q if where == "queries" else b)[1, 3] = bad
    with pytest.raises(ValueError, match=f"{where} contains NaN or inf"):
        knn(q, b)
    knn(q, b, check_finite=False)  # skipped: no error (results are then meaningless)


def test_overflowing_values_get_their_own_message():
    b = torch.randn(20, 8)
    b[0] = 1e20  # finite, but the squared norm overflows float32
    with pytest.raises(ValueError, match="too large"):
        knn(torch.randn(2, 8), b)


# --- Chunk sizes ------------------------------------------------------------------------------


def _step_bytes(qc, bc, dim, candidates):
    return qc * bc * 4 * search.OVERHEAD + qc * 2 * candidates * dim * 4


@pytest.mark.parametrize("budget", [1, 16, 512, 2048])
@pytest.mark.parametrize("n_q, n_b", [(784, 156_800), (12_544, 307_200), (784, 1_568), (5, 3)])
def test_chunk_sizes_respect_the_budget(budget, n_q, n_b):
    qc, bc = chunk_sizes(n_q, n_b, 1024, "cpu", budget_mb=budget)
    assert 1 <= qc <= min(n_q, search.QUERY_CHUNK) and 1 <= bc <= min(n_b, search.BANK_CHUNK)
    if qc > 1:  # a single query may exceed a budget far below one gather row
        assert _step_bytes(qc, bc, 1024, 1 + search.RERANK) <= budget * 2**20


def test_chunk_sizes_honour_the_environment(monkeypatch):
    monkeypatch.setenv("ARGUS_KNN_MEMORY_MB", "8")
    small = chunk_sizes(784, 156_800, 1024, "cpu")
    assert small == chunk_sizes(784, 156_800, 1024, "cpu", budget_mb=8)
    assert chunk_sizes(784, 156_800, 1024, "cpu", budget_mb=512) != small  # argument wins
    monkeypatch.delenv("ARGUS_KNN_MEMORY_MB")
    assert chunk_sizes(784, 156_800, 1024, "cpu") == chunk_sizes(
        784, 156_800, 1024, "cpu", budget_mb=search.CPU_BUDGET_MB
    )


def test_chunk_sizes_minimums_and_mps_groups():
    assert chunk_sizes(10, 10, 1024, "cpu", budget_mb=1e-6) == (1, 1)
    assert chunk_sizes(0, 5, 8, "cpu") == (1, 5)
    _, bc = chunk_sizes(784, 156_800, 1024, "mps", budget_mb=100)
    assert bc % search.MPS_GROUP == 0
    with pytest.raises(ValueError, match="positive"):
        chunk_sizes(10, 10, 8, "cpu", budget_mb=0)


# --- Devices and downstream ------------------------------------------------------------------


@pytest.mark.skipif(ACCEL is None, reason="no CUDA or MPS")
@pytest.mark.parametrize("k", [1, 4])
def test_accelerator_matches_cpu(k):
    g = torch.Generator().manual_seed(9)
    bank, queries = torch.randn(20_000, 64, generator=g), torch.randn(500, 64, generator=g)
    dc, ic = knn(queries, bank, k=k)
    da, ia = knn(queries.to(ACCEL), bank.to(ACCEL), k=k)
    assert da.device.type == ACCEL
    assert torch.equal(ia.cpu(), ic) and torch.allclose(da.cpu(), dc, atol=1e-5)
    q, b, nearest = _near_ties()
    assert torch.equal(knn(q.to(ACCEL), b.to(ACCEL))[1][:, 0].cpu(), nearest)


def test_every_bank_row_finds_itself_at_exactly_zero():
    # scoring/patchcore.py's Eq. 7 queries bank rows (m*) and expects m* back first.
    bank = torch.randn(3000, 128, generator=torch.Generator().manual_seed(10)) * 0.5 + 3
    for k in (1, 9):
        d, i = knn(bank, bank, k=k)
        assert torch.equal(i[:, 0], torch.arange(len(bank))) and d[:, 0].max().item() == 0.0
