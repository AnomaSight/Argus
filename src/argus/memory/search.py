"""Exact k-nearest-neighbour search against a memory bank (task A1.5).

``knn(queries, bank, k)`` returns, for every query row, its ``k`` nearest bank rows by
Euclidean distance, nearest first, with float32 distances and int64 indices on the bank's
device. One code path runs on CUDA, MPS and CPU.

How it stays exact:

1. **Candidates.** One matrix product per (query chunk, bank chunk) ranks the bank by
   |b|^2 - 2 q.b, the arithmetic of ``torch.cdist``'s fast path (|q|^2 is the same for every
   bank row of a query, so it is left out). A running top ``k + rerank`` per query is kept
   across bank chunks. This ranking is inexact when distances are small next to the norms: in
   ``cdist`` it put the wrong patch first for 102 of 6,144 queries on real ISP-AD LSM_2
   features.
2. **Exact rerank.** The candidates' distances are recomputed directly,
   ``vector_norm(q - b)``, and the best ``k`` are chosen by (distance, bank index), so a tie
   always goes to the lower bank index.

The result is exact whenever the true k nearest rows are among the ``k + rerank`` candidates,
which held for every query measured on real MVTec AD and ISP-AD features with ``rerank = 4``
(0 top-1 mismatches against a float64 brute force; see PR #77). Two float32 limits remain: rows
whose float64 distances differ by less than float32 can resolve (about 1e-7 here) are ties, so
their order can differ from float64 and between devices. ``rerank=None`` ranks with
``cdist``'s exact mode (``compute_mode="donot_use_mm_for_euclid_dist"``) instead: no candidate
can be missed, but it is much slower; for tests and checks.

Ties: candidate selection, the merge across bank chunks and the final choice all order by
(distance, index), so equal rows resolve to the lowest bank index, and chunking does not change
the result.

Memory is bounded by a budget, not by the bank size (``chunk_sizes``): one float32 distance
block plus the rerank's gathered candidates. Pass the bank as a float32 tensor already on the
device, as the detector does: anything else is converted on every call (hazelnut's 100% bank
is 642 MB as float32), and one warning is logged per process.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import subprocess
import sys
import time

import torch

from argus.features.backbone import resolve_device
from argus.utils.memory import peak_of, sync

log = logging.getLogger(__name__)

RERANK = 4  # extra candidates re-checked exactly (k + 4 and k + 16 both gave 0 errors)
QUERY_CHUNK = 4096  # upper bound on queries per chunk
BANK_CHUNK = 65536  # upper bound on bank rows per chunk
MIN_BANK_CHUNK = 4096  # chunk_sizes halves the query chunk before going below this
MPS_GROUP = 128  # MPS top-k is slow on long rows; select per group of columns first
# Peak working memory of one (query_chunk, bank_chunk) step in units of its float32 distance
# block; the rerank gather is counted separately. Measured with `python -m argus.memory.search`
# (fresh process per size, 784 queries x 65,536-row chunks, hazelnut and ISP-AD m100 banks):
# 1.06 on a Colab T4 (torch.cuda.max_memory_allocated, exact), 1.12 on Colab's Linux CPU
# (VmHWM), 1.2-1.6 on the Mac's CPU (ru_maxrss). MPS only reports whole allocator heaps, so it
# cannot be measured there. 2.0 leaves headroom.
OVERHEAD = 2.0
CPU_BUDGET_MB = 512  # CPU and MPS (unified memory, shared with the GPU)
CUDA_BUDGET_FRACTION = 0.25  # of torch.cuda.mem_get_info()'s free memory ...
CUDA_BUDGET_CAP_MB = 2048  # ... capped here
WARN_COPY_MB = 100

_warned_copy = False


def _budget_bytes(device: torch.device, budget_mb: float | None) -> int:
    if budget_mb is None and os.environ.get("ARGUS_KNN_MEMORY_MB"):
        budget_mb = float(os.environ["ARGUS_KNN_MEMORY_MB"])
    if budget_mb is not None:
        if budget_mb <= 0:
            raise ValueError(f"the k-NN memory budget must be positive, got {budget_mb} MB")
        return int(budget_mb * 2**20)
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        return int(min(free * CUDA_BUDGET_FRACTION, CUDA_BUDGET_CAP_MB * 2**20))
    return CPU_BUDGET_MB * 2**20


def chunk_sizes(
    n_queries: int,
    n_bank: int,
    dim: int,
    device: torch.device | str = "cpu",
    budget_mb: float | None = None,
    candidates: int = 1 + RERANK,
) -> tuple[int, int]:
    """(query_chunk, bank_chunk) whose working memory fits the budget.

    Budget: ``budget_mb``, else ``$ARGUS_KNN_MEMORY_MB``, else a quarter of free CUDA memory
    capped at 2 GiB on CUDA, and 512 MiB on MPS and CPU. One step needs
    ``query_chunk * bank_chunk * 4 B * OVERHEAD`` for the distances plus
    ``query_chunk * 2 * candidates * dim * 4 B`` for the exact rerank. As many queries as
    possible go in one chunk (each query chunk passes over the whole bank once); the query
    chunk is halved only while the bank chunk would fall below MIN_BANK_CHUNK. Both results are
    at least 1 and at most ``n_queries`` / ``n_bank`` (and QUERY_CHUNK / BANK_CHUNK).
    """
    device = torch.device(device)
    budget = _budget_bytes(device, budget_mb)
    gather = 2 * candidates * dim * 4  # per query

    def bank_fit(qc: int) -> int:
        return int((budget - qc * gather) // (qc * 4 * OVERHEAD))

    qc = max(1, min(n_queries, QUERY_CHUNK))
    while qc > 1 and bank_fit(qc) < min(n_bank, MIN_BANK_CHUNK):
        qc = max(1, qc // 2)
    bc = max(1, min(n_bank, BANK_CHUNK, bank_fit(qc)))
    if device.type == "mps" and bc > MPS_GROUP and bc < n_bank:
        bc -= bc % MPS_GROUP  # whole groups, so every chunk but the last uses the fast path
    return int(qc), int(bc)


def _as_float32(x, device: torch.device | None, name: str) -> torch.Tensor:
    global _warned_copy
    t = torch.as_tensor(x)
    target = device or t.device
    if t.dtype == torch.float32 and t.device == target:
        return t
    mb = t.numel() * 4 / 2**20
    if name == "bank" and mb > WARN_COPY_MB and not _warned_copy:
        _warned_copy = True
        log.warning(
            "knn: converting a %.0f MB bank (%s on %s) to float32 on %s on every call; pass a "
            "float32 tensor already on the device instead",
            mb,
            t.dtype,
            t.device,
            target,
        )
    return t.to(device=target, dtype=torch.float32)


def _select(d: torch.Tensor, i: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``n`` smallest by (value, index): ``i`` must be ascending along dim 1 where ``d``
    ties, which a stable sort by value then preserves."""
    d, order = torch.sort(d, dim=1, stable=True)
    return d[:, :n], i.gather(1, order[:, :n])


def _smallest(d: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``n`` smallest values of each row, ascending, and their positions (any order on
    ties). On MPS, per group of MPS_GROUP columns first, then over the group winners."""
    width = d.shape[1]
    whole = width - width % MPS_GROUP
    if d.device.type != "mps" or whole < 4 * MPS_GROUP or n >= MPS_GROUP:
        return torch.topk(d, n, dim=1, largest=False, sorted=True)
    groups = d[:, :whole].reshape(len(d), -1, MPS_GROUP)  # a view: no copy
    gv, gp = torch.topk(groups, n, dim=2, largest=False, sorted=False)
    gp = gp + torch.arange(0, whole, MPS_GROUP, device=d.device)[None, :, None]
    vals, pos = gv.reshape(len(d), -1), gp.reshape(len(d), -1)
    if whole < width:
        tv, tp = torch.topk(d[:, whole:], min(n, width - whole), dim=1, largest=False)
        vals, pos = torch.cat([vals, tv], 1), torch.cat([pos, tp + whole], 1)
    vals, order = torch.topk(vals, n, dim=1, largest=False, sorted=True)
    return vals, pos.gather(1, order)


def _chunk_candidates(d: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions of the ``n`` smallest entries of each row of ``d`` by (value, position),
    in position order, and their values.

    ``topk``'s choice among values equal to the n-th is unspecified, so it takes n + 1: a row
    whose n-th and (n + 1)-th values are equal (rare: duplicated bank rows) is redone with a
    stable sort.
    """
    if n >= d.shape[1]:
        return d, torch.arange(d.shape[1], device=d.device).expand(len(d), -1)
    vals, pos = _smallest(d, n + 1)
    tied = vals[:, n - 1] == vals[:, n]
    vals, pos = vals[:, :n], pos[:, :n]
    if tied.any():
        rows = tied.nonzero()[:, 0]
        full = torch.sort(d[rows], dim=1, stable=True)
        vals[rows], pos[rows] = full.values[:, :n], full.indices[:, :n]
    pos, order = torch.sort(pos, dim=1)  # position order, so ties resolve to the lower index
    return vals.gather(1, order), pos


def _check_finite(name: str, t: torch.Tensor, sq_norms: torch.Tensor) -> None:
    # A NaN or inf anywhere in a row makes its squared norm non-finite, so this needs no extra
    # pass over the data; a full check runs only to word the error.
    if torch.isfinite(sq_norms).all():
        return
    if not torch.isfinite(t).all():
        raise ValueError(f"{name} contains NaN or inf")
    raise ValueError(f"{name} has values too large for float32 distances (squared norm > 3e38)")


@torch.inference_mode()
def knn(
    queries,
    bank,
    k: int = 1,
    query_chunk: int | None = None,
    bank_chunk: int | None = None,
    device: torch.device | str | None = None,
    *,
    rerank: int | None = RERANK,
    budget_mb: float | None = None,
    check_finite: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Euclidean distances (Q, k) float32 and bank indices (Q, k) int64, nearest first.

    queries (Q, D) and bank (N, D): numpy arrays or tensors of any float dtype, converted to
    float32. Results are on ``device``: None means the bank's device; a string, including
    "auto", goes through ``resolve_device``. ``query_chunk`` / ``bank_chunk`` default to
    ``chunk_sizes`` for the memory budget (``budget_mb`` or ``$ARGUS_KNN_MEMORY_MB``);
    chunking does not change the result. ``rerank``: see the module docstring.
    ``check_finite`` rejects NaN and inf, which would otherwise rank silently wrong; it costs
    almost nothing, so turn it off only for inputs already checked. Raises ValueError for bad
    shapes, ``k`` outside 1..N, or an empty bank. Zero queries give (0, k) results.
    """
    dev = resolve_device(device) if device is not None else None
    b = _as_float32(bank, dev, "bank")
    q = _as_float32(queries, b.device, "queries")
    if q.ndim != 2 or b.ndim != 2 or q.shape[1] != b.shape[1]:
        raise ValueError(
            f"queries {tuple(q.shape)} and bank {tuple(b.shape)} must be (Q, D), (N, D)"
        )
    if len(b) == 0:
        raise ValueError("the bank is empty")
    if not 1 <= k <= len(b):
        raise ValueError(f"k must be between 1 and the bank size {len(b)}, got {k}")
    if rerank is not None and rerank < 0:
        raise ValueError(f"rerank must be >= 0 or None, got {rerank}")
    bank_sq = torch.linalg.vector_norm(b, dim=1).square()
    if check_finite:
        _check_finite("bank", b, bank_sq)
        _check_finite("queries", q, torch.linalg.vector_norm(q, dim=1))
    n_cand = min(k + (rerank or 0), len(b))
    auto_qc, auto_bc = chunk_sizes(len(q), len(b), b.shape[1], b.device, budget_mb, n_cand)
    qcs, bcs = query_chunk or auto_qc, bank_chunk or auto_bc
    if qcs < 1 or bcs < 1:
        raise ValueError(f"chunk sizes must be >= 1, got {qcs}, {bcs}")

    out_d = torch.empty(len(q), k, device=b.device)
    out_i = torch.empty(len(q), k, dtype=torch.long, device=b.device)
    for qs in range(0, len(q), qcs):
        qc = q[qs : qs + qcs]
        best_d = torch.empty(len(qc), 0, device=b.device)
        best_i = torch.empty(len(qc), 0, dtype=torch.long, device=b.device)
        for bs in range(0, len(b), bcs):
            bk = b[bs : bs + bcs]
            if rerank is None:
                d = torch.cdist(qc, bk, compute_mode="donot_use_mm_for_euclid_dist")
            else:  # |b|^2 - 2 q.b: ranks like the squared distance, without |q|^2
                d = torch.addmm(bank_sq[bs : bs + bcs], qc, bk.T, alpha=-2)
            cd, ci = _chunk_candidates(d, n_cand)
            # Earlier chunks hold lower indices, so [best, chunk] is in index order on ties.
            best_d, best_i = _select(
                torch.cat([best_d, cd], dim=1), torch.cat([best_i, ci + bs], dim=1), n_cand
            )
            del d
        # Exact distances for the candidates, then the best k by (distance, index).
        best_i = torch.sort(best_i, dim=1).values
        exact = torch.linalg.vector_norm(qc[:, None, :] - b[best_i], dim=-1)
        dist, idx = _select(exact, best_i, k)
        out_d[qs : qs + len(qc)], out_i[qs : qs + len(qc)] = dist, idx
    return out_d, out_i


# --- Benchmark ------------------------------------------------------------------------------

BENCH_SIZES = {
    "hazelnut m100": 156_800,
    "hazelnut m10": 15_680,
    "hazelnut m1": 1_568,
    "ISP-AD m100": 307_200,
}
PATCHES = 784  # one 224 x 224 image


def benchmark(
    n_bank: int = 156_800,
    n_queries: int = PATCHES,
    dim: int = 1024,
    device: str = "auto",
    k: int = 1,
    rerank: int | None = RERANK,
    budget_mb: float | None = None,
    repeats: int = 3,
) -> dict:
    """Time ``knn`` for one image's patches against a random bank of ``n_bank`` rows.

    The first call (also the warm-up) measures the extra memory the search needs on top of the
    bank; then the median of ``repeats`` timed calls. Run each size in a fresh process for
    honest memory numbers (the CLI does).
    """
    dev = resolve_device(device)
    gen = torch.Generator().manual_seed(0)
    bank = torch.randn(n_bank, dim, generator=gen).to(dev)
    q = torch.randn(n_queries, dim, generator=gen).to(dev)
    sync(dev)
    mem = peak_of(lambda: knn(q, bank, k, rerank=rerank, budget_mb=budget_mb), dev)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        knn(q, bank, k, rerank=rerank, budget_mb=budget_mb)
        sync(dev)
        times.append(time.perf_counter() - t0)
    t = statistics.median(times)
    qc, bc = chunk_sizes(n_queries, n_bank, dim, dev, budget_mb, min(k + (rerank or 0), n_bank))
    block_mb = qc * bc * 4 / 2**20
    return {
        "device": str(dev),
        "n_bank": n_bank,
        "n_queries": n_queries,
        "k": k,
        "rerank": rerank,
        "chunks": [qc, bc],
        "queries_per_s": n_queries / t,
        "ms_per_image": t * 1000 * PATCHES / n_queries,
        "memory": mem,
        "block_mb": block_mb,
        "overhead": mem["extra_mb"] / block_mb if block_mb else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m argus.memory.search", description="Benchmark exact k-NN search (A1.5)"
    )
    ap.add_argument("--device", default="auto", help="auto, cpu, mps, cuda or cuda:N")
    ap.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=list(BENCH_SIZES.values()),
        help="bank sizes (default: hazelnut 100/10/1%% and ISP-AD 100%%)",
    )
    ap.add_argument("--queries", type=int, default=PATCHES, help="query patches per call")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--rerank", type=int, default=RERANK, help="-1 for the slow exact mode")
    ap.add_argument("--budget-mb", type=float, help="default: $ARGUS_KNN_MEMORY_MB or per device")
    ap.add_argument("--json", help="also write the results here")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    rerank = None if args.rerank < 0 else args.rerank
    if args.one:  # child process: one size, result as JSON on the last line
        r = benchmark(
            args.sizes[0], args.queries, 1024, args.device, args.k, rerank, args.budget_mb
        )
        print(json.dumps(r))
        return 0
    dev = resolve_device(args.device)
    names = {v: k for k, v in BENCH_SIZES.items()}
    print(
        f"k-NN benchmark on {dev}, {args.queries} queries x 1024 dims, k={args.k}, rerank={rerank}"
    )
    cols = ("bank", "", "queries/s", "ms/image", "chunks", "extra MB", "overhead")
    print(" ".join(f"{c:>{w}}" for c, w in zip(cols, (8, 14, 10, 9, 13, 9, 8), strict=True)))
    results = []
    for n in args.sizes:
        cmd = [sys.executable, "-m", "argus.memory.search", "--one", "--device", str(dev),
               "--sizes", str(n), "--queries", str(args.queries), "--k", str(args.k),
               "--rerank", str(args.rerank)]  # fmt: skip
        if args.budget_mb:
            cmd += ["--budget-mb", str(args.budget_mb)]
        out = subprocess.run(cmd, check=True, capture_output=True, text=True)
        r = json.loads(out.stdout.strip().splitlines()[-1])
        results.append(r)
        oh = f"{r['overhead']:.2f}" if r["overhead"] is not None else "-"
        print(
            f"{n:>8,} {names.get(n, ''):14} {r['queries_per_s']:>10,.0f} {r['ms_per_image']:>9.1f}"
            f" {str(tuple(r['chunks'])):>13} {r['memory']['extra_mb']:>9.0f} {oh:>8}"
        )
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"torch": torch.__version__, "results": results}, f, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
