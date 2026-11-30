"""ASO early stopping against full ASO (A4.3, optional side study; protocol "ASO early stopping").

    python scripts/aso_early_stop.py --dataset mvtec_ad [--artifacts A] [--data-dir D]

For every (category, seed) of the dataset:

1. **Curves**, from the recorded ``m10/greedy.npz`` (an early-stopped run is a prefix of it):
   k*, the certified k_stop, k*_es and d10_hat (``aso_early_stop``), and setup time s(k*),
   s(k_stop) and s(k10) = ``aso_search_s`` from the recorded CPU seconds. Full k* must equal the
   ``aso`` bank's size and s(k*), s(k10) its ``setup_s`` and ``aso_search_s``.
2. **Live check** on one run (hazelnut / LSM_1, seed 01): greedy on the CPU, as every bank was
   built, with ``stop=CertifiedStop(k10)``; its order and d must equal the recorded prefix.
3. **Scores:** where k*_es != k*, the run's non-support rows (C2 order, as in
   ``scores.parquet``) against ``m10/features.npy[:k*_es]`` with ``score_patches``, from the
   feature cache; where k*_es == k*, the ``aso`` run's ``scores.parquet``. One k*_es == k* run
   per dataset is re-scored too and must be bit-identical to its file.
4. **Metrics,** image level only (no heatmaps are written, so no pixel metrics): per target of
   ``fpr_targets.yaml`` that m supports, tau from ``calib`` scores only (``fit_threshold``), then
   FPR on label 0 of ``eval_normal`` + ``test``, recall on label 1 of ``test``, point recall
   (ISP-AD) and image AUROC on the same rows. Full ASO goes through the same code and must equal
   ``argus report``'s ``aso`` rows (``memory_sweep_alpha{a}_seeds.csv``) to 1e-12.
5. **Comparison** per category: paired per-seed delta (early stop - full ASO) as mean (min-max);
   a metric moves when the per-seed ranges do not overlap (``sweep._moves``, the A3.4 rule);
   AUROC is flat at |mean delta| <= 0.01.

Writes artifacts/results/aso_early_stop/{dataset}_curves{.csv,.md},
{dataset}_alpha{a:g}_seeds.csv and {dataset}_alpha{a:g}.md. Nothing in the study changes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from argus.calibration.tolerance import CalibrationSizeError, fit_threshold
from argus.data import splits
from argus.evaluation.image_metrics import image_auroc
from argus.evaluation.operating_point import operating_point
from argus.evaluation.report import POINT, load_targets
from argus.evaluation.sweep import EPS, FLAT, _moves
from argus.features.backbone import device_name, resolve_device
from argus.memory import bank as B
from argus.memory.aso import CertifiedStop, aso, aso_early_stop
from argus.memory.greedy_coreset import greedy_coreset
from argus.pipeline.c2 import c2_order
from argus.pipeline.runner import make_cache
from argus.scoring.patchcore import score_patches
from argus.utils import config as paths
from argus.utils.config import REPO_ROOT

EXPERIMENT = REPO_ROOT / "configs" / "experiments" / "memory_sweep.yaml"
LIVE = {"mvtec_ad": ("hazelnut", 0), "isp_ad": ("LSM_1", 0)}  # (category, seed index)
SETTINGS = ("aso", "aso_es")  # full ASO, early-stopped ASO
METRICS = ("fpr", "recall", POINT, "image_auroc")
MOVES = ("fpr", "recall", POINT)  # AUROC is read as flat or not (A3.4)
MATCH = ("tau", "fpr", "fpr_ci_low", "fpr_ci_high", "recall", "recall_ci_low",
         "recall_ci_high", POINT, "n_normal", "n_defect", "image_auroc")  # fmt: skip
TOL = 1e-12


def _seed_label(seed: int, seeds: list[int]) -> str:
    return f"{seeds.index(seed) + 1:02d}"


# --- 1. Curves and costs -----------------------------------------------------------------------


def curve_row(artifacts: Path, dataset: str, category: str, seed: int) -> dict:
    info = {"dataset": dataset, "category": category, "seed": seed}
    m10 = B.bank_dir(artifacts, info | {"setting": "m10"})
    aso_dir = B.bank_dir(artifacts, info | {"setting": "aso"})
    meta = json.loads((aso_dir / "meta.json").read_text())
    g = B.load_greedy(m10)
    n, k10 = meta["n_support_patches"], meta["greedy"]["k10"]
    if k10 != B.setting_sizes(n)["m10"] or len(g["d"]) != k10:
        raise RuntimeError(f"{aso_dir}: k10 {k10} disagrees with n = {n} or greedy.npz")
    full = aso(g["d"], n_total=n, k10=k10)
    es = aso_early_stop(g["d"], n, k10)
    s = g["seconds"]
    if full.k != meta["k"]["aso"]:
        raise RuntimeError(f"{aso_dir}: aso() gives k* = {full.k}, the bank has {meta['k']}")
    if s[full.k - 1] != meta["setup_s"] or s[k10 - 1] != meta["aso_search_s"]:
        raise RuntimeError(f"{aso_dir}: setup_s / aso_search_s disagree with greedy.npz")
    return {
        "dataset": dataset, "category": category, "seed": seed, "n_total": n, "k10": k10,
        "k_full": full.k, "k_stop": es.k_stop, "k_stop_over_k10": es.k_stop / k10,
        "k_es": es.k, "k_es_rel": es.k / full.k - 1, "identical": es.k == full.k,
        "d10": full.d10, "d10_hat": es.d10_hat, "d10_ratio": es.d10_hat / full.d10,
        "fit_slope": es.fit_slope, "fit_lo": es.fit_window[0], "fit_hi": es.fit_window[1],
        "s_k_full": float(s[full.k - 1]), "s_k_stop": float(s[es.k_stop - 1]),
        "s_k10": float(s[k10 - 1]), "saved": 1 - s[es.k_stop - 1] / s[k10 - 1],
        "live_s_k_stop": math.nan, "live_device": "", "live_prefix_exact": "",
        "rows_scored": 0, "rows_changed": 0, "max_rel_change": 0.0,
    }  # fmt: skip


# --- 2. Live check -----------------------------------------------------------------------------


def live_check(row: dict, artifacts: Path, data_dir: Path, cache) -> None:
    ds, cat, seed = row["dataset"], row["category"], row["seed"]
    sup = B.support_features(ds, cat, seed, cache=cache, artifacts_dir=artifacts,
                             data_dir=data_dir)  # fmt: skip
    m10 = B.bank_dir(artifacts, {"dataset": ds, "category": cat, "setting": "m10", "seed": seed})
    meta = json.loads((m10 / "meta.json").read_text())
    if sup.manifest_sha256 != meta["manifest_sha256"] or len(sup.features) != row["n_total"]:
        raise RuntimeError(f"{m10}: support set differs from the one the bank was built on")
    g = B.load_greedy(m10)
    stop = CertifiedStop(row["k10"])
    c = greedy_coreset(sup.features, row["k10"], seed=seed, device=meta["greedy"]["device"],
                       method=meta["greedy"]["method"], stop=stop)  # fmt: skip
    k = stop.k_stop
    exact = (
        k == row["k_stop"] == c.info.get("stopped_at") == len(c.order)
        and np.array_equal(c.order, g["order"][:k])
        and np.array_equal(c.d, g["d"][:k])
    )
    if not exact:
        raise RuntimeError(f"{ds}/{cat}/seed{seed}: the live stopped run is not the prefix")
    row |= {"live_s_k_stop": float(c.seconds[-1]), "live_device": c.info["device"],
            "live_prefix_exact": True}  # fmt: skip


# --- 3. Scores ---------------------------------------------------------------------------------


def read_run(scores_root: Path, ds: str, cat: str, seed: int) -> tuple[pd.DataFrame, dict]:
    run = scores_root / ds / cat / "aso" / f"seed{seed}"
    df = pq.read_table(run / "scores.parquet").to_pandas()
    return df, json.loads((run / "run.json").read_text())


@torch.inference_mode()
def score_prefix(spec: dict, df: pd.DataFrame, k: int) -> np.ndarray:
    """Image scores of the run's non-support rows against m10's first k patches."""
    rows = c2_order([r for r in spec["manifest_rows"] if r["role"] != "support"])
    if [r["image_id"] for r in rows] != df.image_id.tolist():
        raise RuntimeError("scores.parquet rows are not the manifest's non-support rows")
    m10 = np.load(spec["m10"] / "features.npy", mmap_mode="r")
    dev = spec["device"]
    bank = torch.from_numpy(np.array(m10[:k])).to(dev, torch.float32)
    out, bs = [], spec["batch_size"]
    for start in range(0, len(rows), bs):
        chunk = rows[start : start + bs]
        feats = spec["cache"].get_features([r["image_id"] for r in chunk],
                                           [r["path"] for r in chunk])  # fmt: skip
        image, _ = score_patches(torch.from_numpy(feats).to(dev), bank, spec["reweight_b"])
        out.append(image.cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(out)


# --- 4. Metrics --------------------------------------------------------------------------------


def run_metrics(df: pd.DataFrame, scores: np.ndarray, alpha: float, delta: float) -> dict | None:
    """Image-level metrics at one target, as report.evaluate: tau from calib rows first."""
    role, y = df.role.to_numpy(), df.label.to_numpy()
    try:
        tau = fit_threshold(scores[role == "calib"], alpha, delta).tau
    except CalibrationSizeError:
        return None
    ev = np.isin(role, ["eval_normal", "test"])
    op = operating_point(scores[ev], y[ev], tau)
    pts = (role == "test") & (y == 1) & (df.defect_type.to_numpy() == "points")
    if pts.any():
        pt = operating_point(scores[pts], y[pts], tau)
        point = {POINT: pt.recall, f"{POINT}_ci_low": pt.recall_ci[0],
                 f"{POINT}_ci_high": pt.recall_ci[1], "n_point": pt.n_defect,
                 "flagged_point": pt.tp}  # fmt: skip
    else:
        point = dict.fromkeys((POINT, f"{POINT}_ci_low", f"{POINT}_ci_high", "n_point",
                               "flagged_point"), math.nan)  # fmt: skip
    return {
        "tau": tau, "fpr": op.fpr, "fpr_ci_low": op.fpr_ci[0], "fpr_ci_high": op.fpr_ci[1],
        "recall": op.recall, "recall_ci_low": op.recall_ci[0],
        "recall_ci_high": op.recall_ci[1], **point, "n_normal": op.n_normal,
        "n_defect": op.n_defect, "fp": op.fp, "tp": op.tp,
        "image_auroc": image_auroc(scores[ev], y[ev]),
    }  # fmt: skip


def check_against_report(per_seed: pd.DataFrame, artifacts: Path, ds: str, alpha: float):
    """Full ASO here must equal argus report's aso rows to TOL."""
    for cat, g in per_seed[per_seed.setting == "aso"].groupby("category"):
        path = artifacts / "results" / ds / cat / f"memory_sweep_alpha{alpha:g}_seeds.csv"
        ref = pd.read_csv(path)
        ref = ref[ref.setting == "aso"].set_index("seed").sort_index()
        mine = g.set_index("seed").sort_index()
        if list(ref.index) != list(mine.index):
            raise RuntimeError(f"{path}: seeds differ")
        for m in MATCH:
            a, b = mine[m].to_numpy(float), ref[m].to_numpy(float)
            if not np.allclose(a, b, rtol=0, atol=TOL, equal_nan=True):
                raise RuntimeError(f"{path}: aso {m} differs from report.py ({a} vs {b})")


# --- 5. Comparison -----------------------------------------------------------------------------


def compare(per_seed: pd.DataFrame, cat: str, alpha: float) -> dict:
    g = per_seed[per_seed.category == cat]
    a = g[g.setting == "aso_es"].set_index("seed").sort_index()
    b = g[g.setting == "aso"].set_index("seed").sort_index()
    out = {"category": cat, "alpha": alpha, "seeds": len(a),
           "changed": int((~a.identical).sum())}  # fmt: skip
    for m in METRICS:
        d = a[m] - b[m]
        out |= {f"delta_{m}": d.mean(), f"delta_{m}_min": d.min(), f"delta_{m}_max": d.max()}
        if m in MOVES:
            out[f"{m}_moves"] = _moves(a[m], b[m])
    out["auroc_flat"] = bool(abs(out["delta_image_auroc"]) <= FLAT + EPS)
    moved = [m for m in MOVES if out[f"{m}_moves"]]
    if out["changed"] == 0:
        out["reading"] = "identical by construction"
    elif moved:
        out["reading"] = "moves: " + ", ".join(moved)
    else:
        zero = all(out[f"delta_{m}_min"] == out[f"delta_{m}_max"] == 0 for m in METRICS
                   if not pd.isna(out[f"delta_{m}"]))  # fmt: skip
        out["reading"] = ("not resolved" + (" (Δ = 0 on every seed)" if zero else "")
                          + (", AUROC flat" if out["auroc_flat"] else ""))  # fmt: skip
    return out


def _range(mean, lo, hi, f="{:.3f}") -> str:
    if pd.isna(mean):
        return "—"
    return f"{f.format(mean)} ({f.format(lo)}–{f.format(hi)})"


def _signed(mean, lo, hi) -> str:
    if pd.isna(mean):
        return "—"
    return f"{mean:+.4f} ({lo:+.4f} to {hi:+.4f})"


def metrics_markdown(per_seed: pd.DataFrame, effects: list[dict], ds: str, alpha: float) -> str:
    has_point = per_seed[POINT].notna().any()
    cols = ["FPR", "Recall", *(["Point recall"] if has_point else []), "Image AUROC"]
    ms = ["fpr", "recall", *([POINT] if has_point else []), "image_auroc"]
    lines = [f"### {ds}, α = {alpha:g}", ""]
    lines += ["| Category | Setting | k (per seed) | " + " | ".join(cols) + " | Reading |",
              "|---" * (len(cols) + 4) + "|"]  # fmt: skip
    for e in effects:
        cat = e["category"]
        g = per_seed[per_seed.category == cat]
        for s, label in (("aso", "full ASO"), ("aso_es", "early stop")):
            r = g[g.setting == s].sort_values("seed")
            ks = ", ".join(f"{k:,}" + ("" if s == "aso" or same else "*")
                           for k, same in zip(r.k, r.identical, strict=True))  # fmt: skip
            cells = [_range(r[m].mean(), r[m].min(), r[m].max()) for m in ms]
            lines.append(f"| {cat} | {label} | {ks} | " + " | ".join(cells) + " | |")
        cells = [_signed(e[f"delta_{m}"], e[f"delta_{m}_min"], e[f"delta_{m}_max"]) for m in ms]
        lines.append(f"| {cat} | Δ (early − full) | {e['changed']} of {e['seeds']} changed | "
                     + " | ".join(cells) + f" | {e['reading']} |")  # fmt: skip
    lines += ["", "Mean (min–max) over seeds; Δ is paired per seed. * marks a seed whose "
              "k\\*_es differs from k\\*; the other seeds use the `aso` bank itself (identical "
              "by construction). Image level only.", ""]  # fmt: skip
    return "\n".join(lines)


def curves_markdown(rows: list[dict], seeds: list[int]) -> str:
    head = (
        "| Dataset | Category | Seed | k10 | k* (full) | k_stop (k_stop/k10) | k*_es | "
        "d̂10/d10 | s(k*) | s(k_stop) | s(k10) = aso_search_s | Saved | Live s(k_stop) |"
    )
    lines = [head, "|---" * 13 + "|"]
    for r in rows:
        es = f"{r['k_es']:,}" + ("" if r["identical"] else f" ({r['k_es_rel']:+.1%})")
        live = "" if math.isnan(r["live_s_k_stop"]) else f"{r['live_s_k_stop']:.1f}"
        lines.append(
            f"| {r['dataset']} | {r['category']} | {_seed_label(r['seed'], seeds)} | "
            f"{r['k10']:,} | {r['k_full']:,} | {r['k_stop']:,} ({r['k_stop_over_k10']:.2f}) | "
            f"{es} | {r['d10_ratio']:.3f} | {r['s_k_full']:.1f} | {r['s_k_stop']:.1f} | "
            f"{r['s_k10']:.1f} | {r['saved']:.0%} | {live} |"
        )
    return "\n".join(lines) + "\n"


# --- Main --------------------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=("mvtec_ad", "isp_ad"))
    ap.add_argument("--artifacts", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--skip-live", action="store_true", help="skip the CPU greedy live check")
    args = ap.parse_args(argv)
    ds = args.dataset
    artifacts = args.artifacts or paths.artifacts_dir()
    data_dir = args.data_dir or paths.data_dir()
    cfg = paths.load_run_config(EXPERIMENT, ds)
    cats, seeds = list(cfg["categories"]), list(cfg["seeds"])
    out_dir = artifacts / "results" / "aso_early_stop"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = make_cache(cfg, data_dir)
    dev = resolve_device(cfg["device"])
    t0 = time.perf_counter()

    # 1-2. Curves and the live check.
    rows = [curve_row(artifacts, ds, c, s) for c in cats for s in seeds]
    live_cat, live_seed = LIVE[ds]
    if not args.skip_live:
        row = next(r for r in rows if r["category"] == live_cat and r["seed"] == seeds[live_seed])
        live_check(row, artifacts, data_dir, cache)
        print(f"live check {ds}/{live_cat}/seed{row['seed']}: stopped at {row['k_stop']:,} in "
              f"{row['live_s_k_stop']:.1f} s on {row['live_device']} (recorded "
              f"{row['s_k_stop']:.1f} s); order and d equal the recorded prefix")  # fmt: skip
    print(curves_markdown(rows, seeds))

    # 3. Scores: the aso file, or a re-score against m10's first k*_es patches.
    targets, delta = load_targets()
    scored = []
    for r in rows:
        cat, seed = r["category"], r["seed"]
        df, info = read_run(artifacts / cfg["outputs"]["scores"], ds, cat, seed)
        if info["coreset_size"] != r["k_full"]:
            raise RuntimeError(f"{ds}/{cat}/seed{seed}: run.json coreset_size != k*")
        m10 = B.bank_dir(artifacts, {"dataset": ds, "category": cat, "setting": "m10",
                                     "seed": seed})  # fmt: skip
        aso_dir = B.bank_dir(artifacts, {"dataset": ds, "category": cat, "setting": "aso",
                                         "seed": seed})  # fmt: skip
        m10_feats = np.load(m10 / "features.npy", mmap_mode="r")
        if not np.array_equal(np.load(aso_dir / "features.npy"), m10_feats[: r["k_full"]]):
            raise RuntimeError(f"{aso_dir}: the aso bank is not m10's first k* patches")
        manifest = splits.manifest_path(artifacts, ds, cat, seed)
        spec = {"manifest_rows": splits.read_manifest(manifest), "m10": m10, "cache": cache,
                "device": dev, "batch_size": cfg["scoring"]["batch_size"],
                "reweight_b": cfg["scoring"]["reweight_b"]}  # fmt: skip
        file_scores = df.score.to_numpy()
        identity = cat == live_cat and seed == seeds[live_seed]
        if not r["identical"]:
            es_scores = score_prefix(spec, df, r["k_es"])
            rel = (es_scores.astype(np.float64) - file_scores) / file_scores
            r |= {"rows_scored": len(rel), "rows_changed": int((es_scores != file_scores).sum()),
                  "max_rel_change": float(np.abs(rel).max())}  # fmt: skip
            print(f"{ds}/{cat}/seed{seed}: re-scored at k*_es = {r['k_es']:,} "
                  f"(k* = {r['k_full']:,}) on {device_name(dev)}: {r['rows_changed']} of "
                  f"{len(rel)} image scores change, by at most "
                  f"{r['max_rel_change']:.2%}")  # fmt: skip
        else:
            es_scores = file_scores
            if identity:
                again = score_prefix(spec, df, r["k_full"])
                if again.dtype != file_scores.dtype or again.tobytes() != file_scores.tobytes():
                    raise RuntimeError(f"{ds}/{cat}/seed{seed}: re-score is not bit-identical")
                print(f"{ds}/{cat}/seed{seed}: re-scored at k* = {r['k_full']:,} on "
                      f"{device_name(dev)}: bit-identical to scores.parquet")  # fmt: skip
        scored.append((r, df, file_scores, es_scores))

    pd.DataFrame(rows).to_csv(out_dir / f"{ds}_curves.csv", index=False)
    (out_dir / f"{ds}_curves.md").write_text(curves_markdown(rows, seeds), encoding="utf-8")

    # 4-5. Metrics and the comparison, per target.
    for alpha in targets:
        per_seed = []
        for r, df, full_s, es_s in scored:
            for setting, s, k in (("aso", full_s, r["k_full"]), ("aso_es", es_s, r["k_es"])):
                m = run_metrics(df, s, alpha, delta)
                if m is None:
                    break
                per_seed.append(
                    {
                        "category": r["category"],
                        "seed": r["seed"],
                        "setting": setting,
                        "k": k,
                        "identical": r["identical"],
                        **m,
                    }
                )
        if not per_seed:
            print(f"α = {alpha:g}: calibration set too small, skipped")
            continue
        per_seed = pd.DataFrame(per_seed)
        check_against_report(per_seed, artifacts, ds, alpha)
        effects = [compare(per_seed, c, alpha) for c in cats]
        per_seed.to_csv(out_dir / f"{ds}_alpha{alpha:g}_seeds.csv", index=False)
        pd.DataFrame(effects).to_csv(out_dir / f"{ds}_alpha{alpha:g}_effects.csv", index=False)
        md = metrics_markdown(per_seed, effects, ds, alpha)
        (out_dir / f"{ds}_alpha{alpha:g}.md").write_text(md, encoding="utf-8")
        print(md)
    print(f"full ASO equals report.py's aso rows to {TOL:g}; wrote {out_dir} in "
          f"{time.perf_counter() - t0:.0f} s")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
