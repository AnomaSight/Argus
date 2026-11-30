"""A2.5 real-bank checks of ``argus.load_detector`` (C3), on calib images only.

Needs the saved banks (``argus banks``), the split manifests, the data, the IMAGENET1K_V1
weights and the feature cache (missing calib features are computed into it):

    python scripts/check_detector.py [--dataset mvtec_ad] [--category hazelnut] [--seed N]
        [--device auto] [--n 32] [--json OUT] [--scores-dir artifacts/scores]

1. Load every setting's bank with ``load_detector``: info, load time, peak memory.
2. C3 rule 1: ``score_batch`` on N calib images against ``score_images`` on the same images'
   **cached** float16 features and the same bank (A2.6's path): max abs and rel score
   difference, max heatmap difference, pass at rtol=1e-4, atol=1e-5.
3. C3 rule 2: batch_size 1, 4 and 16 give the same scores and heatmaps (rtol=1e-4, atol=1e-5);
   the largest heatmap difference is reported too.
4. One backbone for all four banks.
5. Timing: ms per image for ``score`` (batch 1) and ``score_batch`` (batch 16).

With ``--scores-dir PATH`` (A2.8), also C3 rule 1 against the run's **score file**, for each
setting's ``PATH/{dataset}/{category}/{setting}/seed{n}/``:

6. Read only the ``calib`` rows of ``scores.parquet`` (a ``role == "calib"`` filter), load each
   row's image through the manifest's ``path`` (``split_manifest`` from ``run.json``, resolved
   against ``$ARGUS_ARTIFACTS_DIR``, else ``run_dir.parents[4]``, as ``check_run`` does), and run
   ``load_detector(bank).score_batch(images, batch_size=8)``. The bank's ``config_hash`` must
   equal ``run.json``'s.
7. Scores against the file's ``score`` at rtol=1e-4, atol=1e-5; heatmaps rounded to float16
   against the stored float16 heatmaps, passing where every difference is at most one float16
   step at the stored value (``np.spacing``). Results go into the JSON under ``vs_file``; the
   script exits 1 if any setting fails.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from argus import detector as D
from argus.data import splits, verify
from argus.data.transforms import load_image
from argus.features.backbone import device_name, resolve_device
from argus.features.cache import FeatureCache
from argus.memory.bank import SETTINGS, bank_dir, load_bank
from argus.scoring.patchcore import score_images
from argus.utils import config
from argus.utils.memory import sync

RTOL, ATOL = 1e-4, 1e-5


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10  # bytes on macOS, KiB on Linux


def accel_mb(dev: torch.device) -> float | None:
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated(dev) / 2**20
    if dev.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return None


def compare(a_s, a_m, b_s, b_m) -> dict:
    diff = np.abs(a_s - b_s)
    return {
        "max_abs": float(diff.max()),
        "max_rel": float((diff / np.abs(b_s)).max()),
        "max_heatmap": float(np.abs(a_m - b_m).max()),
        "pass": bool(np.allclose(a_s, b_s, rtol=RTOL, atol=ATOL)),
        "exact": bool(np.array_equal(a_s, b_s) and np.array_equal(a_m, b_m)),
    }


def run_dir_for(scores_dir: Path, info: dict) -> Path:
    return (Path(scores_dir) / info["dataset"] / info["category"] / info["setting"]
            / f"seed{info['seed']}")  # fmt: skip


def against_file(det, run_dir: Path, batch_size: int = 8) -> dict:
    """C3 rule 1 against the run's score file, on its calib rows only."""
    run = json.loads((run_dir / "run.json").read_text())
    calib = pq.read_table(run_dir / "scores.parquet", filters=[("role", "==", "calib")])
    calib = calib.to_pandas()
    env = os.environ.get("ARGUS_ARTIFACTS_DIR")
    root = Path(env) if env else run_dir.parents[4]  # check_run's rule
    paths = {r["image_id"]: r["path"] for r in splits.read_manifest(root / run["split_manifest"])}
    images = [load_image(config.data_dir(), paths[i]) for i in calib.image_id]
    scores, maps = det.score_batch(images, batch_size=batch_size)
    file_scores = calib.score.to_numpy(np.float32)
    stored = np.stack([np.load(run_dir / h) for h in calib.heatmap_path])
    ours16 = maps.astype(np.float16)
    diff = np.abs(ours16.astype(np.float32) - stored.astype(np.float32))
    step = np.spacing(np.abs(stored)).astype(np.float32)  # one float16 step at the value
    sdiff = np.abs(scores.astype(np.float64) - file_scores.astype(np.float64))
    return {
        "rows": len(calib),
        "config_hash_match": det.info["config_hash"] == run["config_hash"],
        "score_max_abs": float(sdiff.max()),
        "score_max_rel": float((sdiff / np.abs(file_scores)).max()),
        "score_exact": bool(np.array_equal(scores, file_scores)),
        "score_pass": bool(np.allclose(scores, file_scores, rtol=RTOL, atol=ATOL)),
        "heatmap_max_abs_float32": float(np.abs(maps - stored.astype(np.float32)).max()),
        "heatmap_max_abs_float16": float(diff.max()),
        "heatmap_max_steps": float((diff / step).max()),
        "heatmap_pass": bool((diff <= step).all()),
        "device": run["device"],
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", default="mvtec_ad", choices=verify.DATASETS)
    p.add_argument("--category", default="hazelnut")
    p.add_argument("--seed", type=int, default=20260801)
    p.add_argument("--device", default="auto")
    p.add_argument("--n", type=int, default=32, help="calib images")
    p.add_argument("--json", type=Path)
    p.add_argument(
        "--scores-dir", type=Path, default=None,
        help="also compare score_batch with these C2 run folders (calib rows)",
    )  # fmt: skip
    args = p.parse_args(argv)
    dev = resolve_device(args.device)
    preset = verify.load_config(args.dataset)["preprocess"]
    manifest = splits.manifest_path(config.artifacts_dir(), args.dataset, args.category, args.seed)
    calib = [r for r in splits.read_manifest(manifest) if r["role"] == "calib"][: args.n]
    images = [load_image(config.data_dir(), r["path"]) for r in calib]
    cache = FeatureCache(preset, device=args.device)
    cached = torch.from_numpy(
        cache.get_features([r["image_id"] for r in calib], [r["path"] for r in calib])
    ).to(dev)
    side = math.isqrt(cached.shape[1])
    grid = (side, side)
    name = f"{args.dataset}/{args.category}/seed{args.seed} on {device_name(dev)}"
    writers = json.loads((cache.root / "config.json").read_text())["written_by"]
    print(f"{name}: {len(images)} calib images; cache written by {writers}")
    out = {"run": name, "settings": {}}
    dets = {}
    for s in SETTINGS:
        folder = bank_dir(config.artifacts_dir(), {"dataset": args.dataset,
                          "category": args.category, "setting": s, "seed": args.seed})  # fmt: skip
        t0 = time.perf_counter()
        dets[s] = D.load_detector(folder, device=args.device)
        out["settings"][s] = {"info": dets[s].info, "load_s": time.perf_counter() - t0}
    sync(dev)
    out["peak_rss_mb"], out["accel_mb"] = peak_rss_mb(), accel_mb(dev)
    out["backbones"] = len(D._BACKBONES)
    acc = "n/a" if out["accel_mb"] is None else f"{out['accel_mb']:.0f} MiB"
    print(
        f"loaded 4 banks: peak RSS {out['peak_rss_mb']:.0f} MiB, accelerator {acc}, "
        f"backbones {out['backbones']}"
    )
    for s, det in dets.items():
        r = out["settings"][s]
        bank = torch.from_numpy(
            load_bank(Path(bank_dir(config.artifacts_dir(), det.info))).features
        )
        pipe_s, pipe_m = score_images(
            cached, grid, bank.to(dev, torch.float32), det.info["input_size"]
        )
        by_bs = {}
        for bs in (16, 4, 1):
            sync(dev)
            t0 = time.perf_counter()
            by_bs[bs] = det.score_batch(images, batch_size=bs)
            sync(dev)
            r[f"score_batch_{bs}_ms"] = 1000 * (time.perf_counter() - t0) / len(images)
        r["rule1"] = compare(*by_bs[16], pipe_s, pipe_m)
        r["rule2"] = {
            bs: {
                "pass": bool(
                    np.allclose(by_bs[bs][0], by_bs[16][0], rtol=RTOL, atol=ATOL)
                    and np.allclose(by_bs[bs][1], by_bs[16][1], rtol=RTOL, atol=ATOL)
                ),
                "max_rel_score": float(np.max(np.abs(by_bs[bs][0] - by_bs[16][0]) / by_bs[16][0])),
                "max_heatmap": float(np.abs(by_bs[bs][1] - by_bs[16][1]).max()),
            }
            for bs in (1, 4)
        }
        det.score(images[0])  # warm-up
        sync(dev)
        t0 = time.perf_counter()
        for im in images[:16]:
            det.score(im)
        sync(dev)
        r["score_ms"] = 1000 * (time.perf_counter() - t0) / 16
        i, x, r2 = det.info, r["rule1"], list(r["rule2"].values())
        print(
            f"  {s:5s} size {i['coreset_size']:>7,} load {r['load_s']:.2f} s | rule 1 "
            f"{'pass' if x['pass'] else 'FAIL'}{' (exact)' if x['exact'] else ''}: max abs "
            f"{x['max_abs']:.2e} rel {x['max_rel']:.2e} heatmap {x['max_heatmap']:.2e} | rule 2 "
            f"{'pass' if all(v['pass'] for v in r2) else 'FAIL'} (heatmap "
            f"{max(v['max_heatmap'] for v in r2):.1e}) | score {r['score_ms']:.1f} ms, "
            f"score_batch(16) {r['score_batch_16_ms']:.1f} ms/image"
        )
    failed = False
    if args.scores_dir:
        out["vs_file"] = {}
        print(f"against the score files under {args.scores_dir} (calib rows, batch_size 8):")
        for s, det in dets.items():
            run_dir = run_dir_for(args.scores_dir, det.info)
            if not (run_dir / "run.json").is_file():  # e.g. ISP-AD before A3.3 scores m10-aso
                out["vs_file"][s] = None
                print(f"  {s:5s} no score folder at {run_dir}; not compared")
                continue
            v = out["vs_file"][s] = against_file(det, run_dir)
            ok = v["config_hash_match"] and v["score_pass"] and v["heatmap_pass"]
            failed |= not ok
            print(
                f"  {s:5s} {v['rows']} rows | {'pass' if ok else 'FAIL'} | score max abs "
                f"{v['score_max_abs']:.2e} rel {v['score_max_rel']:.2e}"
                f"{' (exact)' if v['score_exact'] else ''} | heatmap float32 "
                f"{v['heatmap_max_abs_float32']:.1e}, as float16 "
                f"{v['heatmap_max_abs_float16']:.1e} ({v['heatmap_max_steps']:.2f} steps) | "
                f"config_hash {'match' if v['config_hash_match'] else 'MISMATCH'} | file "
                f"written on {v['device']}"
            )
        if not any(out["vs_file"].values()):
            print(f"FAIL: no score folder for any setting under {args.scores_dir}")
            failed = True
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2, default=str) + "\n")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
