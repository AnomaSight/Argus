"""A2.5 real-bank checks of ``argus.load_detector`` (C3), on calib images only.

Needs the saved banks (``argus banks``), the split manifests, the data, the IMAGENET1K_V1
weights and the feature cache (missing calib features are computed into it):

    python scripts/check_detector.py [--dataset mvtec_ad] [--category hazelnut] [--seed N]
        [--device auto] [--n 32] [--json OUT]

1. Load every setting's bank with ``load_detector``: info, load time, peak memory.
2. C3 rule 1: ``score_batch`` on N calib images against ``score_images`` on the same images'
   **cached** float16 features and the same bank (A2.6's path): max abs and rel score
   difference, max heatmap difference, pass at rtol=1e-4, atol=1e-5.
3. C3 rule 2: batch_size 1, 4 and 16 give the same scores and heatmaps (rtol=1e-4, atol=1e-5);
   the largest heatmap difference is reported too.
4. One backbone for all four banks.
5. Timing: ms per image for ``score`` (batch 1) and ``score_batch`` (batch 16).
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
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


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", default="mvtec_ad", choices=verify.DATASETS)
    p.add_argument("--category", default="hazelnut")
    p.add_argument("--seed", type=int, default=20260801)
    p.add_argument("--device", default="auto")
    p.add_argument("--n", type=int, default=32, help="calib images")
    p.add_argument("--json", type=Path)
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
    if args.json:
        args.json.write_text(json.dumps(out, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
