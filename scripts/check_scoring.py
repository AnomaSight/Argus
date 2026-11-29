"""A2.4 real-weight checks: identical image, synthetic paste and timing, on saved banks.

Uses only **support and calib** rows, never eval_normal or test (protocol rules 1 and 4).
Needs the saved banks (``argus banks``), the split manifests, the data and the IMAGENET1K_V1
weights; the identical-image check also needs the feature cache:

    python scripts/check_scoring.py [--dataset mvtec_ad] [--category hazelnut] [--seed N]
        [--settings m100 m10 m1 aso] [--device auto] [--checks identical paste timing]
        [--n-paste 8] [--json OUT]

1. Identical image: 3 support images' cached features against m100 must score exactly 0;
   their scores against m10 are reported.
2. Synthetic paste: the first N calib images, each with a 32 x 32 input-frame square of one
   colour pasted at its own position (mapped to raw pixels through the preset's resize and
   crop). Reports clean and pasted scores, the heatmap peak, whether it is inside the square
   (and within 8 px), hm.max() / score, and the peak under squared patch scores.
3. Timing: ms per image for features, knn and heatmap at batch 1 and 8, synchronised, with
   the first 5 images (batch 1) or the first batch (batch 8) excluded, per setting (C2's
   ms_per_image covers features + knn + heatmap).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from argus.data import splits, verify
from argus.data.transforms import get_preset, image_transform, input_size, load_image
from argus.features.backbone import Backbone, device_name, resolve_device
from argus.features.patch_features import patch_features
from argus.memory.bank import SETTINGS, bank_dir, load_bank, support_features
from argus.scoring.heatmap import heatmaps
from argus.scoring.patchcore import score_images, score_patches
from argus.utils import config
from argus.utils.memory import sync

SIDE = 32  # pasted square, input-frame pixels
COLOUR = (0, 200, 0)
WARMUP = 5
NEAR = 8  # px: "within 8 px of the square"


def raw_box(preset: str, raw_hw, top: int, left: int, side: int) -> tuple[int, int, int, int]:
    """An input-frame square -> raw-pixel box (r0, r1, c0, c1), inverting the preset's resize
    and centre crop (torchvision's arithmetic, as in argus.data.transforms)."""
    p, (h, w) = get_preset(preset), raw_hw
    if isinstance(p.resize, int):
        short = min(h, w)
        rh, rw = (p.resize, int(p.resize * w / h)) if h <= w else (int(p.resize * h / w), p.resize)
        sy = sx = p.resize / short
    else:
        rh, rw = p.resize
        sy, sx = rh / h, rw / w
    oy = int(round((rh - p.crop) / 2.0)) if p.crop else 0
    ox = int(round((rw - p.crop) / 2.0)) if p.crop else 0
    return (
        round((top + oy) / sy),
        round((top + side + oy) / sy),
        round((left + ox) / sx),
        round((left + side + ox) / sx),
    )


def positions(n: int, size: tuple[int, int]) -> list[tuple[int, int]]:
    """n spread-out top-left corners, at least 16 px from the border."""
    h, w = size
    return [(16 + (i * 53) % (h - SIDE - 32), 16 + (i * 97) % (w - SIDE - 32)) for i in range(n)]


def rows(dataset, category, seed, role):
    path = splits.manifest_path(config.artifacts_dir(), dataset, category, seed)
    return [r for r in splits.read_manifest(path) if r["role"] == role]


def load_banks(dataset, category, seed, settings, dev):
    out = {}
    for s in settings:
        info = {"dataset": dataset, "category": category, "setting": s, "seed": seed}
        bank = load_bank(bank_dir(config.artifacts_dir(), info))
        out[s] = (bank, torch.from_numpy(bank.features).to(dev, torch.float32))
    return out


def check_identical(args, banks, dev) -> dict:
    sup = support_features(args.dataset, args.category, args.seed)
    p = sup.patches_per_image
    feats = torch.from_numpy(sup.features[: 3 * p].reshape(3, p, -1)).to(dev)
    out = {}
    for s in ("m100", "m10"):
        if s in banks:
            image, patch = score_patches(feats, banks[s][1])
            out[s] = {"scores": image.cpu().tolist(), "max_patch": float(patch.max())}
    return out


def check_paste(args, banks, net, dev) -> dict:
    preset = verify.load_config(args.dataset)["preprocess"]
    size, t = input_size(preset), image_transform(preset)
    calib = rows(args.dataset, args.category, args.seed, "calib")[: args.n_paste]
    clean, pasted, boxes = [], [], []
    for r, (top, left) in zip(calib, positions(len(calib), size), strict=True):
        img = load_image(config.data_dir(), r["path"]).convert("RGB")
        arr = np.asarray(img).copy()
        r0, r1, c0, c1 = raw_box(preset, arr.shape[:2], top, left, SIDE)
        arr[r0:r1, c0:c1] = COLOUR
        clean.append(t(img))
        pasted.append(t(Image.fromarray(arr)))
        boxes.append((top, left))
    out = {}
    with torch.inference_mode():
        fc, grid = patch_features(net, torch.stack(clean).to(dev))
        fp, _ = patch_features(net, torch.stack(pasted).to(dev))
    for s, (_, bank) in banks.items():
        sc, _ = score_images(fc, grid, bank, size)
        sp, maps = score_images(fp, grid, bank, size)
        _, patch = score_patches(fp, bank)
        sq_maps = heatmaps(patch.square(), grid, size)
        per = []
        for i, (top, left) in enumerate(boxes):
            pr, pc = np.unravel_index(np.argmax(maps[i]), size)
            qr, qc = np.unravel_index(np.argmax(sq_maps[i]), size)
            dy = max(top - pr, 0, pr - (top + SIDE - 1))
            dx = max(left - pc, 0, pc - (left + SIDE - 1))
            per.append({
                "clean": float(sc[i]), "pasted": float(sp[i]), "peak": [int(pr), int(pc)],
                "box": [top, left, SIDE], "inside": dy == 0 and dx == 0,
                "within_8px": max(dy, dx) <= NEAR,
                "hm_max_over_score": float(maps[i].max() / sp[i]),
                "squared_peak_shift_px": float(np.hypot(qr - pr, qc - pc)),
            })  # fmt: skip
        out[s] = per
    return out


def timing(args, banks, net, dev) -> dict:
    preset = verify.load_config(args.dataset)["preprocess"]
    size, t = input_size(preset), image_transform(preset)
    calib = rows(args.dataset, args.category, args.seed, "calib")[: WARMUP + 3 * 8 + 3]
    xs = [t(load_image(config.data_dir(), r["path"])) for r in calib]
    out = {}
    for s, (_, bank) in banks.items():
        out[s] = {}
        for bs in (1, 8):
            chunks = [xs[i : i + bs] for i in range(0, len(xs) - bs + 1, bs)]
            skip = WARMUP if bs == 1 else 1
            tot = {"features": 0.0, "knn": 0.0, "heatmap": 0.0}
            n = 0
            for j, chunk in enumerate(chunks):
                x = torch.stack(chunk).to(dev)
                sync(dev)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    feats, grid = patch_features(net, x)
                sync(dev)
                t1 = time.perf_counter()
                _, patch = score_patches(feats, bank)
                sync(dev)
                t2 = time.perf_counter()
                heatmaps(patch, grid, size)
                t3 = time.perf_counter()
                if j >= skip:
                    tot["features"] += t1 - t0
                    tot["knn"] += t2 - t1
                    tot["heatmap"] += t3 - t2
                    n += len(chunk)
            out[s][bs] = {k: 1000 * v / n for k, v in tot.items()} | {"images": n}
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", default="mvtec_ad", choices=verify.DATASETS)
    p.add_argument("--category", default="hazelnut")
    p.add_argument("--seed", type=int, default=20260801)
    p.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=SETTINGS)
    p.add_argument("--device", default="auto")
    p.add_argument("--checks", nargs="+", default=["identical", "paste", "timing"])
    p.add_argument("--n-paste", type=int, default=8)
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    dev = resolve_device(args.device)
    banks = load_banks(args.dataset, args.category, args.seed, args.settings, dev)
    net = Backbone().to(dev)
    name = f"{args.dataset}/{args.category}/seed{args.seed} on {device_name(dev)}"
    result = {"run": name, "sizes": {s: b.info["coreset_size"] for s, (b, _) in banks.items()}}
    print(name, result["sizes"])
    if "identical" in args.checks:
        r = result["identical"] = check_identical(args, banks, dev)
        for s, v in r.items():
            print(f"identical vs {s}: scores {[f'{x:.6f}' for x in v['scores']]}, "
                  f"max patch {v['max_patch']:.6f}")  # fmt: skip
    if "paste" in args.checks:
        r = result["paste"] = check_paste(args, banks, net, dev)
        for s, per in r.items():
            ratio = [x["hm_max_over_score"] for x in per]
            print(
                f"paste {s:5s}: inside {sum(x['inside'] for x in per)}/{len(per)}, within 8 px "
                f"{sum(x['within_8px'] for x in per)}/{len(per)}; clean "
                f"{min(x['clean'] for x in per):.3f}-{max(x['clean'] for x in per):.3f}, pasted "
                f"{min(x['pasted'] for x in per):.3f}-{max(x['pasted'] for x in per):.3f}; "
                f"hm.max/score {min(ratio):.3f}-{max(ratio):.3f}; squared-score peak shift "
                f"max {max(x['squared_peak_shift_px'] for x in per):.1f} px"
            )
    if "timing" in args.checks:
        r = result["timing"] = timing(args, banks, net, dev)
        for s, by in r.items():
            cells = "  ".join(
                f"b{bs}: feat {v['features']:.1f} knn {v['knn']:.1f} hm {v['heatmap']:.1f} "
                f"total {v['features'] + v['knn'] + v['heatmap']:.1f} ms"
                for bs, v in by.items()
            )
            print(f"timing {s:5s} {cells}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
