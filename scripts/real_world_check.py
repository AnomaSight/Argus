"""Would the detector work on photos taken outside the factory setup? (a demo-side check)

MVTec AD photos come from one fixed rig: same camera, framing, lighting and background. A photo
from a phone or the web differs in exactly those ways. This script changes the held-out
eval_normal and test images of each clean run in those ways and measures, at the run's
calibrated tau (never refitted), the share of good parts flagged (FPR) and of defects caught
(recall). It also scores the other category's good parts ("other object").

    python scripts/real_world_check.py [--settings m100 m10] [--alpha 0.1 0.05] [--device auto]

Writes artifacts/results/real_world/{dataset}/{category}/real_world.csv. Not part of the study
protocol (no transform here is a severity ladder); it answers the deployment question.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from scipy import ndimage

from argus.calibration.tolerance import load_threshold
from argus.data.transforms import load_image
from argus.detector import load_detector

ROOT = Path(__file__).resolve().parents[1]


def _border(img: Image.Image) -> tuple[int, ...]:
    a = np.asarray(img)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return tuple(int(v) for v in np.median(edge, axis=0))


def object_mask(img: Image.Image) -> np.ndarray:
    """The part, against the rig's plain background: pixels far from the border colour."""
    a = np.asarray(img, dtype=np.float32)
    bg = np.array(_border(img), np.float32)
    dist = np.abs(a - bg).max(axis=2)
    # Dark rig (hazelnut): the part's dark stripes sit close to it, so a low cut. Light rig
    # (screw): a low cut would keep the part's shadow.
    m = ndimage.gaussian_filter(dist, 3) > (30 if bg.mean() < 100 else 60)
    lab, n = ndimage.label(m)
    if n:
        m = lab == (np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1)
    m = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=5))
    return ndimage.gaussian_filter(m.astype(np.float32), 2)  # soft edge


def _wood(w: int, h: int) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(7)
    noise = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), (40, 4))
    grain = np.sin(x / 9 + 6 * noise) * 0.5 + 0.5
    base = np.array([150, 105, 65], np.float32)
    return np.clip(base[None, None] * (0.75 + 0.35 * grain[..., None]), 0, 255)


def _on_background(img: Image.Image, bg: np.ndarray) -> Image.Image:
    a = np.asarray(img, dtype=np.float32)
    m = object_mask(img)[..., None]
    return Image.fromarray(np.uint8(a * m + bg * (1 - m)))


def _zoom(img: Image.Image, f: float) -> Image.Image:
    w, h = img.size
    if f > 1:  # crop in
        cw, ch = round(w / f), round(h / f)
        return img.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)).resize((w, h))
    out = Image.new("RGB", (w, h), _border(img))
    small = img.resize((round(w * f), round(h * f)))
    out.paste(small, ((w - small.width) // 2, (h - small.height) // 2))
    return out


def _tint(img: Image.Image) -> Image.Image:
    a = np.asarray(img, dtype=np.float32) * np.array([1.12, 1.0, 0.82])
    return Image.fromarray(np.uint8(np.clip(a, 0, 255)))


TRANSFORMS = {
    "clean": lambda im: im,
    "flip": ImageOps.mirror,
    "rotate 90": lambda im: im.rotate(90),
    "rotate 15": lambda im: im.rotate(15, resample=Image.BILINEAR, fillcolor=_border(im)),
    "shift 10%": lambda im: im.rotate(
        0, translate=(im.width // 10, im.height // 10), fillcolor=_border(im)
    ),
    "zoom out 0.75": lambda im: _zoom(im, 0.75),
    "zoom in 1.25": lambda im: _zoom(im, 1.25),
    "warm lighting": _tint,
    "greyscale": lambda im: ImageOps.grayscale(im).convert("RGB"),
    "white background": lambda im: _on_background(im, np.full((im.height, im.width, 3), 245.0)),
    "wood background": lambda im: _on_background(im, _wood(im.width, im.height)),
}


def _rows(run: Path, art: Path):
    info = json.loads((run / "run.json").read_text())
    df = pq.read_table(
        run / "scores.parquet", filters=[("role", "in", ["eval_normal", "test"])]
    ).to_pandas()
    paths = pd.read_csv(art / info["split_manifest"], dtype=str).set_index("image_id").path
    return df.label.to_numpy(), [paths[i] for i in df.image_id]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--dataset", default="mvtec_ad")
    ap.add_argument("--settings", nargs="+", default=["m100"])
    ap.add_argument("--alpha", nargs="+", type=float, default=[0.1, 0.05])
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    scores_dir = args.artifacts / "scores" / args.dataset
    cats = sorted(p.name for p in scores_dir.iterdir() if p.is_dir())
    for cat in cats:
        out, other = [], [c for c in cats if c != cat]
        for setting in args.settings:
            for run in sorted((scores_dir / cat / setting).glob("seed*")):
                # The test-set lock (fair-test rule 2): load tau before reading eval/test rows.
                taus = {a: load_threshold(run, a, args.delta).tau for a in args.alpha}
                labels, paths = _rows(run, args.artifacts)
                images = [load_image(args.data_dir, p) for p in paths]
                det = load_detector(
                    args.artifacts / "banks" / run.relative_to(scores_dir.parent), args.device
                )
                cases = {name: (f, images, labels) for name, f in TRANSFORMS.items()}
                for o in other:  # the other category's good parts, unchanged
                    o_run = sorted((scores_dir / o / setting).glob("seed*"))[0]
                    for a in args.alpha:  # its lock too, before its rows are read
                        load_threshold(o_run, a, args.delta)
                    ol, op = _rows(o_run, args.artifacts)
                    goods = [
                        load_image(args.data_dir, p)
                        for p, lab in zip(op, ol, strict=True)
                        if lab == 0
                    ]
                    cases[f"other object ({o})"] = (lambda im: im, goods, np.zeros(len(goods), int))
                for name, (f, imgs, labs) in cases.items():
                    s, _ = det.score_batch([f(im) for im in imgs], batch_size=16)
                    for a, tau in taus.items():
                        good, bad = s[labs == 0], s[labs == 1]
                        out.append({
                            "category": cat, "setting": setting, "seed": det.info["seed"],
                            "alpha": a, "tau": tau, "case": name,
                            "n_good": len(good), "fpr": float((good > tau).mean()),
                            "n_defect": len(bad),
                            "recall": float((bad > tau).mean()) if len(bad) else np.nan,
                            "median_good_score": float(np.median(good)),
                        })  # fmt: skip
                    print(cat, setting, det.info["seed"], name, flush=True)
        dest = args.artifacts / "results" / "real_world" / args.dataset / cat
        dest.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(out).to_csv(dest / "real_world.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
