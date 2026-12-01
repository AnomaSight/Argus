"""Near-duplicate check (A3.4, D5): how close is each evaluation image to its nearest support image?

    python scripts/check_near_duplicates.py --dataset isp_ad [--out artifacts/checks/...md]

For each (category, seed), every image of the C1 manifest's `support`, `calib`, `eval_normal` and
`test` (label 1) roles is read as greyscale, resized to 64 x 64 with PIL BOX and scaled to [0, 1].
Each non-support image gets its nearest-support RMS pixel distance; support images get their
leave-one-out nearest neighbour within support, as a reference. Per role it reports n, min,
1st and 5th percentile, median, and how many distances are exactly 0 or below 0.01.

How to read it (fixed in A3.4 before any metric): `calib` and `eval_normal` are drawn from the
same pool, so their distributions should look alike. Near-copies of support among evaluation
normals would lower their scores and could inflate AUROC; this informs A3.2's AUROC gap only.
It reads pixels and manifests only, never a score, and it changes no split and drops no image.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from argus.data import splits, verify
from argus.utils import config

SIDE = 64
ROLES = ("support", "calib", "eval_normal", "test")
CLOSE = 0.01


def load(data_dir: Path, path: str) -> np.ndarray:
    with Image.open(data_dir / path) as img:
        small = img.convert("L").resize((SIDE, SIDE), Image.Resampling.BOX)
    return np.asarray(small, dtype=np.float64).ravel() / 255.0


def nearest(queries: np.ndarray, support: np.ndarray, exclude_self: bool = False) -> np.ndarray:
    """RMS distance from each query row to its nearest support row (exact at the minimum)."""
    d2 = (queries**2).sum(1)[:, None] + (support**2).sum(1)[None, :] - 2 * queries @ support.T
    if exclude_self:
        np.fill_diagonal(d2, np.inf)
    j = d2.argmin(1)
    return np.sqrt(((queries - support[j]) ** 2).mean(1))  # recomputed exactly, not from d2


def check(dataset: str, category: str, seed: int, data_dir: Path) -> dict[str, np.ndarray]:
    rows = splits.read_manifest(splits.manifest_path(config.artifacts_dir(), dataset, category,
                                                     seed))  # fmt: skip
    by_role = {r: [x for x in rows if x["role"] == r and (r != "test" or int(x["label"]) == 1)]
               for r in ROLES}  # fmt: skip
    arrays = {r: np.stack([load(data_dir, x["path"]) for x in xs]) for r, xs in by_role.items()}
    out = {"support": nearest(arrays["support"], arrays["support"], exclude_self=True)}
    for r in ROLES[1:]:
        out[r] = nearest(arrays[r], arrays["support"])
    return out


def summary(d: np.ndarray) -> list[str]:
    p1, p5, med = np.percentile(d, [1, 5, 50])
    return [str(d.size), f"{d.min():.4f}", f"{p1:.4f}", f"{p5:.4f}", f"{med:.4f}",
            str(int((d == 0).sum())), str(int((d < CLOSE).sum()))]  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="isp_ad", choices=verify.DATASETS)
    ap.add_argument("--category", nargs="+")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    cfg = verify.load_config(args.dataset)
    cats = args.category or list(cfg["categories"])
    out = args.out or config.artifacts_dir() / "checks" / f"a34_near_duplicates_{args.dataset}.md"
    cols = ["Category", "Seed", "Role", "n", "min", "p1", "p5", "median", "= 0", f"< {CLOSE:g}"]
    lines = [f"## Nearest-support RMS pixel distance: {args.dataset}", "",
             f"Greyscale, {SIDE} × {SIDE} (PIL BOX), pixels in [0, 1]. `support` is its own "
             "leave-one-out nearest neighbour; `test` is defects only.", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]  # fmt: skip
    for cat in cats:
        for seed in cfg["seeds"]:
            res = check(args.dataset, cat, seed, config.data_dir())
            for role in ROLES:
                lines.append("| " + " | ".join([cat, str(seed), role, *summary(res[role])]) + " |")
            print(f"{cat} seed{seed}: done")
    lines.append("")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print("\n".join(lines))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
