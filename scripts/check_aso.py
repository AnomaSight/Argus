"""A2.2 real-data check: ASO's k* on cached support features, under every normalisation.

Needs the C1 split manifests (A1.2) and the data (A1.1); missing features are computed into
the feature cache (A1.4). One greedy run to k10 = int(0.1 * N) per dataset, category and seed:

    python scripts/check_aso.py --dataset mvtec_ad --category hazelnut screw \
        --seed 20260801 20260802 20260803 [--device auto] [--out artifacts/aso] [--all-train]

Prints one row per run: N, k10, d(2), d_10%, k*/k10 and k*/N for each normalisation, the greedy
seconds and the device. Writes ``{out}/{dataset}/{category}/seed{n}/curve.csv`` (+ ``.json``)
for the protocol's rule (``aso.DEFAULT``, ``"minmax"``) and ``greedy.npz`` (order, d, seconds)
next to it.

``--all-train`` uses every ``train/good`` image instead of the support rows, as in the ASO
paper. It is a diagnostic only, never used for banks; its output goes to ``seed{n}-all-train``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from argus.data import splits, verify
from argus.features.cache import FeatureCache
from argus.memory.aso import DEFAULT, NORMALISATIONS, aso
from argus.memory.greedy_coreset import greedy_coreset
from argus.utils import config


def support_images(dataset: str, category: str, seed: int, all_train: bool, data_dir: Path):
    """(image_ids, paths): the C1 support rows, or every train/good image with --all-train."""
    if all_train:
        recs = splits.list_images(dataset, category, data_dir)
        recs = [r for r in recs if "/train/good/" in r.path]
        return [r.image_id for r in recs], [r.path for r in recs]
    path = splits.manifest_path(config.artifacts_dir(), dataset, category, seed)
    rows = [r for r in splits.read_manifest(path) if r["role"] == "support"]
    return [r["image_id"] for r in rows], [r["path"] for r in rows]


def run(dataset, category, seed, cache, args, data_dir) -> dict:
    ids, paths = support_images(dataset, category, seed, args.all_train, data_dir)
    feats = cache.get_features(ids, paths)
    support = feats.reshape(-1, feats.shape[-1])
    n = len(support)
    k10 = int(0.1 * n)
    c = greedy_coreset(support, k10, seed, device=args.device)
    results = {norm: aso(c.d, n, normalisation=norm) for norm in NORMALISATIONS}
    out = args.out / dataset / category / f"seed{seed}{'-all-train' if args.all_train else ''}"
    results[DEFAULT].save_curve(out / "curve.csv")
    np.savez(out / "greedy.npz", order=c.order, d=c.d, seconds=c.seconds)
    return {
        "run": f"{category} {seed}{' all-train' if args.all_train else ''}",
        "images": len(ids),
        "n": n,
        "k10": k10,
        "d2": float(c.d[1]) if k10 > 1 else float("nan"),
        "d10": float(c.d[-1]),
        "ks": {norm: r.k for norm, r in results.items()},
        "seconds": float(c.seconds[-1]),
        "device": c.info["device"],
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", required=True, choices=["mvtec_ad", "isp_ad"])
    p.add_argument("--category", nargs="+", required=True)
    p.add_argument("--seed", nargs="+", type=int, default=[20260801])
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=config.artifacts_dir() / "aso")
    p.add_argument("--all-train", action="store_true", help="every train/good image (diagnostic)")
    args = p.parse_args(argv)
    data_dir = config.data_dir()
    preset = verify.load_config(args.dataset)["preprocess"]
    cache = FeatureCache(preset, data_dir=data_dir, device=args.device)

    norms = " ".join(f"{n + ' k*/k10':>14s}" for n in NORMALISATIONS)
    print(
        f"{'run':24s} {'images':>6s} {'N':>8s} {'k10':>6s} {'d(2)':>7s} {'d10%':>7s} {norms}"
        f" {'k*/N (' + DEFAULT + ')':>13s} {'greedy s':>8s}  device"
    )
    for category in args.category:
        for seed in args.seed:
            r = run(args.dataset, category, seed, cache, args, data_dir)
            ks = " ".join(f"{r['ks'][n] / r['k10']:>14.3f}" for n in NORMALISATIONS)
            print(
                f"{r['run']:24s} {r['images']:>6d} {r['n']:>8d} {r['k10']:>6d} {r['d2']:>7.4f} "
                f"{r['d10']:>7.4f} {ks} {r['ks'][DEFAULT] / r['n']:>13.2%} {r['seconds']:>8.1f}"
                f"  {r['device']}",
                flush=True,
            )
            print(f"    k*: {r['ks']}", flush=True)


if __name__ == "__main__":
    main()
