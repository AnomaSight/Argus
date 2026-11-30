"""The ``argus`` command. Each task adds its own subcommand; A1.2 adds ``splits``; P1.5 adds
``fake-scores``; P2.3 adds ``check-scores``; P2.2 adds ``report``; A1.4 adds ``features``;
A2.3 adds ``banks``; A2.6 adds ``run``; A2.7 adds ``baseline-report``; A3.1 adds
``run-summary``; A4.1 adds ``review-zone``; A3.2 adds ``deng-report``; A3.3 adds
``check-nesting``; A3.4 adds ``sweep-summary``;
A4.2 adds ``review-study``.

argus splits --dataset {mvtec_ad,isp_ad} [--category NAME ...] [--seeds N ...]
             [--data-dir DIR] [--out-dir DIR] [--force] [--check]
argus features --dataset {mvtec_ad,isp_ad} [--category NAME ...] [--seeds N ...]
               [--device auto] [--batch-size N] [--check N]
argus banks --dataset {mvtec_ad,isp_ad} [--category NAME ...] [--seed N ...]
            [--device auto] [--force] [--artifacts DIR]
argus run EXPERIMENT --dataset {mvtec_ad,isp_ad} [--category NAME ...] [--seeds N ...]
          [--settings ...] [--stages ...] [--device D] [--force] [--dry-run] [--scores-dir DIR]
argus baseline-report --dataset mvtec_ad [--category NAME ...] [--artifacts DIR]
argus run-summary --dataset {mvtec_ad,isp_ad} [--category NAME ...] [--scores-dir DIR] [--out MD]
argus review-zone --dataset D --category C [--alpha A ...] [--ratio R ...] [--delta D]
                  [--artifacts DIR]
argus deng-report --dataset isp_ad [--category MODALITY ...] [--artifacts DIR]
argus check-nesting --dataset D [--category NAME ...] [--scores-dir DIR] [--out MD]
argus sweep-summary --dataset D [--category NAME ...] [--alpha A ...] [--artifacts DIR]
argus review-study --dataset D [--category NAME ...] [--alpha A ...] [--ratio R ...]
                   [--artifacts DIR] [--prevalence P]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
from pathlib import Path

from argus.data import splits, verify
from argus.utils import config

BASELINE_EXPERIMENT = config.REPO_ROOT / "configs" / "experiments" / "baseline.yaml"


def _show(path: Path) -> str:
    """Relative to the current directory when inside it, else absolute."""
    try:
        rel = os.path.relpath(path)
    except ValueError:
        return str(path)
    return str(Path(path).resolve()) if rel.startswith("..") else rel


def _counts(rows) -> str:
    return " ".join(f"{role}={n}" for role, n in splits.role_counts(rows).items())


def _diff_summary(old_rows, new_rows) -> str:
    old = {r["image_id"]: r["role"] for r in old_rows}
    new = {r["image_id"]: r["role"] for r in new_rows}
    moved = sum(1 for k in old.keys() | new.keys() if old.get(k) != new.get(k))
    return f"existing: {_counts(old_rows)}; new: {_counts(new_rows)}; {moved} ids change role"


def _targets(args, cfg):
    cats = args.category or list(cfg["categories"])
    unknown = [c for c in cats if c not in cfg["categories"]]
    if unknown:
        raise SystemExit(
            f"error: not a category in the {args.dataset} config: {', '.join(unknown)}"
        )
    seeds = args.seeds or list(cfg["seeds"])
    for s in seeds:
        if s not in cfg["seeds"]:
            print(
                f"warning: seed {s} is not one of the config's seeds {cfg['seeds']}",
                file=sys.stderr,
            )
    return cats, seeds


def _write(args, cfg, data_dir: Path, out_dir: Path) -> int:
    cats, seeds = _targets(args, cfg)
    tally = {"written": 0, "unchanged": 0, "refused": 0, "failed": 0}
    for cat in cats:
        for seed in seeds:
            path = splits.manifest_file(out_dir, args.dataset, cat, seed)
            try:
                rows = splits.make_split(
                    args.dataset, cat, seed, data_dir=data_dir, config_path=args.config
                )
            except (splits.SplitError, OSError, ValueError) as e:
                print(f"FAIL {args.dataset}/{cat} seed{seed}: {e}", file=sys.stderr)
                tally["failed"] += 1
                continue
            content = splits.manifest_bytes(rows)
            digest = hashlib.sha256(content).hexdigest()[:12]
            if path.is_file() and path.read_bytes() == content:
                status = "unchanged"
            elif path.is_file() and not args.force:
                old = splits.read_manifest(path)
                print(
                    f"REFUSED {_show(path)}: exists with different content "
                    f"({_diff_summary(old, rows)}). Re-splitting invalidates thresholds fitted "
                    "on the old file; pass --force only if you mean it.",
                    file=sys.stderr,
                )
                tally["refused"] += 1
                continue
            else:
                status = "overwritten (--force)" if path.is_file() else "written"
                splits.write_manifest(rows, path)
            tally["unchanged" if status == "unchanged" else "written"] += 1
            print(f"{_show(path)}  {_counts(rows)}  sha256={digest}  {status}")
    print(", ".join(f"{n} {k}" for k, n in tally.items()))
    return 1 if tally["refused"] or tally["failed"] else 0


def _check(args, cfg, data_dir: Path, out_dir: Path) -> int:
    cats, seeds = _targets(args, cfg)
    n_bad = 0
    for cat in cats:
        loaded = {}
        for seed in seeds:
            path = splits.manifest_file(out_dir, args.dataset, cat, seed)
            if not path.is_file():
                print(f"FAIL {_show(path)}: missing")
                n_bad += 1
                continue
            rows = splits.read_manifest(path)
            errors = splits.check_manifest(
                rows, dataset=args.dataset, category=cat, data_dir=data_dir, config_path=args.config
            )
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
            print(
                f"{_show(path)}  {_counts(rows)}  sha256={digest}  {'ok' if not errors else 'FAIL'}"
            )
            for e in errors:
                print(f"  FAIL {e}")
            n_bad += bool(errors)
            loaded[seed] = rows
        # Cross-seed: identical test rows (rule 4), different draws (rule 5).
        items = list(loaded.items())
        for i, (s1, r1) in enumerate(items):
            for s2, r2 in items[i + 1 :]:
                t1 = [r for r in r1 if r["role"] == "test"]
                t2 = [r for r in r2 if r["role"] == "test"]
                if t1 != t2:
                    print(f"  FAIL {args.dataset}/{cat}: test rows differ, seed{s1} vs seed{s2}")
                    n_bad += 1
                d1 = [(r["image_id"], r["role"]) for r in r1 if r["role"] != "test"]
                d2 = [(r["image_id"], r["role"]) for r in r2 if r["role"] != "test"]
                if d1 == d2:
                    print(f"  FAIL {args.dataset}/{cat}: seed{s1} and seed{s2} draw the same split")
                    n_bad += 1
    print("all manifests valid" if not n_bad else f"{n_bad} problem(s) found")
    return 1 if n_bad else 0


def cmd_splits(args) -> int:
    cfg = verify.load_config(args.dataset, args.config)
    data_dir = args.data_dir or config.data_dir()
    out_dir = args.out_dir or config.artifacts_dir() / "splits"
    if args.check:
        return _check(args, cfg, data_dir, out_dir)
    return _write(args, cfg, data_dir, out_dir)


def cmd_fake_scores(args) -> int:
    from argus.evaluation.fake_scores import write_fake_run

    artifacts = args.artifacts or config.artifacts_dir()
    for seed in args.seeds:
        for setting in args.settings:
            kw = dict(dataset=args.dataset, category=args.category, setting=setting, seed=seed)
            print(_show(write_fake_run(artifacts, **kw)))
    return 0


def cmd_check_scores(args) -> int:
    from argus.evaluation.schema_check import check_run

    failed = False
    for folder in args.folders:
        problems = check_run(folder)
        failed |= bool(problems)
        print(f"{'FAIL' if problems else 'ok  '} {_show(folder)}")
        for p in problems:
            print(f"     {p}")
    return 1 if failed else 0


def cmd_report(args) -> int:
    from argus.evaluation.report import build_report, load_targets

    targets, delta = load_targets()
    alphas = args.alpha or targets
    delta = args.delta or delta
    artifacts = args.artifacts or config.artifacts_dir()
    data_dir = None if args.skip_pixel else (args.data_dir or config.data_dir())
    for alpha in alphas:
        path = build_report(artifacts, args.dataset, args.category, alpha, delta, data_dir)
        print(_show(path) if path else f"alpha={alpha:g}: every run skipped, no table")
    return 0


def _feature_cache(preset: str, args, data_dir: Path):
    """The cache ``argus features`` fills; tests replace this to inject an extractor."""
    from argus.features.cache import FeatureCache  # torch is only needed for this command

    return FeatureCache(
        preset,
        data_dir=data_dir,
        features_dir=args.features_dir,
        device=args.device,
        batch_size=args.batch_size,
        workers=args.workers,
    )


def _manifest_union(args, cat: str, seeds, splits_dir: Path) -> dict[str, str] | None:
    """image_id -> path over every role of every seed's manifest; None if one is missing."""
    rows: dict[str, str] = {}
    for seed in seeds:
        path = splits.manifest_file(splits_dir, args.dataset, cat, seed)
        if not path.is_file():
            print(f"FAIL {_show(path)}: missing; run `make splits` first", file=sys.stderr)
            return None
        for r in splits.read_manifest(path):
            rows.setdefault(r["image_id"], r["path"])
    return rows


def cmd_features(args) -> int:
    from argus.pipeline.stages import fill_features  # torch: lazily

    cfg = verify.load_config(args.dataset, args.config)
    cats, seeds = _targets(args, cfg)
    data_dir = args.data_dir or config.data_dir()
    splits_dir = args.splits_dir or config.artifacts_dir() / "splits"
    cache = _feature_cache(cfg["preprocess"], args, data_dir)
    print(f"feature cache: {_show(cache.root)}")
    total = {"images": 0, "computed": 0, "seconds": 0.0}
    failed = 0
    for cat in cats:
        rows = _manifest_union(args, cat, seeds, splits_dir)
        if rows is None:
            failed += 1
            continue
        ids = sorted(rows)
        filled = fill_features(cache, rows)
        computed, el = filled["computed"], filled["seconds"]
        rate = f", {computed / el:.1f} images/s" if computed else ""
        print(
            f"{args.dataset}/{cat}: {len(ids)} unique images, hits {len(ids) - computed}, "
            f"computed {computed}, {el:.1f} s{rate}"
        )
        total["images"] += len(ids)
        total["computed"] += computed
        total["seconds"] += el
        if args.check:
            sample = random.Random(0).sample(ids, min(args.check, len(ids)))
            r = cache.check(sample, [rows[i] for i in sample])
            print(
                f"  check {r['images']} images: {r['exact']} bit-identical, max difference "
                f"{r['max_abs']:.2e} ({r['max_steps']:.1f} float16 steps), "
                f"{'ok' if r['ok'] else 'FAIL'}: within one float16 step "
                f"+ {r['max_excess']:.1e}"
            )
            failed += not r["ok"]
    st = cache.stats()
    print(
        f"total: {total['images']} unique images, computed {total['computed']} in "
        f"{total['seconds']:.1f} s; folder {st['files']} files, {st['size_bytes'] / 1e9:.2f} GB"
    )
    return 1 if failed else 0


def cmd_banks(args) -> int:
    from argus.pipeline.stages import BanksStage, RunSpec, banks_lines  # torch: lazily

    cfg = verify.load_config(args.dataset, args.config)
    cats, seeds = _targets(args, cfg)
    data_dir = args.data_dir or config.data_dir()
    artifacts = args.artifacts or config.artifacts_dir()
    cache = _feature_cache(cfg["preprocess"], args, data_dir)
    print(f"feature cache: {_show(cache.root)}; banks: {_show(artifacts / 'banks')}")
    stage, failed = BanksStage(), 0
    stage_cfg = {**cfg, "banks": {"device": args.device}}
    for cat in cats:
        for seed in seeds:
            spec = RunSpec(
                dataset=args.dataset, category=cat, seed=seed, cfg=stage_cfg,
                artifacts=artifacts, scores_root=artifacts / "scores", data_dir=data_dir,
                cache=cache, manifest=splits.manifest_path(artifacts, args.dataset, cat, seed),
                dataset_config=args.config,
            )  # fmt: skip
            if not spec.manifest.is_file():
                print(f"FAIL {spec.name}: no manifest {_show(spec.manifest)}; run `make splits` "
                      "first", file=sys.stderr)  # fmt: skip
                failed += 1
                continue
            if not args.force and stage.plan(spec).done:
                print(f"{spec.name}: all four banks exist with matching hashes; skipped")
                continue
            try:
                detail = stage.run(spec, force=args.force)
            except FileExistsError as e:
                print(f"FAIL {spec.name}: {e}", file=sys.stderr)
                failed += 1
                continue
            print("\n".join(banks_lines(spec, detail)))
    return 1 if failed else 0


def cmd_run(args) -> int:
    from argus.pipeline import runner  # torch: lazily

    # --device applies everywhere: features, scoring and the greedy coreset (banks.device).
    overrides = {"device": args.device, "banks": {"device": args.device}} if args.device else {}
    try:
        cfg = config.load_run_config(args.experiment, args.dataset, overrides,
                                     dataset_config=args.config)  # fmt: skip
        if args.seeds:
            runner.check_seeds(cfg, args.seeds)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    data_dir = args.data_dir or config.data_dir()
    cache_args = argparse.Namespace(
        features_dir=args.features_dir, device=cfg["device"],
        batch_size=cfg["features"]["batch_size"], workers=cfg["features"]["workers"],
    )  # fmt: skip
    cache = _feature_cache(cfg["preprocess"], cache_args, data_dir)
    try:
        results = runner.run(
            args.experiment, args.dataset, args.category, args.seeds, stages=args.stages,
            settings=args.settings, force=args.force, dry_run=args.dry_run,
            overrides=overrides, artifacts=args.artifacts, data_dir=data_dir,
            scores_dir=args.scores_dir, cache=cache, dataset_config=args.config,
        )  # fmt: skip
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    failed = [r for r in results if r.status == "failed"]
    counts = {k: sum(r.status == k for r in results) for k in ("ran", "done", "planned", "failed")}
    print(f"{len(results)} stage(s): " + ", ".join(f"{n} {k}" for k, n in counts.items() if n))
    return 1 if failed else 0


def cmd_run_summary(args) -> int:
    from argus.pipeline.summary import run_summary, to_markdown

    scores = args.scores_dir or config.artifacts_dir() / "scores"
    try:
        df = run_summary(scores, args.dataset, args.category)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    text = to_markdown(df, f"Run summary: {args.dataset}")
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(_show(args.out))
    return 0


def cmd_baseline_report(args) -> int:
    from argus.evaluation.baseline import build_baseline_report

    cfg = config.load_run_config(args.experiment, args.dataset, dataset_config=args.config)
    cats = args.category or list(cfg["categories"])
    artifacts = args.artifacts or config.artifacts_dir()
    data_dir = args.data_dir or config.data_dir()
    try:
        path = build_baseline_report(artifacts, cats, data_dir, root=cfg["outputs"]["root"])
    except (FileNotFoundError, ValueError) as e:  # SchemaError is a ValueError
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(path.read_text())
    print(_show(path))
    return 0


def cmd_stress_report(args) -> int:
    from argus.evaluation.report import load_targets
    from argus.stress.analysis import build_stress_report

    targets, delta = load_targets()
    artifacts = args.artifacts or config.artifacts_dir()
    for alpha in args.alpha or targets:
        path = build_stress_report(
            artifacts, args.dataset, args.category, alpha, args.delta or delta
        )
        print(_show(path) if path else f"alpha={alpha:g}: no clean thresholds, no table")
    return 0


def cmd_stress_run(args) -> int:
    from argus.stress.perturbations import PERTURBATIONS
    from argus.stress.scoring import stress_one

    artifacts = args.artifacts or config.artifacts_dir()
    data_dir = args.data_dir or config.data_dir()
    runs = sorted((artifacts / "scores" / args.dataset).glob("*/*/seed*/run.json"))
    runs = [
        r.parent
        for r in runs
        if (not args.category or r.parts[-4] in args.category)
        and (not args.settings or r.parts[-3] in args.settings)
        and (not args.seeds or r.parts[-2] in {f"seed{s}" for s in args.seeds})
    ]
    if not runs:
        print(f"no clean runs for {args.dataset} under {artifacts / 'scores'}", file=sys.stderr)
        return 1
    for run in runs:
        stress_one(
            run,
            artifacts=artifacts,
            data_dir=data_dir,
            perturbations=args.perturbations or PERTURBATIONS,
            device=args.device,
            batch_size=args.batch_size,
            force=args.force,
        )
    return 0


def cmd_spatial_lift(args) -> int:
    from argus.evaluation.report import load_targets
    from argus.evaluation.spatial_lift import build_lift_table

    targets, delta = load_targets()
    artifacts = args.artifacts or config.artifacts_dir()
    for alpha in args.alpha or targets[:1]:
        path = build_lift_table(
            artifacts, args.dataset, args.category, alpha, args.delta or delta,
            args.data_dir or config.data_dir(),
        )  # fmt: skip
        print(_show(path))
    return 0


def cmd_review_zone(args) -> int:
    from argus.calibration import review_zone as rz
    from argus.calibration.tolerance import CalibrationSizeError
    from argus.evaluation.report import find_runs, load_targets
    from argus.evaluation.schema_check import assert_valid

    targets, delta = load_targets()
    alphas, delta = args.alpha or targets, args.delta or delta
    ratios = args.ratio or rz.load_review_config()[0]
    artifacts = args.artifacts or config.artifacts_dir()
    runs = find_runs(artifacts, args.dataset, args.category)
    if not runs:
        print(f"error: no runs under {artifacts / 'scores' / args.dataset / args.category}",
              file=sys.stderr)  # fmt: skip
        return 1
    skipped: dict[float, list] = {}
    n = 0
    for run in runs:
        assert_valid(run)
        calib = rz.read_calib_scores(run)  # calib rows only; no score is printed
        for alpha in alphas:
            for ratio in ratios:
                try:
                    zone = rz.fit_review_zone(calib, alpha, ratio, delta)
                except CalibrationSizeError as e:
                    skipped.setdefault(alpha, []).append(e)
                    break
                rz.save_review_zone(zone, run)
                n += 1
                print(f"{run.parent.name} {run.name} alpha {alpha:g} r {ratio:g}: rank "
                      f"{zone.rank}, rank_low {zone.rank_low}, "
                      f"empty band: {'yes' if zone.empty else 'no'}")  # fmt: skip
    for alpha, errs in skipped.items():
        print(f"warning: alpha={alpha:g}: skipped {len(errs)} of {len(runs)} runs: {errs[0]}",
              file=sys.stderr)  # fmt: skip
    print(f"{n} review-zone file(s) written under {len(runs)} run(s)")
    return 0


def cmd_deng_report(args) -> int:
    from argus.evaluation.reproduction import build_deng_report

    artifacts = args.artifacts or config.artifacts_dir()
    try:
        path = build_deng_report(artifacts, args.category)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(path.with_suffix(".md").read_text())
    print(_show(path))
    return 0


def cmd_check_nesting(args) -> int:
    from argus.pipeline.nesting import NestingError, check_nesting, to_markdown

    scores = args.scores_dir or config.artifacts_dir() / "scores"
    try:
        chains = check_nesting(scores, args.dataset, args.category)
    except (FileNotFoundError, NestingError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    text = to_markdown(chains, f"Nesting check: {args.dataset}")
    print(text)
    for c in chains:
        for p in c["pairs"]:
            if p["violations"]:
                print(f"FAIL {c['category']} seed {c['seed']}: {p['pair']}: {p['violations']} "
                      f"image(s), e.g. {', '.join(p['violating_ids'])}")  # fmt: skip
    total = sum(c["violations"] for c in chains)
    print(f"{len(chains)} chains, {total} violations")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(_show(args.out))
    return 1 if total else 0


def cmd_sweep_summary(args) -> int:
    from argus.evaluation.report import load_targets
    from argus.evaluation.sweep import SweepError, build_sweep_summary, categories_with_tables

    artifacts = args.artifacts or config.artifacts_dir()
    targets, _ = load_targets()
    try:
        cats = args.category or categories_with_tables(
            artifacts, args.dataset, list(verify.load_config(args.dataset)["categories"])
        )
        for alpha in args.alpha or targets:
            paths = build_sweep_summary(artifacts, args.dataset, cats, alpha)
            if paths is None:
                print(f"alpha={alpha:g}: no per-category tables (skipped by report), no summary")
                continue
            for p in paths:
                print(p.with_suffix(".md").read_text())
                print(_show(p))
    except SweepError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_review_study(args) -> int:
    from argus.calibration.review_zone import load_review_config
    from argus.evaluation.report import load_targets
    from argus.evaluation.review_study import ReviewStudyError, build_review_study

    targets, delta = load_targets()
    artifacts = args.artifacts or config.artifacts_dir()
    cats = args.category or [
        c
        for c in verify.load_config(args.dataset)["categories"]
        if (artifacts / "scores" / args.dataset / c).is_dir()
    ]
    try:
        paths = build_review_study(
            artifacts, args.dataset, cats, args.alpha or targets,
            args.ratio or load_review_config()[0], delta, args.prevalence,
        )  # fmt: skip
    except ReviewStudyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for p in paths:
        print(p.with_name(p.name.removesuffix(".csv") + ".md").read_text())
        print(_show(p))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="argus", description="Argus command line")
    sub = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")

    sp = sub.add_parser("splits", help="write or check the C1 split manifests (A1.2)")
    sp.add_argument("--dataset", required=True, choices=verify.DATASETS)
    sp.add_argument("--category", nargs="+", help="default: every category in the config")
    sp.add_argument("--seeds", nargs="+", type=int, help="default: the config's seeds")
    sp.add_argument("--data-dir", type=Path, help="default: $ARGUS_DATA_DIR, else <repo>/data")
    sp.add_argument(
        "--out-dir",
        type=Path,
        help="default: $ARGUS_ARTIFACTS_DIR/splits, else <repo>/artifacts/splits",
    )
    sp.add_argument("--config", type=Path, help="default: configs/datasets/<dataset>.yaml")
    sp.add_argument(
        "--force", action="store_true", help="overwrite manifests whose content changed"
    )
    sp.add_argument(
        "--check", action="store_true", help="validate existing manifests; write nothing"
    )
    sp.set_defaults(func=cmd_splits)

    fk = sub.add_parser(
        "fake-scores", help="write fake C1 split + C2 run folders for testing (P1.5)"
    )
    fk.add_argument("--artifacts", type=Path, help="default: $ARGUS_ARTIFACTS_DIR")
    fk.add_argument("--dataset", default="mvtec_ad")
    fk.add_argument("--category", default="hazelnut")
    fk.add_argument("--settings", nargs="+", default=["m100", "m10", "m1", "aso"])
    fk.add_argument("--seeds", nargs="+", type=int, default=[20260801, 20260802, 20260803])
    fk.set_defaults(func=cmd_fake_scores)

    ck = sub.add_parser("check-scores", help="check C2 run folders; exit 1 on any problem (P2.3)")
    ck.add_argument("folders", nargs="+", type=Path)
    ck.set_defaults(func=cmd_check_scores)

    rp = sub.add_parser("report", help="calibrate runs and write the results tables (P2.2)")
    rp.add_argument("--dataset", required=True)
    rp.add_argument("--category", required=True)
    rp.add_argument(
        "--alpha", nargs="+", type=float, help="default: configs/experiments/fpr_targets.yaml"
    )
    rp.add_argument("--delta", type=float, help="default: from fpr_targets.yaml (0.05)")
    rp.add_argument("--artifacts", type=Path, help="default: $ARGUS_ARTIFACTS_DIR")
    rp.add_argument(
        "--data-dir", type=Path, help="masks for pixel metrics; default $ARGUS_DATA_DIR"
    )
    rp.add_argument("--skip-pixel", action="store_true", help="leave pixel AUROC and PRO empty")
    rp.set_defaults(func=cmd_report)

    st = sub.add_parser("stress-report", help="FPR and recall at the clean tau under drift (P4.1)")
    st.add_argument("--dataset", required=True)
    st.add_argument("--category", required=True)
    st.add_argument(
        "--alpha", nargs="+", type=float, help="default: configs/experiments/fpr_targets.yaml"
    )
    st.add_argument("--delta", type=float, help="default: from fpr_targets.yaml (0.05)")
    st.add_argument("--artifacts", type=Path, help="default: $ARGUS_ARTIFACTS_DIR")
    st.set_defaults(func=cmd_stress_report)

    sr = sub.add_parser(
        "stress-run", help="score perturbed eval images with the clean runs' banks (P3.4)"
    )
    sr.add_argument("--dataset", required=True, choices=verify.DATASETS)
    sr.add_argument("--category", nargs="+", help="default: every category with clean runs")
    sr.add_argument("--settings", nargs="+", help="default: every setting")
    sr.add_argument("--seeds", "--seed", dest="seeds", nargs="+", type=int)
    sr.add_argument(
        "--perturbations", nargs="+", choices=["brightness", "contrast", "blur", "jpeg"],
        help="default: all four",
    )  # fmt: skip
    sr.add_argument("--device", default="auto")
    sr.add_argument("--batch-size", type=int, default=16)
    sr.add_argument("--force", action="store_true", help="rescore folders that are done")
    sr.add_argument("--artifacts", type=Path, help="default: $ARGUS_ARTIFACTS_DIR")
    sr.add_argument("--data-dir", type=Path, help="default: $ARGUS_DATA_DIR, else <repo>/data")
    sr.set_defaults(func=cmd_stress_run)

    sl = sub.add_parser("spatial-lift", help="paired-minus-crossed heatmap test (P4.5)")
    sl.add_argument("--dataset", required=True)
    sl.add_argument("--category", required=True)
    sl.add_argument("--alpha", nargs="+", type=float, help="default: the first target (0.1)")
    sl.add_argument("--delta", type=float, help="default: from fpr_targets.yaml (0.05)")
    sl.add_argument("--artifacts", type=Path, help="default: $ARGUS_ARTIFACTS_DIR")
    sl.add_argument("--data-dir", type=Path, help="masks; default $ARGUS_DATA_DIR")
    sl.set_defaults(func=cmd_spatial_lift)

    fp = sub.add_parser("features", help="fill the per-image feature cache (A1.4)")
    fp.add_argument("--dataset", required=True, choices=verify.DATASETS)
    fp.add_argument("--category", nargs="+", help="default: every category in the config")
    fp.add_argument("--seeds", nargs="+", type=int, help="default: the config's seeds")
    fp.add_argument("--device", default="auto", help="auto, cuda, cuda:N, mps or cpu")
    fp.add_argument("--batch-size", type=int, help="default: 16 on CUDA/MPS, 4 on CPU")
    fp.add_argument(
        "--check",
        type=int,
        default=0,
        metavar="N",
        help="recompute N random cached images per category and compare (writes nothing)",
    )
    fp.add_argument("--workers", type=int, default=4, help="image-loading threads (0: serial)")
    fp.add_argument("--data-dir", type=Path, help="default: $ARGUS_DATA_DIR, else <repo>/data")
    fp.add_argument(
        "--features-dir",
        type=Path,
        help="default: $ARGUS_FEATURES_DIR, else $ARGUS_ARTIFACTS_DIR/features",
    )
    fp.add_argument(
        "--splits-dir", type=Path, help="default: $ARGUS_ARTIFACTS_DIR/splits (C1 manifests)"
    )
    fp.add_argument("--config", type=Path, help="default: configs/datasets/<dataset>.yaml")
    fp.set_defaults(func=cmd_features)

    bp = sub.add_parser("banks", help="build and save the four memory banks per seed (A2.3)")
    bp.add_argument("--dataset", required=True, choices=verify.DATASETS)
    bp.add_argument("--category", nargs="+", help="default: every category in the config")
    bp.add_argument(
        "--seed", "--seeds", dest="seeds", nargs="+", type=int, help="default: the config's seeds"
    )
    bp.add_argument(
        "--device",
        default="auto",
        help="features and greedy: auto, cuda, cuda:N, mps or cpu (on a Mac, cpu is faster "
        "for greedy)",
    )
    bp.add_argument("--force", action="store_true", help="rebuild and replace existing banks")
    bp.add_argument(
        "--artifacts", type=Path, help="manifests and banks; default: $ARGUS_ARTIFACTS_DIR"
    )
    bp.add_argument("--batch-size", type=int, help="feature extraction; default as `features`")
    bp.add_argument("--workers", type=int, default=4, help="image-loading threads (0: serial)")
    bp.add_argument("--data-dir", type=Path, help="default: $ARGUS_DATA_DIR, else <repo>/data")
    bp.add_argument(
        "--features-dir",
        type=Path,
        help="default: $ARGUS_FEATURES_DIR, else $ARGUS_ARTIFACTS_DIR/features",
    )
    bp.add_argument("--config", type=Path, help="default: configs/datasets/<dataset>.yaml")
    bp.set_defaults(func=cmd_banks)

    rn = sub.add_parser("run", help="features -> banks -> scores, skipping done stages (A2.6)")
    rn.add_argument("experiment", type=Path, help="e.g. configs/experiments/memory_sweep.yaml")
    rn.add_argument("--dataset", required=True, choices=verify.DATASETS)
    rn.add_argument("--category", nargs="+", help="default: every category in the config")
    rn.add_argument(
        "--seeds", "--seed", dest="seeds", nargs="+", type=int,
        help="real seed values (20260801 ...); default: the config's seeds",
    )  # fmt: skip
    rn.add_argument("--settings", nargs="+", help="default: the config's (m100 m10 m1 aso)")
    rn.add_argument("--stages", nargs="+", default=["features", "banks", "scores"],
                    help="any of features banks scores")  # fmt: skip
    rn.add_argument("--device", help="features, scoring and greedy (default: the config's, auto)")
    rn.add_argument("--force", action="store_true", help="re-run the selected stages")
    rn.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    rn.add_argument("--scores-dir", type=Path, help="default: $ARGUS_ARTIFACTS_DIR/scores")
    rn.add_argument("--artifacts", type=Path, help="default: $ARGUS_ARTIFACTS_DIR")
    rn.add_argument("--data-dir", type=Path, help="default: $ARGUS_DATA_DIR, else <repo>/data")
    rn.add_argument(
        "--features-dir", type=Path,
        help="default: $ARGUS_FEATURES_DIR, else $ARGUS_ARTIFACTS_DIR/features",
    )  # fmt: skip
    rn.add_argument("--config", type=Path, help="default: configs/datasets/<dataset>.yaml")
    rn.set_defaults(func=cmd_run)

    bl = sub.add_parser(
        "baseline-report",
        help="paper-comparison table from the full-train baseline runs (A2.7; protocol rule 6)",
    )
    bl.add_argument("--dataset", required=True, choices=["mvtec_ad"])
    bl.add_argument("--category", nargs="+", help="default: every category in the config")
    bl.add_argument("--experiment", type=Path, default=BASELINE_EXPERIMENT,
                    help="its outputs.root locates the runs (default: baseline.yaml)")  # fmt: skip
    bl.add_argument("--artifacts", type=Path, help="default: $ARGUS_ARTIFACTS_DIR")
    bl.add_argument("--data-dir", type=Path, help="masks; default $ARGUS_DATA_DIR")
    bl.add_argument("--config", type=Path, help="default: configs/datasets/<dataset>.yaml")
    bl.set_defaults(func=cmd_baseline_report)

    rs = sub.add_parser("run-summary", help="costs of every run, from run.json only (A3.1)")
    rs.add_argument("--dataset", required=True, choices=verify.DATASETS)
    rs.add_argument("--category", nargs="+", help="default: every category with runs")
    rs.add_argument("--scores-dir", type=Path, help="default: $ARGUS_ARTIFACTS_DIR/scores")
    rs.add_argument("--out", type=Path, help="also write the markdown table here")
    rs.set_defaults(func=cmd_run_summary)

    rz = sub.add_parser("review-zone", help="fit review bands on calib rows and save them (A4.1)")
    rz.add_argument("--dataset", required=True)
    rz.add_argument("--category", required=True)
    rz.add_argument(
        "--alpha", nargs="+", type=float, help="default: configs/experiments/fpr_targets.yaml"
    )
    rz.add_argument(
        "--ratio", nargs="+", type=float, help="default: configs/experiments/review_zone.yaml"
    )
    rz.add_argument("--delta", type=float, help="default: from fpr_targets.yaml (0.05)")
    rz.add_argument("--artifacts", type=Path, help="default: $ARGUS_ARTIFACTS_DIR")
    rz.set_defaults(func=cmd_review_zone)

    dg = sub.add_parser("deng-report", help="ISP-AD m100 against Deng's Table 2 PatchCore (A3.2)")
    dg.add_argument("--dataset", required=True, choices=["isp_ad"])
    dg.add_argument("--category", nargs="+", help="default: LSM_2 LSM_1 ASM")
    dg.add_argument("--artifacts", type=Path, help="default: $ARGUS_ARTIFACTS_DIR")
    dg.set_defaults(func=cmd_deng_report)

    nc = sub.add_parser(
        "check-nesting", help="smaller banks never score lower; exit 1 if so (A3.3)"
    )
    nc.add_argument("--dataset", required=True, choices=verify.DATASETS)
    nc.add_argument("--category", nargs="+", help="default: every category with runs")
    nc.add_argument("--scores-dir", type=Path, help="default: $ARGUS_ARTIFACTS_DIR/scores")
    nc.add_argument("--out", type=Path, help="also write the markdown table here")
    nc.set_defaults(func=cmd_check_nesting)

    sw = sub.add_parser(
        "sweep-summary", help="pooled rows and memory effects from report's tables (A3.4)"
    )
    sw.add_argument("--dataset", required=True, choices=verify.DATASETS)
    sw.add_argument("--category", nargs="+", help="default: every configured category with tables")
    sw.add_argument(
        "--alpha", nargs="+", type=float, help="default: configs/experiments/fpr_targets.yaml"
    )
    sw.add_argument("--artifacts", type=Path, help="default: $ARGUS_ARTIFACTS_DIR")
    sw.set_defaults(func=cmd_sweep_summary)

    rv = sub.add_parser(
        "review-study", help="errors caught against items reviewed, per band (A4.2)"
    )
    rv.add_argument("--dataset", required=True, choices=verify.DATASETS)
    rv.add_argument("--category", nargs="+", help="default: every configured category with runs")
    rv.add_argument(
        "--alpha", nargs="+", type=float, help="default: configs/experiments/fpr_targets.yaml"
    )
    rv.add_argument(
        "--ratio", nargs="+", type=float, help="default: configs/experiments/review_zone.yaml"
    )
    rv.add_argument("--artifacts", type=Path, help="default: $ARGUS_ARTIFACTS_DIR")
    rv.add_argument(
        "--prevalence", type=float, default=0.01, help="defect share for the per-1,000 view"
    )
    rv.set_defaults(func=cmd_review_study)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
