"""argus sweep-summary (A3.4): pooled rows and memory effects from report's per-seed tables."""

import math

import pandas as pd
import pyarrow.parquet as pq
import pytest

from argus.cli import main
from argus.evaluation import sweep as W
from argus.evaluation.fake_scores import write_fake_run
from argus.evaluation.operating_point import wilson_interval
from argus.evaluation.report import build_report

SETTINGS = ("m100", "m10", "m1", "aso")
SEEDS = (20260801, 20260802, 20260803)
CATS = {"LSM_2": dict(n_eval_normal=30, n_test_defect=12),
        "ASM": dict(n_eval_normal=20, n_test_defect=10)}  # fmt: skip


@pytest.fixture
def art(tmp_path):
    """Two ISP-like categories x 4 settings x 3 seeds, reported at alpha 0.1."""
    for cat, sizes in CATS.items():
        for s in SETTINGS:
            for seed in SEEDS:
                write_fake_run(tmp_path, dataset="isp_ad", category=cat, setting=s, seed=seed,
                               n_support=4, n_calib=60, n_test_good=0, defect_shift=1.5,
                               input_size=(8, 8), defect_types=("points", "area"),
                               **sizes)  # fmt: skip
        build_report(tmp_path, "isp_ad", cat, 0.1, 0.05)
    return tmp_path


def frame(**metrics):
    """A hand-built per-seed frame: metrics maps name -> {setting: [3 per-seed values]}."""
    base = {"fpr": 0.05, "fpr_ci_low": 0.02, "recall": 0.5, POINT: 0.4, "image_auroc": 0.9}
    rows = []
    for s in SETTINGS:
        for i, seed in enumerate(SEEDS):
            r = {"setting": s, "seed": seed}
            for m, v in base.items():
                r[m] = metrics.get(m, {}).get(s, [v] * 3)[i]
            rows.append(r)
    return pd.DataFrame(rows)


POINT = W.POINT


def by(table, setting, ref="m100", row="LSM_1"):
    t = pd.DataFrame(table)
    return t[(t.row == row) & (t.setting == setting) & (t.reference == ref)].iloc[0]


def test_pooled_counts_are_sums_with_wilson(art):
    W.build_sweep_summary(art, "isp_ad", list(CATS), 0.1)
    pooled = pd.read_csv(art / "results/isp_ad/memory_sweep_pooled_alpha0.1_seeds.csv")
    per = {c: pd.read_csv(art / f"results/isp_ad/{c}/memory_sweep_alpha0.1_seeds.csv")
           for c in CATS}  # fmt: skip
    assert len(pooled) == 12 and (pooled.categories == 2).all()
    for _, r in pooled.iterrows():
        rows = [p[(p.setting == r.setting) & (p.seed == r.seed)].iloc[0] for p in per.values()]
        fp = sum(round(x.fpr * x.n_normal) for x in rows)
        tp = sum(round(x.recall * x.n_defect) for x in rows)
        n_normal, n_defect = sum(x.n_normal for x in rows), sum(x.n_defect for x in rows)
        flagged, n_point = sum(x.flagged_point for x in rows), sum(x.n_point for x in rows)
        assert (r.n_normal, r.n_defect, r.n_point) == (50, 22, 11) == (n_normal, n_defect, n_point)
        assert (r.fp, r.tp, r.flagged_point) == (fp, tp, flagged)
        assert r.fpr == pytest.approx(fp / 50) and r.recall == pytest.approx(tp / 22)
        assert (r.fpr_ci_low, r.fpr_ci_high) == pytest.approx(wilson_interval(fp, 50))
        assert (r.recall_ci_low, r.recall_ci_high) == pytest.approx(wilson_interval(tp, 22))
        assert (r[f"{POINT}_ci_low"], r[f"{POINT}_ci_high"]) == pytest.approx(
            wilson_interval(flagged, 11))  # fmt: skip
        assert r.image_auroc == pytest.approx(sum(x.image_auroc for x in rows) / 2)  # macro
        assert r.bank_mb == pytest.approx(sum(x.bank_mb for x in rows) / 2)
    summ = pd.read_csv(art / "results/isp_ad/memory_sweep_pooled_alpha0.1.csv")
    assert list(summ.setting) == list(SETTINGS) and (summ.seeds == 3).all()
    m10 = pooled[pooled.setting == "m10"]
    assert summ.set_index("setting").loc["m10", "fpr_ci_low"] == m10.fpr_ci_low.min()
    md = (art / "results/isp_ad/memory_sweep_pooled_alpha0.1.md").read_text()
    assert "| Setting | FPR | Recall | Point recall | Image AUROC |" in md


def test_touching_ranges_do_not_move():
    touch = frame(recall={"m10": [0.5, 0.6, 0.7], "m100": [0.7, 0.8, 0.9]})
    assert not by(W.effects(touch, "LSM_1", 0.1), "m10").recall_moves
    apart = frame(recall={"m10": [0.5, 0.6, 0.69], "m100": [0.7, 0.8, 0.9]})
    r = by(W.effects(apart, "LSM_1", 0.1), "m10")
    assert r.recall_moves and r.delta_recall == pytest.approx((-0.2 - 0.2 - 0.21) / 3)
    assert (r.delta_recall_min, r.delta_recall_max) == pytest.approx((-0.21, -0.2))


def test_flat_auroc_edge():
    exact = frame(image_auroc={"m10": [0.89] * 3})  # delta = -0.01 exactly (in decimal)
    assert by(W.effects(exact, "LSM_1", 0.1), "m10").auroc_flat
    over = frame(image_auroc={"m10": [0.8899] * 3})
    assert not by(W.effects(over, "LSM_1", 0.1), "m10").auroc_flat


def test_hidden_cost():
    hidden = frame(recall={"m1": [0.2, 0.25, 0.3]}, image_auroc={"m1": [0.895] * 3})
    r = by(W.effects(hidden, "LSM_1", 0.1), "m1")
    assert r.auroc_flat and r.recall_moves and r.hidden_cost
    visible = frame(recall={"m1": [0.2, 0.25, 0.3]}, image_auroc={"m1": [0.85] * 3})
    r = by(W.effects(visible, "LSM_1", 0.1), "m1")
    assert r.recall_moves and not r.auroc_flat and not r.hidden_cost
    quiet = frame(image_auroc={"m1": [0.895] * 3})
    assert not by(W.effects(quiet, "LSM_1", 0.1), "m1").hidden_cost
    point_only = frame(**{POINT: {"m1": [0.1, 0.1, 0.1]}})
    r = by(W.effects(point_only, "LSM_1", 0.1), "m1")
    assert r.point_recall_moves and r.hidden_cost


def test_aso_against_m1_and_fpr_verdicts():
    df = frame(fpr={"aso": [0.12, 0.13, 0.14], "m1": [0.08, 0.09, 0.10]},
               fpr_ci_low={"aso": [0.105, 0.11, 0.12]})  # fmt: skip
    table = W.effects(df, "LSM_1", 0.1)
    assert [(r["setting"], r["reference"]) for r in table] == list(W.COMPARISONS)
    r = by(table, "aso", "m1")
    assert r.fpr_moves and r.delta_fpr == pytest.approx(0.04)
    assert not r.fpr_meets and r.fpr_clearly_breaks
    m1 = by(table, "m1")
    assert m1.fpr_meets and not m1.fpr_clearly_breaks
    # meets uses the mean FPR, clearly breaks the lowest per-seed lower bound
    edge = frame(fpr={"m10": [0.06, 0.08, 0.13]}, fpr_ci_low={"m10": [0.05, 0.2, 0.3]})
    r = by(W.effects(edge, "LSM_1", 0.1), "m10")
    assert r.fpr_meets and not r.fpr_clearly_breaks


def test_refusals(art):
    with pytest.raises(W.SweepError, match="no results folder"):
        W.build_sweep_summary(art, "isp_ad", [*CATS, "LSM_1"], 0.1)
    (art / "results/isp_ad/LSM_1").mkdir()  # a folder without this target's table
    with pytest.raises(W.SweepError, match="missing"):
        W.build_sweep_summary(art, "isp_ad", [*CATS, "LSM_1"], 0.1)
    (art / "results/isp_ad/LSM_1").rmdir()
    path = W.seeds_path(art, "isp_ad", "ASM", 0.1)
    df = pd.read_csv(path)
    df[df.seed != 20260803].to_csv(path, index=False)  # one category lacks a seed
    with pytest.raises(W.SweepError, match="sets differ"):
        W.build_sweep_summary(art, "isp_ad", list(CATS), 0.1)
    df[df.setting != "aso"].to_csv(path, index=False)  # ... or a setting
    with pytest.raises(W.SweepError, match="sets differ"):
        W.build_sweep_summary(art, "isp_ad", list(CATS), 0.1)
    bad = df.copy()
    bad.loc[0, "fpr"] += 0.001  # no longer an integer count of 20 normals
    bad.to_csv(path, index=False)
    with pytest.raises(W.SweepError, match="not an integer count"):
        W.build_sweep_summary(art, "isp_ad", list(CATS), 0.1)
    pd.concat([df, df.iloc[:1]]).to_csv(path, index=False)
    with pytest.raises(W.SweepError, match="more than one row"):
        W.build_sweep_summary(art, "isp_ad", list(CATS), 0.1)


def test_effects_markdown_snapshot():
    df = frame(recall={"m1": [0.2, 0.25, 0.3]}, image_auroc={"m1": [0.895] * 3})
    md = W.effects_markdown(pd.DataFrame(W.effects(df, "LSM_1", 0.1)), "t")
    assert md.splitlines()[2] == (
        "| Row | Comparison | Δ FPR | Δ Recall | Δ Point recall | Δ Image AUROC | AUROC flat | "
        "Moves | Hidden cost | FPR (meets / clearly breaks) |"
    )
    assert (
        "| LSM_1 | m1 vs m100 | +0.000 (+0.000 to +0.000) | -0.250 (-0.300 to -0.200) | "
        "+0.000 (+0.000 to +0.000) | -0.005 (-0.005 to -0.005) | yes | recall ↓ | **yes** | "
        "0.050, meets |"
    ) in md
    assert "| LSM_1 | m10 vs m100 |" in md and "| — | no |" in md


def test_mvtec_like_rows_without_points(tmp_path):
    for cat in ("hazelnut", "screw"):
        for s in SETTINGS:
            for seed in SEEDS:
                write_fake_run(tmp_path, category=cat, setting=s, seed=seed, n_support=4,
                               input_size=(8, 8))  # fmt: skip
        build_report(tmp_path, "mvtec_ad", cat, 0.1, 0.05)
    W.build_sweep_summary(tmp_path, "mvtec_ad", ["hazelnut", "screw"], 0.1)
    pooled = pd.read_csv(tmp_path / "results/mvtec_ad/memory_sweep_pooled_alpha0.1_seeds.csv")
    assert pooled[POINT].isna().all() and (pooled.n_normal == 262).all()
    eff = pd.read_csv(tmp_path / "results/mvtec_ad/memory_sweep_effects_alpha0.1.csv")
    assert not eff.point_recall_moves.any() and math.isnan(eff[f"delta_{POINT}"].iloc[0])
    md = (tmp_path / "results/mvtec_ad/memory_sweep_pooled_alpha0.1.md").read_text()
    assert "Point recall" not in md


def test_no_parquet_is_read(art, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a parquet file was read")

    monkeypatch.setattr(pq, "read_table", boom)
    monkeypatch.setattr(pq, "ParquetFile", boom)
    monkeypatch.setattr(pd, "read_parquet", boom)
    assert W.build_sweep_summary(art, "isp_ad", list(CATS), 0.1) is not None


def test_cli(art, capsys):
    argv = ["sweep-summary", "--dataset", "isp_ad", "--artifacts", str(art)]
    assert main([*argv, "--category", *CATS]) == 0
    out = capsys.readouterr().out
    assert "pooled over LSM_2, ASM, FPR target 0.1" in out and "memory effects" in out
    assert "alpha=0.05: no per-category tables" in out
    assert (art / "results/isp_ad/memory_sweep_effects_alpha0.1.md").exists()
    # default categories: the configured ones that have tables (LSM_2 and ASM here)
    assert main([*argv, "--alpha", "0.1"]) == 0
    assert main([*argv, "--alpha", "0.1", "--category", "LSM_1"]) == 1
    assert "no results folder" in capsys.readouterr().err
