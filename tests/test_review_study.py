"""argus review-study (A4.2): band outcomes on evaluation rows, behind the review-zone lock."""

import math

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from argus.calibration.review_zone import band_outcome, fit_review_zone, read_calib_scores
from argus.cli import main
from argus.evaluation import review_study as RS
from argus.evaluation.fake_scores import write_fake_run
from argus.evaluation.operating_point import wilson_interval
from argus.evaluation.report import calibrate

SETTINGS = ("m100", "m10", "m1", "aso")
SEEDS = (20260801, 20260802, 20260803)
CATS = ("LSM_2", "ASM")
ALPHAS, RATIOS, DELTA = [0.1, 0.05, 0.02], [1.0, 1.5, 2.0, 3.0], 0.05


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    """Two ISP-like modalities x 4 settings x 3 seeds, with C4 thresholds and review zones."""
    root = tmp_path_factory.mktemp("rs")
    for cat in CATS:
        for s in SETTINGS:
            for seed in SEEDS:
                run = write_fake_run(root, dataset="isp_ad", category=cat, setting=s, seed=seed,
                                     n_support=4, n_calib=150, n_eval_normal=40, n_test_good=0,
                                     n_test_defect=20, defect_shift=1.5, input_size=(8, 8),
                                     defect_types=("points", "area"))  # fmt: skip
                for a in ALPHAS:
                    calibrate(run, a, DELTA)
        assert main(["review-zone", "--dataset", "isp_ad", "--category", cat,
                     "--artifacts", str(root)]) == 0  # fmt: skip
    return root


@pytest.fixture(scope="module")
def built(art):
    RS.build_review_study(art, "isp_ad", list(CATS), ALPHAS, RATIOS, DELTA)
    out = art / "results/review_zone/isp_ad"
    return {a: (pd.read_csv(out / f"review_zone_alpha{a:g}_seeds.csv"),
                pd.read_csv(out / f"review_zone_alpha{a:g}.csv")) for a in ALPHAS}  # fmt: skip


def run_dir(art, cat="LSM_2", s="m10", seed=20260801):
    return art / "scores/isp_ad" / cat / s / f"seed{seed}"


def test_lock_comes_before_any_row(art, monkeypatch):
    reads = []
    monkeypatch.setattr(pq, "read_table", lambda *a, **k: reads.append(a) or 1 / 0)

    def refuse(*a, **k):
        raise RuntimeError("locked")

    monkeypatch.setattr(RS, "load_review_zone", refuse)
    with pytest.raises(RuntimeError, match="locked"):
        RS.evaluate_run(run_dir(art), ALPHAS, RATIOS, DELTA)
    assert reads == []


def test_calib_rows_are_never_used(art, tmp_path, monkeypatch):
    run = run_dir(art)
    zones = {(a, r): fit_review_zone(read_calib_scores(run), a, r, DELTA) for a in ALPHAS
             for r in RATIOS}  # fmt: skip
    monkeypatch.setattr(RS, "load_review_zone", lambda run, a, r, d: zones[(a, r)])
    copy = tmp_path / "run"
    copy.mkdir()
    (copy / "run.json").write_text((run / "run.json").read_text())
    t = pq.read_table(run / "scores.parquet")
    pq.write_table(t, copy / "scores.parquet")
    before = pd.DataFrame(RS.evaluate_run(copy, ALPHAS, RATIOS, DELTA))
    roles = t.column("role").to_pylist()
    scores = [1e6 if r == "calib" else s for r, s in zip(roles, t.column("score").to_pylist(),
                                                          strict=True)]  # fmt: skip
    col = pa.array(scores, pa.float32())
    pq.write_table(t.set_column(t.schema.get_field_index("score"), "score", col),
                   copy / "scores.parquet")  # fmt: skip
    after = pd.DataFrame(RS.evaluate_run(copy, ALPHAS, RATIOS, DELTA))
    pd.testing.assert_frame_equal(before, after)
    assert (before.n_normal == 40).all() and (before.n_defect == 20).all()  # no calib row counted


def test_ratio_one_reviews_nothing(built):
    per, _ = built[0.1]
    one = per[per.ratio == 1]
    assert one.empty_band.all() and (one.normals_reviewed == 0).all()
    assert (one.defects_reviewed == 0).all()
    assert (one.fp_left == one.fp).all() and (one.fn_left == one.fn).all()
    assert (one.not_accepted == one.fp).all()


def test_rows_match_band_outcome(art, built):
    per, _ = built[0.05]
    run = run_dir(art, "ASM", "aso", 20260802)
    df = pq.read_table(run / "scores.parquet").to_pandas()
    ev = df[(df.role != "calib") & ((df.label == 0) | (df.role == "test"))]
    from argus.calibration.review_zone import load_review_zone

    z = load_review_zone(run, 0.05, 2.0, DELTA)
    o = band_outcome(ev.score, ev.label, z)
    r = per[(per.category == "ASM") & (per.setting == "aso") & (per.seed == 20260802)
            & (per.ratio == 2.0)].iloc[0]  # fmt: skip
    assert (r.fp_caught, r.fn_caught, r.fp_left, r.fn_left) == (o.fp_caught, o.fn_caught,
                                                                o.fp_left, o.fn_left)  # fmt: skip
    assert (r.normal_review_rate_ci_low, r.normal_review_rate_ci_high) == o.normal_review_rate_ci
    assert r.not_accepted == o.normals_reviewed + o.fp_left
    assert (r.not_accepted_rate_ci_low, r.not_accepted_rate_ci_high) == pytest.approx(
        wilson_interval(r.not_accepted, 40))  # fmt: skip
    # rates_from_counts gives the same rates as band_outcome from the same counts
    again = RS.rates_from_counts({k: int(r[k]) for k in (*RS.COUNTS, *RS.POINT_COUNTS)})
    for k in ("remaining_fpr", "normal_review_rate_ci_high", "misses_caught", "defect_share",
              "point_remaining_miss_rate_ci_low"):  # fmt: skip
        assert again[k] == pytest.approx(r[k], nan_ok=True)


def test_point_subset(art, built):
    per, _ = built[0.1]
    cat = per[per.category == "LSM_2"]
    assert (cat.point_n_defect == 10).all()  # half of the 20 defects are points
    run = run_dir(art, "LSM_2", "m1", 20260803)
    df = pq.read_table(run / "scores.parquet").to_pandas()
    keep = (df.role != "calib") & ((df.label == 0) | ((df.role == "test")
                                                       & (df.defect_type == "points")))  # fmt: skip
    from argus.calibration.review_zone import load_review_zone

    o = band_outcome(df[keep].score, df[keep].label, load_review_zone(run, 0.1, 3.0, DELTA))
    r = cat[(cat.setting == "m1") & (cat.seed == 20260803) & (cat.ratio == 3.0)].iloc[0]
    assert (r.point_fn, r.point_fn_caught, r.point_fn_left) == (o.fn, o.fn_caught, o.fn_left)
    assert r.point_remaining_miss_rate == pytest.approx(o.remaining_miss_rate)


def test_pooled_sums_and_wilson(built):
    per, _ = built[0.1]
    pooled = per[per.category == "pooled"]
    assert len(pooled) == 4 * 3 * 4 and (pooled.categories == 2).all()
    for _, p in pooled.iterrows():
        parts = per[(per.category != "pooled") & (per.setting == p.setting) & (per.seed == p.seed)
                    & (per.ratio == p.ratio)]  # fmt: skip
        for k in RS.COUNTS + RS.POINT_COUNTS:
            assert p[k] == parts[k].sum()
        assert (p.remaining_fpr_ci_low, p.remaining_fpr_ci_high) == pytest.approx(
            wilson_interval(int(p.fp_left), int(p.n_normal)))  # fmt: skip
        assert p.normal_review_rate == pytest.approx(p.normals_reviewed / p.n_normal)


def frame(**cols):
    """A hand-built per-seed frame for one category x 4 settings x 3 seeds at alpha 0.1, r 2."""
    base = {"remaining_fpr": 0.05, "remaining_fpr_ci_low": 0.02, "not_accepted_rate": 0.15,
            "not_accepted_rate_ci_low": 0.1, "misses_caught": 0.5, "normal_review_rate": 0.1,
            "remaining_miss_rate": 0.3}  # fmt: skip
    rows = []
    for s in SETTINGS:
        for i, seed in enumerate(SEEDS):
            r = {"dataset": "isp_ad", "category": "X", "setting": s, "seed": seed, "alpha": 0.1,
                 "ratio": 2.0, "empty_band": False, "n_normal": 100, "n_defect": 50}  # fmt: skip
            for m in (*RS.GROUP_RATES, *RS.PLAIN_RATES, *RS.ERROR_RATES):
                r[m] = base.get(m, 0.2)
                if m in RS.GROUP_RATES:
                    r[f"{m}_ci_low"], r[f"{m}_ci_high"] = base.get(f"{m}_ci_low", 0.1), 0.3
            for m, v in cols.items():
                if s in v:
                    r[m] = v[s][i]
            rows.append(r)
    return pd.DataFrame(rows)


def agg_row(df, setting="m100"):
    a = RS.aggregate(df)
    return a[a.setting == setting].iloc[0]


def test_error_rates_over_defined_seeds():
    r = agg_row(frame(misses_caught={"m100": [0.4, math.nan, 0.6]},
                      false_alarms_caught={"m100": [math.nan] * 3}))  # fmt: skip
    assert r.misses_caught == pytest.approx(0.5) and r.misses_caught_seeds == 2
    assert (r.misses_caught_min, r.misses_caught_max) == (0.4, 0.6)
    assert math.isnan(r.false_alarms_caught) and r.false_alarms_caught_seeds == 0
    assert "n/a (0 seeds)" in RS.to_markdown(RS.aggregate(frame(
        false_alarms_caught={"m100": [math.nan] * 3})), "t")  # fmt: skip


def test_guarantee_edges():
    r = agg_row(frame(remaining_fpr={"m100": [0.1] * 3}))  # mean exactly alpha
    assert r.g1_meets and not r.g1_clearly_breaks
    r = agg_row(frame(remaining_fpr={"m100": [0.11, 0.12, 0.13]},
                      remaining_fpr_ci_low={"m100": [0.101, 0.2, 0.2]}))  # fmt: skip
    assert not r.g1_meets and r.g1_clearly_breaks
    r = agg_row(
        frame(remaining_fpr={"m100": [0.11] * 3}, remaining_fpr_ci_low={"m100": [0.1, 0.2, 0.2]})
    )  # lowest bound = alpha
    assert not r.g1_meets and not r.g1_clearly_breaks
    r = agg_row(frame(not_accepted_rate={"m100": [0.2] * 3}))  # r * alpha = 0.2
    assert r.g2_meets and not r.g2_clearly_breaks
    r = agg_row(frame(not_accepted_rate={"m100": [0.3] * 3},
                      not_accepted_rate_ci_low={"m100": [0.21, 0.25, 0.3]}))  # fmt: skip
    assert not r.g2_meets and r.g2_clearly_breaks


def test_moves_edges():
    touch = frame(misses_caught={"m10": [0.6, 0.7, 0.8], "m100": [0.4, 0.5, 0.6]})
    e = RS.effects(touch)
    row = e[(e.setting == "m10") & (e.reference == "m100")].iloc[0]
    assert not row.misses_caught_moves and not row.moves
    apart = frame(misses_caught={"m10": [0.61, 0.7, 0.8], "m100": [0.4, 0.5, 0.6]})
    e = RS.effects(apart)
    row = e[(e.setting == "m10") & (e.reference == "m100")].iloc[0]
    assert row.misses_caught_moves and row.moves
    assert row.delta_misses_caught == pytest.approx((0.21 + 0.2 + 0.2) / 3)
    assert [(s, r) for s, r in zip(e.setting, e.reference, strict=True)] == list(RS.COMPARISONS)
    nan = frame(misses_caught={"m10": [math.nan, 0.9, 0.9], "m100": [0.1, 0.1, 0.1]})
    assert not RS.effects(nan).misses_caught_moves.iloc[0]  # undefined seeds never move
    assert RS.effects(frame(ratio={s: [1.0] * 3 for s in SETTINGS})).empty  # r = 1 skipped


def test_prevalence_arithmetic():
    df = frame(normal_review_rate={"m100": [0.1] * 3}, defect_review_rate={"m100": [0.4] * 3},
               fn_caught_rate={"m100": [0.2] * 3}, fp_caught_rate={"m100": [0.03] * 3},
               remaining_miss_rate={"m100": [0.25] * 3})  # fmt: skip
    r = RS.aggregate(df, prevalence=0.01)
    r = r[r.setting == "m100"].iloc[0]
    assert r.sent_to_review_per_1000 == pytest.approx(1000 * (0.99 * 0.1 + 0.01 * 0.4))  # 103
    assert r.defects_rescued_per_1000 == pytest.approx(2.0)
    assert r.false_alarms_avoided_per_1000 == pytest.approx(1000 * 0.99 * 0.03)
    assert r.defects_auto_accepted_per_1000 == pytest.approx(2.5)


def test_outputs_and_nan_policy(built):
    for _per, agg in built.values():
        assert len(agg) == 3 * 4 * 4 and set(agg.category) == {*CATS, "pooled"}
        assert (agg.seeds == 3).all()
        cols = [c for c in agg.columns if agg[c].isna().any()]
        for c in cols:  # NaN only in error rates with an undefined seed
            base = c.removesuffix("_min").removesuffix("_max")
            assert base in RS.ERROR_RATES, c
            assert (agg.loc[agg[c].isna(), f"{base}_seeds"] == 0).all(), c
    agg = built[0.1][1]
    assert list(agg[agg.category == "LSM_2"].setting[:4]) == ["m100"] * 4  # setting order
    assert list(agg[agg.category == "LSM_2"].ratio[:4]) == RATIOS


def test_markdown_snapshot(art, built):
    md = (art / "results/review_zone/isp_ad/review_zone_alpha0.1.md").read_text()
    assert "#### isp_ad / LSM_2, FPR target 0.1" in md and "#### isp_ad / pooled" in md
    assert ("| Setting | r | Normals reviewed | Defects reviewed | Misses caught (seeds) | False "
            "alarms caught (seeds) | Point misses caught (seeds) | Remaining FPR | Remaining miss "
            "rate | G1 | G2 |") in md  # fmt: skip
    assert "| m100 | 1 | 0.000<br>CI 0.000–" in md
    assert "r = 2 is the demo's band" in md
    eff = (art / "results/review_zone/isp_ad/review_zone_effects_alpha0.1.md").read_text()
    assert "| Row | r | Comparison | Δ Misses caught |" in eff


def test_missing_band_file_and_cli(art, capsys):
    argv = ["review-study", "--dataset", "isp_ad", "--artifacts", str(art)]
    assert main([*argv, "--category", *CATS, "--alpha", "0.1"]) == 0
    assert "isp_ad / pooled, FPR target 0.1" in capsys.readouterr().out
    f = run_dir(art) / "thresholds/review_alpha0.1_delta0.05_r1.5.json"
    keep = f.read_text()
    f.unlink()
    try:
        assert main([*argv, "--category", *CATS, "--alpha", "0.1"]) == 1
        assert "run `argus review-zone`" in capsys.readouterr().err
    finally:
        f.write_text(keep)
    assert np.isfinite(pd.read_csv(art / "results/review_zone/isp_ad/review_zone_alpha0.1.csv")
                       .remaining_fpr).all()  # fmt: skip
