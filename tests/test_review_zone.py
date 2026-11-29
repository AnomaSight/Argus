"""Review zone (A4.1): the band rule, its guarantees, band_outcome, files and CLI. Fake scores."""

import dataclasses
import json
import math

import numpy as np
import pandas as pd
import pytest

from app.schemas import ReviewBand, decide_verdict
from argus import cli
from argus.calibration import review_zone as rz
from argus.calibration.sample_size import wilks_rank
from argus.calibration.tolerance import CalibrationSizeError, fit_threshold, save_threshold
from argus.evaluation.operating_point import wilson_interval
from argus.pipeline import c2

RATIOS = (1, 1.5, 2, 3)

# Protocol "Review zone" rank table: (m, alpha) -> (tau's rank, rank_low for r = 1.5, 2, 3).
RANKS = {
    (100, 0.10): (96, (92, 87, 78)),
    (100, 0.05): (99, (98, 96, 92)),
    (150, 0.10): (142, (135, 129, 115)),
    (150, 0.05): (148, (145, 142, 135)),
    (150, 0.02): (150, (150, 149, 146)),
}


def calib(m=100, seed=0):
    return np.random.default_rng(seed).normal(2.0, 0.25, m)


def zone(lo, tau, hi):
    """A hand-made zone; only the edges matter to decide and band_outcome."""
    return rz.ReviewZone(lo, tau, hi, 0.05, 2.0, 0.05, 100, 99, 96, 0.96, 0.97)


# 1. r = 1 is the two-way rule


def test_ratio_one_is_the_two_way_rule():
    c = calib()
    z = rz.fit_review_zone(c, 0.05, 1)
    assert z.tau_low == z.tau == z.tau_high and z.empty
    assert z.rank == z.rank_low and z.achieved_confidence == z.achieved_confidence_low
    s = np.concatenate([np.random.default_rng(1).normal(2.0, 0.4, 1000), [z.tau] * 3])
    assert (z.decisions(s) == np.where(s > z.tau, "defect", "good")).all()
    assert z.decide(z.tau) == "good"


# 2. Ranks


@pytest.mark.parametrize("m,alpha", list(RANKS))
def test_ranks_match_the_protocol_table(m, alpha):
    c = calib(m, seed=m)
    srt = np.sort(c)
    tau_rank, lows = RANKS[(m, alpha)]
    for r, want_low in zip((1.5, 2, 3), lows, strict=True):
        z = rz.fit_review_zone(c, alpha, r)
        assert z.tau == fit_threshold(c, alpha).tau and z.rank == tau_rank
        assert z.rank_low == wilks_rank(m, r * alpha, 0.05)[0] == want_low
        assert z.tau_low == srt[z.rank_low - 1]
        assert z.achieved_confidence_low == wilks_rank(m, r * alpha, 0.05)[1]
        assert z.empty == (want_low == tau_rank)  # only 150 / 0.02 / r = 1.5
    assert rz.fit_review_zone(c, alpha, 1.5).empty == ((m, alpha) == (150, 0.02))


# 3. Monotone and mirrored


def test_monotone_and_mirrored():
    for seed in range(20):
        c = calib(150, seed)
        for alpha in (0.10, 0.05, 0.02):
            zs = [rz.fit_review_zone(c, alpha, r) for r in RATIOS]
            for a, b in zip(zs, zs[1:], strict=False):
                assert b.tau_low <= a.tau_low and b.tau_high >= a.tau_high
            for z in zs:
                assert z.tau_low <= z.tau <= z.tau_high
                assert z.tau_high - z.tau == pytest.approx(z.tau - z.tau_low, abs=1e-12)


# 4. Strict edges


def test_strict_edges():
    z = rz.fit_review_zone(calib(), 0.10, 2)
    assert not z.empty
    assert z.decide(z.tau_low) == "good"
    assert z.decide(np.nextafter(z.tau_low, np.inf)) == "review"
    assert z.decide(z.tau) == "review"
    assert z.decide(z.tau_high) == "review"
    assert z.decide(np.nextafter(z.tau_high, np.inf)) == "defect"
    edges = [z.tau_low, np.nextafter(z.tau_low, np.inf), z.tau_high,
             np.nextafter(z.tau_high, np.inf)]  # fmt: skip
    assert list(z.decisions(edges)) == ["good", "review", "review", "defect"]
    assert z.decisions(edges).dtype == np.dtype("<U6")
    assert z.edges == (z.tau_low, z.tau_high)
    assert z.as_band() == {"tau_low": z.tau_low, "tau_high": z.tau_high}


# 5. Affine invariance


@pytest.mark.parametrize("a,b", [(3.7, -2.0), (0.01, 5.0), (1.0, 100.0)])
def test_affine_invariance(a, b):
    c = calib()
    s = np.random.default_rng(2).normal(2.0, 0.4, 500)
    for alpha in (0.10, 0.05):
        for r in RATIOS:
            z, w = rz.fit_review_zone(c, alpha, r), rz.fit_review_zone(a * c + b, alpha, r)
            assert w.tau_low == pytest.approx(a * z.tau_low + b, rel=1e-9)
            assert w.tau == pytest.approx(a * z.tau + b, rel=1e-9)
            assert w.tau_high == pytest.approx(a * z.tau_high + b, rel=1e-9)
            assert (w.decisions(a * s + b) == z.decisions(s)).all()


# 6. Guarantee (seeded Monte Carlo)


def test_guarantees_monte_carlo():
    m, alpha, r, draws = 100, 0.10, 2, 2000
    rng = np.random.default_rng(20261130)
    above_low = above_tau = above_high = 0
    for _ in range(draws):
        z = rz.fit_review_zone(rng.uniform(size=m), alpha, r)
        # For Uniform(0, 1) scores the true share of new normals above t is 1 - t.
        above_low += (1 - z.tau_low) > r * alpha  # G2 broken in this draw
        above_tau += (1 - z.tau) > alpha
        above_high += max(0.0, 1 - z.tau_high) > alpha  # G1 broken in this draw
    se = math.sqrt(0.05 * 0.95 / draws)
    assert above_low / draws <= 0.05 + 3 * se
    assert above_tau / draws <= 0.05 + 3 * se
    assert above_high <= above_tau


# 7. Errors


def test_errors():
    c = calib()
    with pytest.raises(ValueError, match="ratio must be >= 1"):
        rz.fit_review_zone(c, 0.05, 0.9)
    with pytest.raises(ValueError, match="ratio must be >= 1"):
        rz.fit_review_zone(c, 0.05, math.nan)
    with pytest.raises(ValueError, match="below 1"):
        rz.fit_review_zone(c, 0.10, 10)
    with pytest.raises(CalibrationSizeError):
        rz.fit_review_zone(c, 0.02, 1.5)  # m = 100 < 149
    with pytest.raises(CalibrationSizeError):
        rz.fit_review_zone(c[:40], 0.05, 2)
    for bad in ([1.0, math.nan, 2.0], [[1.0, 2.0]], []):
        with pytest.raises(ValueError):
            rz.fit_review_zone(bad, 0.05, 2)
    z = rz.fit_review_zone(c, 0.05, 2)
    with pytest.raises(ValueError):
        z.decide(math.nan)
    with pytest.raises(ValueError):
        z.decisions([1.0, math.inf])


# 8. band_outcome


def test_band_outcome_by_hand():
    z = zone(1.0, 2.0, 3.0)
    # normals: 0.5 good; 1.0 good (= tau_low); 1.5, 2.0 reviewed, not errors;
    #          2.5, 3.0 false alarms caught (2 < s <= 3); 3.5 false alarm left (> 3).
    #   -> n_normal 7, fp 3, fp_caught 2, fp_left 1, normals_reviewed 4.
    # defects: 1.0 miss left (<= 1, on the edge); 1.2, 2.0 misses caught (1 < s <= 2); 2.7 reviewed,
    #          not an error (> tau); 4.0 defect.
    #   -> n_defect 5, fn 3, fn_caught 2, fn_left 1, defects_reviewed 3.
    s = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 1.0, 1.2, 2.0, 2.7, 4.0]
    y = [0] * 7 + [1] * 5
    o = rz.band_outcome(s, y, z)
    assert (o.n_normal, o.n_defect, o.fp, o.fn) == (7, 5, 3, 3)
    assert (o.fp_caught, o.fn_caught, o.fp_left, o.fn_left) == (2, 2, 1, 1)
    assert (o.normals_reviewed, o.defects_reviewed) == (4, 3)
    assert o.false_alarms_caught == pytest.approx(2 / 3)
    assert o.misses_caught == pytest.approx(2 / 3)
    assert o.errors_caught == pytest.approx(4 / 6)
    assert o.normal_review_rate == pytest.approx(4 / 7)
    assert o.defect_review_rate == pytest.approx(3 / 5)
    assert o.remaining_fpr == pytest.approx(1 / 7)
    assert o.remaining_miss_rate == pytest.approx(1 / 5)
    assert o.pooled_review_rate == pytest.approx(7 / 12)
    assert o.defect_share == pytest.approx(5 / 12)
    assert o.normal_review_rate_ci == wilson_interval(4, 7)
    assert o.defect_review_rate_ci == wilson_interval(3, 5)
    assert o.remaining_fpr_ci == wilson_interval(1, 7)
    assert o.remaining_miss_rate_ci == wilson_interval(1, 5)
    assert rz.band_outcome(s, y, z, ci_level=0.9).remaining_fpr_ci == wilson_interval(1, 7, 0.9)


def test_band_outcome_invariants_and_ratio_one():
    rng = np.random.default_rng(3)
    c = calib()
    for _ in range(50):
        y = rng.integers(0, 2, 120)
        s = rng.normal(2.0 + 0.5 * y, 0.3)
        for alpha in (0.10, 0.05):
            for r in RATIOS:
                z = rz.fit_review_zone(c, alpha, r)
                o = rz.band_outcome(s, y, z)
                assert o.fp == o.fp_caught + o.fp_left and o.fn == o.fn_caught + o.fn_left
                assert o.fp == int(np.sum((s > z.tau) & (y == 0)))
                assert o.fn == int(np.sum((s <= z.tau) & (y == 1)))
                if r == 1:
                    assert o.normals_reviewed == o.defects_reviewed == 0
                    assert (o.fp_left, o.fn_left) == (o.fp, o.fn)
                    assert o.fp_caught == o.fn_caught == 0


def test_band_outcome_zero_denominators():
    z = zone(1.0, 2.0, 3.0)
    o = rz.band_outcome([0.5, 1.5], [0, 0], z)  # no false alarm, no defect
    assert o.fp == 0 and math.isnan(o.false_alarms_caught)
    assert o.fn == 0 and math.isnan(o.misses_caught) and math.isnan(o.errors_caught)
    assert math.isnan(o.defect_review_rate) and all(map(math.isnan, o.defect_review_rate_ci))
    assert math.isnan(o.remaining_miss_rate)
    with pytest.raises(ValueError, match="no rows"):
        rz.band_outcome([], [], z)
    with pytest.raises(ValueError):
        rz.band_outcome([1.0, 2.0], [0, 2], z)


# 9. Backend parity


def test_backend_parity():
    rng = np.random.default_rng(4)
    s = rng.normal(2.0, 0.4, 1000)
    zones = [rz.fit_review_zone(calib(m, m), a, r) for m in (100, 150) for a in (0.10, 0.05)
             for r in RATIOS]  # fmt: skip
    for z in zones:
        band = ReviewBand(**z.as_band())
        extra = [z.tau_low, z.tau, z.tau_high, np.nextafter(z.tau_high, np.inf)]
        for x in [*s, *extra]:
            assert z.decide(x) == decide_verdict(float(x), z.tau, band)
        assert list(z.decisions(s)) == [decide_verdict(float(x), z.tau, band) for x in s]


# 10. Files


def _calib_of(run):
    return rz.read_calib_scores(run)


def test_files_round_trip_and_name(fake_run):
    run = fake_run()
    c = _calib_of(run)
    assert c.size == 100
    z = rz.fit_review_zone(c, 0.05, 2)
    path = rz.save_review_zone(z, run)
    assert path == run / "thresholds" / "review_alpha0.05_delta0.05_r2.json"
    body = json.loads(path.read_text())
    assert body["schema_version"] == 1 and body["rule"] == rz.RULE
    assert {"config_hash", "scores_sha256"} <= set(body)
    assert rz.load_review_zone(run, 0.05, 2) == z
    assert rz.save_review_zone(rz.fit_review_zone(c, 0.1, 1.5), run).name == (
        "review_alpha0.1_delta0.05_r1.5.json")  # fmt: skip
    with pytest.raises(FileNotFoundError):
        rz.load_review_zone(run, 0.05, 3)


def test_read_calib_scores_reads_calib_rows_only(fake_run):
    run = fake_run()
    df = pd.read_parquet(run / "scores.parquet")
    assert np.array_equal(np.sort(_calib_of(run)), np.sort(df[df.role == "calib"].score))


def test_rescored_run_is_stale(fake_run):
    run = fake_run()
    path = rz.save_review_zone(rz.fit_review_zone(_calib_of(run), 0.05, 2), run)
    df = pd.read_parquet(run / "scores.parquet")
    df.loc[df.index[-1], "score"] += 1.0
    df.to_parquet(run / "scores.parquet", index=False)
    with pytest.raises(ValueError, match="stale review zone"):
        rz.load_review_zone(run, 0.05, 2)
    assert path.name in c2._stale_thresholds(run)


def test_other_rule_or_schema_raises(fake_run):
    run = fake_run()
    path = rz.save_review_zone(rz.fit_review_zone(_calib_of(run), 0.05, 2), run)
    body = json.loads(path.read_text())
    path.write_text(json.dumps({**body, "rule": "rank-offsets-v0"}))
    with pytest.raises(ValueError, match="rule"):
        rz.load_review_zone(run, 0.05, 2)
    path.write_text(json.dumps({**body, "schema_version": 2}))
    with pytest.raises(ValueError, match="schema_version"):
        rz.load_review_zone(run, 0.05, 2)


def test_tau_must_match_the_threshold_file(fake_run):
    run = fake_run()
    c = _calib_of(run)
    rz.save_review_zone(rz.fit_review_zone(c, 0.05, 2), run)
    t = fit_threshold(c, 0.05)
    save_threshold(t, run)
    rz.load_review_zone(run, 0.05, 2)  # agrees: loads
    save_threshold(dataclasses.replace(t, tau=t.tau + 0.5), run)
    with pytest.raises(ValueError, match="differs from the C4 threshold"):
        rz.load_review_zone(run, 0.05, 2)


# 11. CLI


def test_cli_writes_skips_and_prints_no_scores(fake_run, tmp_path, capsys):
    runs = [fake_run(setting=s) for s in ("m100", "m10")]
    argv = ["review-zone", "--dataset", "mvtec_ad", "--category", "hazelnut",
            "--artifacts", str(tmp_path / "artifacts")]  # fmt: skip
    assert cli.main(argv) == 0
    out, err = capsys.readouterr()
    assert "warning: alpha=0.02: skipped 2 of 2 runs" in err
    values = []
    for run in runs:
        files = sorted(p.name for p in (run / "thresholds").iterdir())
        assert files == sorted(f"review_alpha{a:g}_delta0.05_r{r:g}.json"
                               for a in (0.1, 0.05) for r in RATIOS)  # fmt: skip
        for f in files:
            body = json.loads((run / "thresholds" / f).read_text())
            values += [body["tau_low"], body["tau"], body["tau_high"]]
    assert "m100 seed20260801 alpha 0.1 r 1.5: rank 96, rank_low 92, empty band: no" in out
    assert "m10 seed20260801 alpha 0.05 r 1: rank 99, rank_low 99, empty band: yes" in out
    assert "16 review-zone file(s) written under 2 run(s)" in out
    for v in values:
        for text in (repr(v), f"{v:.6g}", f"{v:.4f}", f"{v:.3f}"):
            assert text not in out + err
    assert cli.main([*argv, "--alpha", "0.1", "--ratio", "2"]) == 0
    assert "2 review-zone file(s) written under 2 run(s)" in capsys.readouterr().out
    assert cli.main(["review-zone", "--dataset", "mvtec_ad", "--category", "screw",
                     "--artifacts", str(tmp_path / "artifacts")]) == 1  # fmt: skip


# 12. Config


def test_shipped_config():
    assert rz.load_review_config() == ([1.0, 1.5, 2.0, 3.0], 2.0)


@pytest.mark.parametrize(
    "text,match",
    [
        ("ratios: [0.5, 1, 2]\ndemo_ratio: 2\n", ">= 1"),
        ("ratios: [1, 3, 2]\ndemo_ratio: 2\n", "sorted"),
        ("ratios: [1, 2, 2]\ndemo_ratio: 2\n", "sorted"),
        ("ratios: [1, 1.5, 3]\ndemo_ratio: 2\n", "demo_ratio"),
        ("ratios: [1, 2]\n", "demo_ratio"),
        ("ratios: []\ndemo_ratio: 1\n", "empty"),
    ],
)
def test_bad_config_raises(tmp_path, text, match):
    path = tmp_path / "review_zone.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        rz.load_review_config(path)
