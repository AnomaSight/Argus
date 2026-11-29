from pathlib import Path

import pandas as pd
import pytest

from argus.cli import main
from argus.evaluation.report import calibrate, evaluate
from argus.evaluation.schema_check import check_run
from argus.stress.analysis import build_stress_report, clean_run_of

SMALL = dict(n_support=10, n_calib=60, n_eval_normal=80, n_test_good=10, n_test_defect=20)
DRIFT = {"m100": 0.6, "m1": 1.2}  # spreads per severity: small memory drifts faster (fake)


@pytest.fixture
def runs(fake_run):
    """Clean m100 and m1 runs (2 seeds, tau fitted at alpha 0.1) and blur severities 1-3."""
    clean = []
    for setting in DRIFT:
        for seed in (1, 2):
            run = fake_run(setting=setting, seed=seed, **SMALL)
            calibrate(run, 0.1, 0.05)
            clean.append(run)
            for sev in (1, 2, 3):
                fake_run(
                    setting=setting,
                    seed=seed,
                    stress=("blur", sev),
                    drift=sev * DRIFT[setting],
                    **SMALL,
                )
    return clean[0].parents[4], clean


def test_stress_runs_are_valid_c2(fake_run):
    run = fake_run(stress=("jpeg", 2), drift=1.0, **SMALL)
    assert check_run(run) == []
    assert clean_run_of(run) == Path(str(run).replace("scores_stress/jpeg/2", "scores"))


def test_tables(runs):
    art, clean = runs
    csv = build_stress_report(art, "mvtec_ad", "hazelnut", 0.1, 0.05)
    t = pd.read_csv(csv)
    assert len(t) == 2 * 4  # settings x severities 0-3
    assert (t.seeds == 2).all()

    # Severity 0 is the clean run at its own tau.
    seeds = pd.read_csv(csv.with_name("stress_alpha0.1_seeds.csv"))
    s0 = seeds[(seeds.severity == 0) & (seeds.setting == "m100") & (seeds.seed == 1)].iloc[0]
    assert s0.fpr == pytest.approx(evaluate(clean[0], 0.1, 0.05)["fpr"])
    assert seeds.groupby(["setting", "seed"]).tau.nunique().max() == 1  # tau never refitted

    for _, g in t.groupby("setting"):
        assert g.sort_values("severity").fpr.is_monotonic_increasing

    b = pd.read_csv(csv.with_name("stress_alpha0.1_breaks.csv")).set_index("setting")
    assert b.loc["m1", "exceeds_at"] <= b.loc["m100", "exceeds_at"]
    md = csv.with_suffix(".md").read_text()
    assert "| blur |" in md and "m100 | m1" in md


def test_no_clean_threshold_skips_with_warning(fake_run, capsys):
    run = fake_run(stress=("blur", 1), **SMALL)
    assert build_stress_report(run.parents[6], "mvtec_ad", "hazelnut", 0.1, 0.05) is None
    assert "no threshold" in capsys.readouterr().err


def test_cli(runs):
    art, _ = runs
    main(
        ["stress-report", "--dataset", "mvtec_ad", "--category", "hazelnut"]
        + ["--artifacts", str(art), "--alpha", "0.1"]
    )
    assert (art / "results/stress/mvtec_ad/hazelnut/stress_alpha0.1_breaks.csv").exists()
