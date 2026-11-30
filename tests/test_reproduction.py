"""argus deng-report (A3.2): our ISP-AD m100 rows against Deng's Table 2, on synthetic tables."""

import math

import pandas as pd
import pytest

from argus.cli import main
from argus.evaluation import reproduction as R

SEEDS = (20260801, 20260802, 20260803)
COUNTS = {"LSM_2": (200, 96, 33), "LSM_1": (200, 95, 46), "ASM": (200, 74, 41)}


def seed_rows(mod, auroc, fpr, ci=(0.04, 0.11), flagged=(9, 8, 9), extra_setting=True):
    n_normal, n_defect, n_point = COUNTS[mod]
    rows = []
    for i, seed in enumerate(SEEDS):
        f = flagged[i]
        rows.append({"setting": "m100", "seed": seed, "tau": 2.0, "image_auroc": auroc[i],
                     "fpr": fpr[i], "fpr_ci_low": ci[0] + 0.001 * i,
                     "fpr_ci_high": ci[1] - 0.001 * i, "recall": 0.3 + 0.01 * i,
                     "recall_ci_low": 0.2, "recall_ci_high": 0.4, "recall_point": f / n_point,
                     "recall_point_ci_low": 0.1, "recall_point_ci_high": 0.5,
                     "n_point": n_point, "flagged_point": f, "n_normal": n_normal,
                     "n_defect": n_defect})  # fmt: skip
        if extra_setting:  # other settings must be ignored
            rows.append({**rows[-1], "setting": "m10", "image_auroc": 0.1, "fpr": 0.9})
    return pd.DataFrame(rows)


def write(art, mod, df):
    out = art / "results" / "isp_ad" / mod
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "memory_sweep_alpha0.1_seeds.csv", index=False)


@pytest.fixture
def art(tmp_path):
    """All three modalities close to Deng: every verdict PASS."""
    write(tmp_path, "LSM_2", seed_rows("LSM_2", (0.88, 0.89, 0.90), (0.06, 0.07, 0.065)))
    write(tmp_path, "LSM_1", seed_rows("LSM_1", (0.74, 0.76, 0.75), (0.07, 0.06, 0.065)))
    write(tmp_path, "ASM", seed_rows("ASM", (0.85, 0.86, 0.87), (0.05, 0.07, 0.08)))
    return tmp_path


def test_hanley_mcneil_by_hand():
    # A = 0.89, 200 normals, 96 defects: Q1 = 0.89 / 1.11, Q2 = 2 * 0.89^2 / 1.89,
    # var = (0.0979 + 95 * (Q1 - 0.7921) + 199 * (Q2 - 0.7921)) / 19200 = 5.30921e-4.
    assert R.hanley_mcneil_se(0.89, 200, 96) == pytest.approx(0.0230417, abs=1e-6)
    # A = 0.75, 200 / 95: Q1 = 0.6, Q2 = 1.125 / 1.75 = 0.642857,
    # var = (0.1875 + 94 * 0.0375 + 199 * 0.080357) / 19000 = 1.037032e-3.
    assert R.hanley_mcneil_se(0.75, 200, 95) == pytest.approx(0.0322030, abs=1e-6)


def test_pass_case(art):
    csv = R.build_deng_report(art)
    t = pd.read_csv(csv)
    assert list(t.modality) == ["LSM_2", "LSM_1", "ASM"]
    assert (t.auroc_verdict == "PASS").all() and (t.fpr_verdict == "PASS").all()
    r = t.iloc[0]
    assert r.image_auroc == pytest.approx(0.89) and r.delta_auroc == pytest.approx(-0.003)
    assert r.auroc_se == pytest.approx(R.hanley_mcneil_se(0.89, 200, 96))
    assert (r.image_auroc_min, r.image_auroc_max) == (0.88, 0.90)
    assert (r.fpr_ci_low, r.fpr_ci_high) == (0.04, 0.11)  # envelope of the per-seed CIs
    assert (r.flagged_point, r.n_point) == (26, 99) and r.deng_n_point == 99
    assert r.recall_point_pooled == pytest.approx(26 / 99)
    assert (t.source == "Deng, arXiv:2608.15090, Table 2").all()
    md = csv.with_suffix(".md").read_text()
    assert "| LSM_2 | 0.890 (0.880–0.900) | 0.893 | -0.003 (0.023) | PASS |" in md
    assert "26.3% (26/99) | 26.3% (26/99) |" in md
    assert "Deng, arXiv:2608.15090, Table 2" in md


def test_auroc_explain(art):
    write(art, "LSM_1", seed_rows("LSM_1", (0.70, 0.72, 0.71), (0.07, 0.06, 0.065)))
    t = pd.read_csv(R.build_deng_report(art)).set_index("modality")
    assert t.loc["LSM_1", "auroc_verdict"] == "EXPLAIN"
    assert t.loc["LSM_1", "delta_auroc"] == pytest.approx(-0.042)
    assert t.loc["LSM_1", "fpr_verdict"] == "PASS"
    # the edge: |delta| = 0.03 exactly passes
    write(art, "LSM_1", seed_rows("LSM_1", (0.722, 0.722, 0.722), (0.07, 0.06, 0.065)))
    assert pd.read_csv(R.build_deng_report(art)).set_index("modality").loc[
        "LSM_1", "auroc_verdict"] == "PASS"  # fmt: skip


def test_fpr_explain_outside_envelope(art):
    write(art, "ASM", seed_rows("ASM", (0.85, 0.86, 0.87), (0.02, 0.03, 0.02), ci=(0.01, 0.06)))
    t = pd.read_csv(R.build_deng_report(art)).set_index("modality")
    assert not t.loc["ASM", "deng_fpr_inside"] and t.loc["ASM", "fpr_verdict"] == "EXPLAIN"


def test_fpr_envelope_uses_the_lowest_lower_bound(art):
    # per-seed lower bounds 0.067, 0.068, 0.069: Deng's 6.8% is above the lowest one only
    write(art, "ASM", seed_rows("ASM", (0.85, 0.86, 0.87), (0.09, 0.09, 0.09), ci=(0.067, 0.15)))
    t = pd.read_csv(R.build_deng_report(art)).set_index("modality")
    assert t.loc["ASM", "fpr_ci_low"] == 0.067
    assert t.loc["ASM", "deng_fpr_inside"] and t.loc["ASM", "fpr_verdict"] == "PASS"


def test_fpr_explain_mean_above_target(art):
    write(art, "LSM_2", seed_rows("LSM_2", (0.88, 0.89, 0.90), (0.10, 0.11, 0.12),
                                  ci=(0.06, 0.17)))  # fmt: skip
    t = pd.read_csv(R.build_deng_report(art)).set_index("modality")
    assert t.loc["LSM_2", "deng_fpr_inside"] and t.loc["LSM_2", "fpr_verdict"] == "EXPLAIN"


def test_refuses_missing_table(art):
    (art / "results/isp_ad/ASM/memory_sweep_alpha0.1_seeds.csv").unlink()
    with pytest.raises(FileNotFoundError, match="argus report"):
        R.build_deng_report(art)


def test_refuses_duplicate_or_missing_m100_rows(art):
    df = seed_rows("LSM_2", (0.88, 0.89, 0.90), (0.06, 0.07, 0.065))
    write(art, "LSM_2", pd.concat([df, df[df.setting == "m100"].iloc[:1]]))
    with pytest.raises(ValueError, match="exactly one m100 row per seed"):
        R.build_deng_report(art)
    write(art, "LSM_2", df[df.setting != "m100"])
    with pytest.raises(ValueError, match="exactly one m100 row per seed"):
        R.build_deng_report(art)


def test_refuses_runs_without_points(art):
    df = seed_rows("LSM_2", (0.88, 0.89, 0.90), (0.06, 0.07, 0.065))
    df["recall_point"] = math.nan
    write(art, "LSM_2", df)
    with pytest.raises(ValueError, match="point-defect"):
        R.build_deng_report(art)


def test_cli(art, capsys):
    assert main(["deng-report", "--dataset", "isp_ad", "--artifacts", str(art)]) == 0
    out = capsys.readouterr().out
    assert "| ASM |" in out and (art / "results/isp_ad/deng_reproduction.md").exists()
    assert main(["deng-report", "--dataset", "isp_ad", "--category", "LSM_1",
                 "--artifacts", str(art)]) == 0  # fmt: skip
    assert len(pd.read_csv(art / "results/isp_ad/deng_reproduction.csv")) == 1
    (art / "results/isp_ad/ASM/memory_sweep_alpha0.1_seeds.csv").unlink()
    assert main(["deng-report", "--dataset", "isp_ad", "--artifacts", str(art)]) == 1
