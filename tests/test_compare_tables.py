"""5.4: "the same table" (scripts/compare_tables.py) on small hand-built tables."""

import importlib.util
import sys

import pytest

from argus.utils.config import REPO_ROOT

spec = importlib.util.spec_from_file_location(
    "compare_tables", REPO_ROOT / "scripts/compare_tables.py"
)
C = importlib.util.module_from_spec(spec)
sys.modules["compare_tables"] = C  # dataclasses look their module up
spec.loader.exec_module(C)

HEAD = (
    "| Setting | FPR | Recall | Image AUROC | Pixel AUROC | Bank MB | ms/image | Setup s |\n"
    "|---|---|---|---|---|---|---|---|\n"
)
M100 = (
    "| m100 | 0.038 (0.008–0.053)<br>CI 0.001–0.106 | 0.995 (0.986–1.000) "
    "| 1.000 (0.999–1.000) | 0.986 | 612.50 | 206.6 | 0.0 |\n"
)
M1 = (
    "| m1 | 0.028 (0.015–0.038)<br>CI 0.004–0.086 | 1.000 (1.000–1.000) "
    "| 0.999 (0.999–0.999) | 0.985 | 6.12 | 37.4 | 2.5 |\n"
)
SEEDS = "setting,seed,n_normal,n_defect\nm100,1,131,70\n"


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def _run(tmp_path, new_rows, ref_rows=M100 + M1, seeds=True, extra=()):
    new = _write(tmp_path, "new.md", "## t\n\n" + HEAD + new_rows + "\nfooter\n")
    if seeds:
        _write(tmp_path, "new_seeds.csv", SEEDS)
    ref = _write(
        tmp_path,
        "ref.md",
        "# Results\n\n### other\n\n| x |\n|---|\n| 1 |\n\n"
        "### hazelnut, target 10%\n\n" + HEAD + ref_rows,
    )
    return C.main([str(new), str(ref), "--ref-heading", "hazelnut, target 10%", *extra])


def test_identical_ignores_timing_columns(tmp_path, capsys):
    new = M100.replace("206.6 | 0.0", "999.9 | 7.0") + M1.replace("37.4 | 2.5", "1.0 | 2.0")
    assert _run(tmp_path, new) == 0
    assert capsys.readouterr().out.strip().endswith(": identical")


def test_exact_match(tmp_path, capsys):
    assert _run(tmp_path, M100 + M1) == 0
    assert "identical" in capsys.readouterr().out


def test_one_image_is_within_tolerance(tmp_path, capsys):
    # FPR per seed moves by 1/131 = 0.0076; AUROC by 0.002; recall by 1/70 = 0.0143.
    new = M100.replace(
        "0.038 (0.008–0.053)<br>CI 0.001–0.106", "0.046 (0.015–0.061)<br>CI 0.004–0.114"
    )
    new = new.replace("1.000 (0.999–1.000)", "0.998 (0.997–1.000)")
    new = new.replace("0.995 (0.986–1.000)", "0.981 (0.986–1.000)")
    assert _run(tmp_path, new + M1) == 0
    out = capsys.readouterr().out
    assert "within tolerance" in out and "FPR |Δ| ≤ 0.0080 (allowed 0.0086)" in out
    assert "Recall |Δ| ≤ 0.0140 (allowed 0.0153)" in out


@pytest.mark.parametrize(
    "old, new, why",
    [
        ("0.038 (0.008–0.053)", "0.048 (0.008–0.053)", "|Δ| 0.0100 > 0.0086"),  # > one image
        ("1.000 (0.999–1.000)", "0.996 (0.999–1.000)", "> 0.0030"),  # AUROC by 0.004
        ("| 0.986 |", "| 0.987 |", "Pixel AUROC"),  # no tolerance outside FPR/recall/AUROC
        ("612.50", "612.51", "Bank MB"),
    ],
)
def test_a_real_difference(tmp_path, capsys, old, new, why):
    assert _run(tmp_path, M100.replace(old, new) + M1) == 1
    out = capsys.readouterr().out
    assert "DIFFERENT" in out and why in out


def test_counts_are_needed_for_the_rate_tolerance(tmp_path, capsys):
    new = M100.replace("0.038 (0.008", "0.040 (0.008")
    assert _run(tmp_path, new + M1, seeds=False) == 1  # no n_normal: no tolerance
    assert _run(tmp_path, new + M1, seeds=False, extra=["--n-normal", "131"]) == 0
    assert "within tolerance" in capsys.readouterr().out.splitlines()[-1]


def test_missing_rows_and_columns_differ(tmp_path, capsys):
    assert _run(tmp_path, M100) == 1
    assert "rows differ" in capsys.readouterr().out


@pytest.mark.parametrize(
    "text, match",
    [
        ("no table here\n", "no table"),
        ("| a | b |\n| x | y |\n| 1 | 2 |\n", "not a separator"),
        ("| a | b |\n|---|---|\n| 1 |\n", "has 1 cells, not 2"),
        ("| a |\n|---|\n| 1 |\n| 1 |\n", "duplicate row"),
    ],
)
def test_malformed_tables(tmp_path, capsys, text, match):
    bad = _write(tmp_path, "bad.md", text)
    assert C.main([str(bad), str(bad)]) == 2
    out = capsys.readouterr().out
    assert "ERROR" in out and match in out


def test_heading_and_file_errors(tmp_path, capsys):
    ref = _write(tmp_path, "ref.md", "### hazelnut, target 10%\n\n### next\n\n" + HEAD + M100)
    new = _write(tmp_path, "new.md", HEAD + M100)
    assert C.main([str(new), str(ref), "--ref-heading", "screw"]) == 2
    assert C.main([str(new), str(ref), "--ref-heading", "hazelnut, target 10%"]) == 2
    assert C.main([str(new), str(ref), "--after", "nowhere"]) == 2
    assert C.main([str(tmp_path / "none.md"), str(ref)]) == 2
    out = capsys.readouterr().out
    assert "no heading contains 'screw'" in out and "no table under the heading" in out
    assert "no line contains 'nowhere'" in out and "no such file" in out


def test_csv_mode_uses_each_rows_counts(tmp_path, capsys):
    head = "setting,seed,tau,fpr,recall,n_normal,n_defect,image_auroc,ms_per_image,setup_s\n"
    ref = _write(tmp_path, "ref.csv", head + "m100,1,2.5,0.04,0.9,200,95,0.95,500,0\n")
    same = _write(tmp_path, "same.csv", head + "m100,1,2.5,0.04,0.9,200,95,0.95,612,3\n")
    near = _write(tmp_path, "near.csv", head + "m100,1,2.5,0.045,0.9,200,95,0.951,500,0\n")
    tau = _write(tmp_path, "tau.csv", head + "m100,1,2.5000001,0.04,0.9,200,95,0.95,500,0\n")
    assert C.main([str(same), str(ref)]) == 0
    assert C.main([str(near), str(ref)]) == 0
    assert C.main([str(tau), str(ref)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0].endswith("identical") and "within tolerance" in out[1] and "DIFFERENT" in out[2]
    assert C.main([str(same), str(_write(tmp_path, "r.md", HEAD + M100))]) == 2
