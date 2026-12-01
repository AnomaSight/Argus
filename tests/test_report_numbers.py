"""5.1: the report's number checker on a tiny fake register (scripts/check_report_numbers.py)."""

import importlib.util
import sys

import pytest

from argus.utils.config import REPO_ROOT

spec = importlib.util.spec_from_file_location(
    "check_report_numbers", REPO_ROOT / "scripts/check_report_numbers.py"
)
C = importlib.util.module_from_spec(spec)
sys.modules["check_report_numbers"] = C  # dataclasses look their module up
spec.loader.exec_module(C)

HEAD = "id,file,text_as_written,value,source,locator,note\n"
TABLE = (
    "setting,seed,fpr,recall,saved\n"
    "m100,20260801,0.0716,0.9444,0.49\n"
    "m100,20260802,0.04,0.9375,0.60\n"
    "m1,20260801,-0.00004,0.5,0.70\n"
)


def _setup(tmp_path, prose, rows):
    (tmp_path / "res").mkdir()
    (tmp_path / "res/t.csv").write_text(TABLE)
    (tmp_path / "doc.md").write_text(prose)
    reg = tmp_path / "reg.csv"
    reg.write_text(HEAD + "".join(r + "\n" for r in rows))
    return reg


def _run(tmp_path, prose, rows):
    lines = []
    code = C.check(_setup(tmp_path, prose, rows), tmp_path, echo=lines.append)
    return code, lines


def test_csv_cells_are_rounded_like_the_text_and_verified(tmp_path):
    prose = "FPR is 0.072 and recall 94.4%; saving 49–70% over 2 runs, Δ −0.000.\n"
    rows = [
        "a,doc.md,0.072,0.0716,res/t.csv,row: setting=m100&seed=20260801; column: fpr,",
        "b,doc.md,94.4%,0.9444,res/t.csv,row: setting=m100&seed=20260801; column: recall,",
        "c,doc.md,49,0.49,res/t.csv,row: all; column: saved; agg: min; scale: 100,",
        "d,doc.md,70%,0.70,res/t.csv,row: all; column: saved; agg: max,",
        "e,doc.md,2,2,res/t.csv,row: setting=m100; agg: count,",
        "f,doc.md,−0.000,-0.00004,res/t.csv,row: setting=m1; column: fpr,negative zero",
    ]
    code, lines = _run(tmp_path, prose, rows)
    assert code == 0, lines
    assert lines[-1].startswith("6 rows: 6 CSV cells verified, 0 to check by hand, 0 unregistered")


def test_a_mismatch_fails(tmp_path):
    rows = ["a,doc.md,0.071,0.0716,res/t.csv,row: setting=m100&seed=20260801; column: fpr,"]
    code, lines = _run(tmp_path, "FPR is 0.071.\n", rows)
    assert code == 1 and any("text '0.071'" in line and "0.072" in line for line in lines)


@pytest.mark.parametrize(
    "locator, match",
    [
        ("row: setting=m100; column: fpr", "2 rows match"),
        ("row: setting=m9; column: fpr", "no row matches"),
        ("row: setting=m100&seed=20260801; column: nope", "no column 'nope'"),
        ("row: color=red; column: fpr", "no column 'color'"),
        ("row: all; column: fpr; agg: median", "agg must be"),
        ("row: setting=m100&seed=20260801; colum fpr", "has no 'key:'"),
        ("row: all", "no 'column:'"),
    ],
)
def test_bad_locators_fail(tmp_path, locator, match):
    code, lines = _run(tmp_path, "FPR is 0.072.\n", [f"a,doc.md,0.072,,res/t.csv,{locator},"])
    assert code == 1 and any(match in line for line in lines), lines


def test_unregistered_numbers_and_what_is_ignored(tmp_path):
    prose = (
        "# Heading 3.5 with 42\n"
        "1. A list item, then 17 cats.\n"
        "See Table 2, Figure 3, Eq. 6, Section 4.2, rule 4 and D1 (Roth et al., 2022).\n"
        "Names m100, LSM_2, WRN-50 and A3.4; code `alpha0.1` and $R(k)=\\sqrt{2}$.\n"
        "Seeds 20260801 and seed 01; arXiv:2608.15090; [link](https://x.org/12).\n"
        "Decided on 2026-11-29.\n"
        "$$R(k) = \\frac{k-1}{k_{10}-1}$$\n$$\nx = 77\n$$\n"
        "<!-- 99 -->\n```\n123\n```\n"
    )
    code, lines = _run(
        tmp_path,
        prose,
        [
            "a,doc.md,0.072,,docs/x.md,by hand,",
        ],
    )
    fails = [line for line in lines if line.startswith("FAIL")]
    assert code == 1
    assert sorted(f.rsplit(": ", 1)[1] for f in fails if "unregistered" in f) == ["17"]
    assert any("'0.072' does not occur" in f for f in fails)


def test_non_csv_rows_are_listed_for_checking_by_hand(tmp_path):
    rows = [
        "p,doc.md,150,150,docs/experiment_protocol.md,Datasets table: Calib,design",
        "q,doc.md,3,3,res/t.csv,tp 44 -> 47 (a difference of two cells),",
    ]
    code, lines = _run(tmp_path, "There are 150 calibration images and 3 more.\n", rows)
    assert code == 0
    assert any(line.startswith("check by hand  p: '150'") for line in lines)
    assert any(line.startswith("check by hand  q: '3'") for line in lines)
    assert "0 CSV cells verified, 2 to check by hand" in lines[-1]


def test_the_same_text_can_be_registered_twice(tmp_path):
    rows = [
        "a,doc.md,0.5,,res/t.csv,row: setting=m1; column: recall,",
        "b,doc.md,0.5,,res/t.csv,row: setting=m1; column: recall,again",
    ]
    code, lines = _run(tmp_path, "Recall 0.5, and again 0.5.\n", rows)
    assert code == 0, lines


def test_register_format_is_enforced(tmp_path):
    (tmp_path / "reg.csv").write_text("id,file\n")
    with pytest.raises(C.RegisterError, match="columns"):
        C.check(tmp_path / "reg.csv", tmp_path, echo=lambda s: None)
    (tmp_path / "doc.md").write_text("0.5\n")
    (tmp_path / "reg.csv").write_text(HEAD + "a,doc.md,0.5,,x.md,h,\na,doc.md,0.5,,x.md,h,\n")
    with pytest.raises(C.RegisterError, match="duplicate ids a"):
        C.check(tmp_path / "reg.csv", tmp_path, echo=lambda s: None)
    assert C.main([str(tmp_path / "reg.csv"), "--root", str(tmp_path)]) == 1
    with pytest.raises(C.RegisterError, match="not a single number"):
        C.parse_number("0.1–0.2")


def test_parse_number():
    assert C.parse_number("−0.021") == (-0.021, 3, False)
    assert C.parse_number("7.2%") == (7.2, 1, True)
    assert C.parse_number("1,200") == (1200.0, 0, False)
    assert C.parse_number("+0.10") == (0.1, 2, False)
    assert C.prose_numbers("a 1,200 b −0.021 c +3% d 2.5x e 3 × 3.") == [
        "1,200",
        "−0.021",
        "+3%",
        "3",
        "3",
    ]  # "2.5x" is a name-like token: not matched
