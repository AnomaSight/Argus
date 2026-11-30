"""argus check-nesting (A3.3): smaller banks never score lower, on fake runs set by hand."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from argus.cli import main
from argus.evaluation.fake_scores import write_fake_run
from argus.pipeline import nesting as N

SIZES = {"m100": 1000, "m10": 100, "m1": 10, "aso": 12}
BASE = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32)
GOOD = {"m100": BASE, "m10": BASE + 0.5, "aso": BASE + 0.5, "m1": BASE + 0.75}


def write_chain(art, scores=GOOD, sizes=SIZES, category="hazelnut", seed=20260801):
    for s in N.SETTINGS:
        run = write_fake_run(art, category=category, setting=s, seed=seed, n_support=2,
                             n_calib=3, n_eval_normal=2, n_test_good=1, n_test_defect=2,
                             input_size=(4, 4))  # fmt: skip
        t = pq.read_table(run / "scores.parquet")
        col = t.schema.get_field_index("score")
        t = t.set_column(col, "score", pa.array(np.asarray(scores[s], np.float32)))
        pq.write_table(t, run / "scores.parquet")
        info = json.loads((run / "run.json").read_text())
        (run / "run.json").write_text(json.dumps({**info, "coreset_size": sizes[s]}))
    return art / "scores"


def test_correct_chain_passes(tmp_path):
    [c] = N.check_nesting(write_chain(tmp_path), "mvtec_ad")
    assert c["order"] == "m100 ≤ m10 ≤ aso ≤ m1" and c["violations"] == 0 and c["images"] == 8
    assert [p["identical_share"] for p in c["pairs"]] == [0.0, 1.0, 0.0]  # m10 == aso here


def test_one_violating_image_fails_and_is_named(tmp_path):
    bad = {**GOOD, "m1": GOOD["m1"].copy()}
    bad["m1"][3] = np.nextafter(np.float32(4.5), np.float32(0))  # one float32 step below aso
    [c] = N.check_nesting(write_chain(tmp_path, bad), "mvtec_ad")
    pair = c["pairs"][2]
    assert pair["pair"] == "aso ≤ m1" and pair["violations"] == 1 and c["violations"] == 1
    ids = pq.read_table(tmp_path / "scores/mvtec_ad/hazelnut/m1/seed20260801/scores.parquet",
                        columns=["image_id"]).column("image_id").to_pylist()  # fmt: skip
    assert pair["violating_ids"] == [ids[3]]  # scores were set in row order


def test_aso_smaller_than_m1_flips_the_order(tmp_path):
    sizes = {**SIZES, "aso": 8}
    scores = {**GOOD, "aso": BASE + 0.9}  # aso is the smallest bank: highest scores
    [c] = N.check_nesting(write_chain(tmp_path, scores, sizes), "mvtec_ad")
    assert c["order"] == "m100 ≤ m10 ≤ m1 ≤ aso" and c["violations"] == 0
    # the same scores under the other size order violate on every image
    [c] = N.check_nesting(write_chain(tmp_path / "b", scores, SIZES), "mvtec_ad")
    assert c["order"] == "m100 ≤ m10 ≤ aso ≤ m1" and c["pairs"][2]["violations"] == 8


def test_equal_sizes_need_equal_scores(tmp_path):
    sizes = {**SIZES, "aso": 10}
    scores = {**GOOD, "aso": GOOD["m1"].copy()}
    [c] = N.check_nesting(write_chain(tmp_path, scores, sizes), "mvtec_ad")
    assert c["violations"] == 0 and c["pairs"][2]["identical_share"] == 1.0
    scores["aso"][0] -= 1  # aso is "big" here: lower passes "<=", but equal banks must agree
    [c] = N.check_nesting(write_chain(tmp_path / "b", scores, sizes), "mvtec_ad")
    assert c["pairs"][2]["violations"] == 1


def test_missing_setting_or_mismatched_images_refuse(tmp_path):
    root = write_chain(tmp_path)
    (root / "mvtec_ad/hazelnut/m1/seed20260801/run.json").unlink()
    with pytest.raises(N.NestingError, match="missing"):
        N.check_nesting(root, "mvtec_ad")
    root = write_chain(tmp_path / "b")
    path = root / "mvtec_ad/hazelnut/m10/seed20260801/scores.parquet"
    t = pq.read_table(path)
    ids = t.column("image_id").to_pylist()
    ids[0] = "mvtec_ad/hazelnut/train/good/999"
    pq.write_table(t.set_column(0, "image_id", pa.array(ids)), path)
    with pytest.raises(N.NestingError, match="differ"):
        N.check_nesting(root, "mvtec_ad")


def test_aso_above_m10_refuses(tmp_path):
    root = write_chain(tmp_path, sizes={**SIZES, "aso": 101})
    with pytest.raises(N.NestingError, match="capped at 10%"):
        N.check_nesting(root, "mvtec_ad")


def test_cli_and_out(tmp_path, capsys):
    root = write_chain(tmp_path)
    write_chain(tmp_path, category="screw", seed=20260802)
    out = tmp_path / "out" / "nesting.md"
    argv = ["check-nesting", "--dataset", "mvtec_ad", "--scores-dir", str(root)]
    assert main([*argv, "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert (
        "| hazelnut | 20260801 | 8 | 1,000 / 100 / 10 / 12 | m100 ≤ m10 ≤ aso ≤ m1 | 0 / 0 / 0 |"
        in text
    )
    assert "| screw | 20260802 |" in text and "2 chains, 0 violations" in text
    assert out.read_text() in text
    assert main([*argv, "--category", "screw"]) == 0
    assert "1 chains, 0 violations" in capsys.readouterr().out
    bad = {**GOOD, "m10": GOOD["m10"].copy()}
    bad["m10"][0] = 0.5  # below m100
    write_chain(tmp_path, bad)
    assert main(argv) == 1
    assert "FAIL hazelnut seed 20260801: m100 ≤ m10: 1 image(s)" in capsys.readouterr().out
    assert main([*argv[:-1], str(tmp_path / "nothing")]) == 1
