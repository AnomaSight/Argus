import numpy as np
import pandas as pd
import pytest

from argus.evaluation.report import calibrate
from argus.evaluation.spatial_lift import build_lift_table, lift_test, overlap_matrix


def _masks(n, rng, size=224):
    """One square defect per image, at a random place."""
    out = []
    for _ in range(n):
        m = np.zeros((size, size), bool)
        r, c = rng.integers(0, size - 40, 2)
        m[r : r + 32, c : c + 32] = True
        out.append(m)
    return out


def test_maps_equal_to_masks_give_a_large_lift():
    rng = np.random.default_rng(0)
    masks = _masks(40, rng)
    a = overlap_matrix([m.astype(np.float32) for m in masks], masks, np.ones(40, bool))
    res = lift_test(a, n_boot=500, n_perm=500)
    assert res.paired == 1.0 and res.crossed < 0.15 and res.lift > 0.8
    assert res.ci[0] > 0.6 and res.p_value < 0.01


def test_random_maps_give_no_lift():
    rng = np.random.default_rng(1)
    masks = _masks(60, rng)
    maps = [rng.random((224, 224)).astype(np.float32) for _ in masks]
    res = lift_test(overlap_matrix(maps, masks, np.ones(60, bool)), n_boot=500, n_perm=500)
    assert abs(res.lift) < 0.1 and res.ci[0] < 0 < res.ci[1] and res.p_value > 0.05


def test_no_alarm_no_hit_and_dilation_by_one_cell():
    mask = np.zeros((224, 224), bool)
    mask[80:88, 80:88] = True  # exactly grid cell (10, 10)
    near = np.zeros((224, 224), np.float32)
    near[88:96, 88:96] = 1  # diagonal neighbour cell (11, 11): inside the dilation
    far = np.zeros((224, 224), np.float32)
    far[96:104, 96:104] = 1  # two cells away: outside
    a = overlap_matrix([near, far, near], [mask] * 3, [True, True, False])
    assert a[:, 0].tolist() == [True, False, False]


def test_needs_two_images():
    with pytest.raises(ValueError):
        lift_test(np.ones((1, 1)))


def test_table_per_setting(fake_run, tmp_path):
    data = tmp_path / "data"
    small = dict(
        input_size=(224, 224), n_calib=60, n_eval_normal=10, n_test_good=5, n_test_defect=12
    )
    for setting in ("m100", "m1"):
        for seed in (1, 2):
            run = fake_run(setting=setting, seed=seed, data_dir=data, **small)
            calibrate(run, 0.1, 0.05)
    csv = build_lift_table(run.parents[4], "mvtec_ad", "hazelnut", 0.1, 0.05, data)
    t = pd.read_csv(csv)
    assert t.setting.tolist() == ["m100", "m1"] and (t.seeds == 2).all()
    assert (t.lift > 0.5).all()  # fake heatmaps put their blob on the mask
    assert len(pd.read_csv(csv.with_name("spatial_lift_alpha0.1_seeds.csv"))) == 4


def test_cli(fake_run, tmp_path):
    from argus.cli import main

    data = tmp_path / "data"
    small = dict(
        input_size=(224, 224), n_calib=60, n_eval_normal=10, n_test_good=5, n_test_defect=6
    )
    run = fake_run(setting="m10", seed=1, data_dir=data, **small)
    calibrate(run, 0.1, 0.05)
    art = run.parents[4]
    args = ["spatial-lift", "--dataset", "mvtec_ad", "--category", "hazelnut", "--alpha", "0.1"]
    assert main(args + ["--artifacts", str(art), "--data-dir", str(data)]) == 0
    assert (art / "results/mvtec_ad/hazelnut/spatial_lift_alpha0.1.csv").exists()
