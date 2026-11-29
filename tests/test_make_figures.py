"""P4.2: every figure regenerates from saved tables in one call (fake tables)."""

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from argus.evaluation.report import build_report, calibrate
from argus.stress.analysis import build_stress_report
from argus.utils.config import REPO_ROOT

pytest.importorskip("matplotlib")
spec = importlib.util.spec_from_file_location("make_figures", REPO_ROOT / "scripts/make_figures.py")
make_figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_figures)

SMALL = dict(n_support=10, n_calib=60, n_eval_normal=40, n_test_good=10, n_test_defect=20)


def test_all_figures_from_tables(fake_run, tmp_path):
    for setting in ("m100", "m10", "m1", "aso"):
        for seed in (1, 2):
            run = fake_run(setting=setting, seed=seed, **SMALL)
            calibrate(run, 0.1, 0.05)
            for sev in (1, 2):
                fake_run(setting=setting, seed=seed, stress=("blur", sev), drift=sev, **SMALL)
    art = run.parents[4]
    build_report(art, "mvtec_ad", "hazelnut", 0.1, 0.05)
    build_stress_report(art, "mvtec_ad", "hazelnut", 0.1, 0.05)
    aso = art / "banks/mvtec_ad/hazelnut/aso/seed1"
    aso.mkdir(parents=True)
    k = np.arange(1, 200)
    pd.DataFrame({"k": k, "d": 1 / k}).to_csv(aso / "aso_curve.csv", index=False)
    (aso / "aso_curve.json").write_text(json.dumps({"k": 40}))

    out = tmp_path / "figures"
    made = make_figures.make_figures(art, out)
    names = sorted({p.stem for p in made})
    assert names == [
        "aso_mvtec_ad_hazelnut",
        "memory_mvtec_ad_hazelnut_alpha0.1",
        "stress_mvtec_ad_hazelnut_alpha0.1",
    ]
    assert all(p.stat().st_size > 1000 for p in made)  # PNG and SVG, both drawn
    assert make_figures.main(["--artifacts", str(art), "--out", str(out)]) == 0


def test_no_tables_no_figures(tmp_path):
    assert make_figures.make_figures(tmp_path, tmp_path / "f") == []
