"""Run configs (A2.6): merge order, validation of protocol constants, config_digest."""

import pytest
import yaml

from argus.utils import config as C

EXP = C.REPO_ROOT / "configs" / "experiments" / "memory_sweep.yaml"


def _exp(tmp_path, body: dict):
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(body))
    return path


def test_memory_sweep_loads_with_protocol_defaults():
    cfg = C.load_run_config(EXP, "mvtec_ad")
    assert cfg["settings"] == ["m100", "m10", "m1", "aso"] and cfg["split"] == "c1"
    assert cfg["scoring"] == {"k": 1, "reweight_b": None, "sigma": 4,
                              "feature_storage": "float16", "batch_size": 32}  # fmt: skip
    assert cfg["timing"] == {"warmup": 5, "images": 30} and cfg["preprocess"] == "patchcore"
    assert cfg["seeds"] == [20260801, 20260802, 20260803] and "hazelnut" in cfg["categories"]
    assert C.load_run_config(EXP, "isp_ad")["preprocess"] == "deng"


def test_merge_order(tmp_path):
    # default <- dataset <- experiment <- overrides; dicts merge, lists are replaced.
    exp = _exp(tmp_path, {"settings": ["m10"], "scoring": {"batch_size": 7},
                          "timing": {"images": 9}, "preprocess": "deng"})  # fmt: skip
    cfg = C.load_run_config(exp, "mvtec_ad", {"timing": {"images": 11}, "device": "cpu"})
    assert cfg["settings"] == ["m10"] and cfg["scoring"]["batch_size"] == 7
    assert cfg["scoring"]["k"] == 1  # untouched default survives a partial dict
    assert cfg["timing"] == {"warmup": 5, "images": 11} and cfg["device"] == "cpu"
    assert cfg["preprocess"] == "deng"  # the experiment beats the dataset config
    assert C._merge({"a": [1, 2], "b": {"x": 1}}, {"a": [3], "b": {"y": 2}}) == {
        "a": [3],
        "b": {"x": 1, "y": 2},
    }


@pytest.mark.parametrize(
    "over, match",
    [
        ({"colour": "red"}, "unknown config keys"),
        ({"scoring": {"k": 2}}, "scoring.k"),
        ({"scoring": {"sigma": 3}}, "scoring.sigma"),
        ({"scoring": {"feature_storage": "float32"}}, "feature_storage"),
        ({"scoring": {"reweight_b": 1}}, "reweight_b"),
        ({"scoring": {"reweight_b": True}}, "reweight_b"),
        ({"scoring": {"reweight_b": 2.5}}, "reweight_b"),
        ({"scoring": {"batch_size": 0}}, "batch_size"),
        ({"settings": ["m50"]}, "settings"),
        ({"settings": []}, "settings"),
        ({"timing": {"warmup": -1}}, "warmup"),
        ({"timing": {"images": 0}}, "timing.images"),
        ({"split": "baseline"}, "split"),
    ],
)
def test_validation(over, match):
    with pytest.raises(ValueError, match=match):
        C.load_run_config(EXP, "mvtec_ad", over)


def test_reweight_b_two_is_allowed():
    assert (
        C.load_run_config(EXP, "mvtec_ad", {"scoring": {"reweight_b": 2}})["scoring"]["reweight_b"]
        == 2
    )


def test_config_digest():
    cfg = C.load_run_config(EXP, "mvtec_ad")
    d = C.config_digest(cfg)
    assert len(d) == 12 and all(c in "0123456789abcdef" for c in d)
    assert C.config_digest(C.load_run_config(EXP, "mvtec_ad")) == d
    for over in ({"device": "cpu"}, {"timing": {"images": 31}}, {"settings": ["m1"]},
                 {"scoring": {"batch_size": 16}}):  # fmt: skip
        assert C.config_digest(C.load_run_config(EXP, "mvtec_ad", over)) != d
