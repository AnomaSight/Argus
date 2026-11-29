"""Memory banks (A2.3): one greedy run, four settings, per-setting hashes, atomic save, reload."""

import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from argus import cli
from argus.data import splits
from argus.features.cache import FeatureCache
from argus.memory import bank as B
from argus.memory.aso import aso
from argus.memory.bank import (
    INFO_KEYS,
    SETTINGS,
    Bank,
    bank_config,
    bank_configs,
    build_banks,
    config_hash,
    load_bank,
    load_greedy,
    read_bank_json,
    save_banks,
    setting_sizes,
    support_features,
)
from tests.conftest import make_mvtec, write_config

KW = dict(dataset="mvtec_ad", category="hazelnut", seed=20260801, preprocess="patchcore")
KEYS = dict(manifest_sha256="a" * 64, feature_key="patchcore-test")
IDS = [f"mvtec_ad/hazelnut/train/good/{i:03d}" for i in range(20)]


@pytest.fixture(scope="module")
def built():
    support = np.random.default_rng(0).standard_normal((2000, 64)).astype(np.float16)
    return support, *build_banks(support, **KW, **KEYS, support_ids=IDS, device="cpu")


@pytest.fixture
def saved(built, tmp_path):
    _, banks, coreset = built
    return save_banks(banks, coreset, tmp_path)


# --- Pratyush's tests, on the new API ----------------------------------------------------------


def test_one_greedy_run_gives_all_four(built):
    support, banks, coreset = built
    assert set(banks) == set(SETTINGS)
    sizes = {s: b.info["coreset_size"] for s, b in banks.items()}
    assert sizes["m100"] == 2000 and sizes["m10"] == 200 and sizes["m1"] == 20
    assert 2 <= sizes["aso"] <= 200
    assert np.array_equal(banks["m100"].features, support)


def test_m1_is_the_first_tenth_of_m10(built):
    support, banks, coreset = built
    assert np.array_equal(banks["m1"].features, banks["m10"].features[:20])
    assert np.array_equal(banks["m10"].features, support[coreset.order[:200]])
    k = banks["aso"].info["coreset_size"]
    assert np.array_equal(banks["aso"].features, banks["m10"].features[:k])


def test_info_and_sizes(built):
    _, banks, coreset = built
    info = banks["m10"].info
    assert list(info) == INFO_KEYS and info["input_size"] == [224, 224]
    assert info["setting"] == "m10" and info["bank_mb"] == round(200 * 64 * 4 / 2**20, 2)
    assert banks["m100"].setup_s == 0 and banks["m10"].setup_s >= banks["m1"].setup_s
    assert banks["m10"].setup_s == coreset.setup_s(200)
    assert len({b.info["config_hash"] for b in banks.values()}) == 4  # one hash per setting
    meta = banks["m1"].meta
    assert meta["k"] == {
        "m100": 2000,
        "m10": 200,
        "m1": 20,
        "aso": banks["aso"].info["coreset_size"],
    }
    assert meta["support_ids"] == IDS and meta["patches_per_image"] == 100
    assert meta["greedy"]["device"] == "cpu" and meta["greedy"]["method"] == "matvec"
    assert meta["greedy"]["k10"] == 200 and meta["rounding"] == "int"
    assert meta["feature_key"] == KEYS["feature_key"] and meta["layout_version"] == 2


def test_save_and_reload_identical(built, saved, tmp_path):
    _, banks, coreset = built
    assert saved["m1"] == tmp_path / "banks/mvtec_ad/hazelnut/m1/seed20260801"
    for setting, bank in banks.items():
        again = load_bank(saved[setting])
        assert again.info == bank.info and again.meta == bank.meta
        assert np.array_equal(again.features, bank.features)
        assert again.features.dtype == np.float16
        assert (again.setup_s, again.coreset_fraction) == (bank.setup_s, bank.coreset_fraction)
    body = json.loads((saved["m10"] / "bank.json").read_text())
    assert body["schema_version"] == 1 and "device" not in body
    g = load_greedy(saved["m10"])
    assert np.array_equal(g["order"], coreset.order) and np.array_equal(
        g["seconds"], coreset.seconds
    )
    assert np.array_equal(g["d"], coreset.d) and g["d"][0] == np.inf
    with pytest.raises(FileNotFoundError, match="m10"):
        load_greedy(saved["m1"])


def test_bad_bank_folders_are_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_bank_json(tmp_path)
    (tmp_path / "bank.json").write_text(json.dumps({"schema_version": 9}))
    with pytest.raises(ValueError, match="schema_version"):
        read_bank_json(tmp_path)


# --- Sizes, one run, ASO -----------------------------------------------------------------------


def test_sizes_use_int():
    assert setting_sizes(125_440) == {"m10": 12_544, "m1": 1_254}
    assert setting_sizes(156_800) == {"m10": 15_680, "m1": 1_568}
    assert setting_sizes(307_200) == {"m10": 30_720, "m1": 3_072}
    assert setting_sizes(99)["m1"] == 1 and setting_sizes(5) == {"m10": 1, "m1": 1}
    assert setting_sizes(1_999)["m10"] == 199  # round() would give 200


def test_exactly_one_greedy_run(monkeypatch):
    calls = []
    real = B.greedy_coreset

    def counting(features, k, **kw):
        calls.append(k)
        return real(features, k, **kw)

    monkeypatch.setattr(B, "greedy_coreset", counting)
    support = np.random.default_rng(1).standard_normal((1000, 16)).astype(np.float32)
    build_banks(support, **KW, device="cpu")
    assert calls == [100]


def test_aso_bank(built, saved):
    support, banks, coreset = built
    b = banks["aso"]
    k = b.info["coreset_size"]
    assert k == aso(coreset.d, n_total=len(support)).k and 2 <= k <= 200
    assert b.setup_s == coreset.setup_s(k) and b.meta["aso_search_s"] == coreset.seconds[199]
    assert b.meta["aso"] == b.aso.summary() and b.meta["aso"]["normalisation"] == "minmax"
    curve = saved["aso"] / "aso_curve.csv"
    lines = curve.read_text().splitlines()
    assert len(lines) == 201 and lines[k].endswith(",1")
    assert json.loads((saved["aso"] / "aso_curve.json").read_text()) == b.aso.summary()
    assert not (saved["m1"] / "aso_curve.csv").exists() and (saved["m10"] / "greedy.npz").exists()


# --- config_hash -------------------------------------------------------------------------------


def _hashes(**changes):
    kw = dict(KEYS, greedy=None, aso_normalisation=None)
    kw.update(changes)
    pre = kw.pop("preprocess", "patchcore")
    return {
        s: config_hash(c) for s, c in bank_configs("mvtec_ad", "hazelnut", 1, pre, **kw).items()
    }


@pytest.mark.parametrize(
    "change, affected",
    [
        ({"aso_normalisation": "d10"}, {"aso"}),
        ({"manifest_sha256": "b" * 64}, set(SETTINGS)),
        ({"feature_key": "patchcore-other"}, set(SETTINGS)),
        ({"preprocess": "deng"}, set(SETTINGS)),
        ({"greedy": {"projection_dim": 64, "method": "matvec"}}, {"m10", "m1", "aso"}),
        ({"greedy": {"projection_dim": 128, "method": "direct"}}, {"m10", "m1", "aso"}),
    ],
)
def test_hash_changes_only_the_expected_settings(change, affected):
    base, other = _hashes(), _hashes(**change)
    assert {s for s in SETTINGS if base[s] != other[s]} == affected


def test_hash_is_stable_and_matches_the_banks(built):
    _, banks, _ = built
    assert _hashes() == _hashes()
    for s, b in banks.items():
        h = b.info["config_hash"]
        assert len(h) == 12 and all(c in "0123456789abcdef" for c in h)
        cfg = bank_config(KW["dataset"], KW["category"], KW["seed"], s, "patchcore", **KEYS)
        assert h == config_hash(cfg) == config_hash(b.meta["config"]) == b.meta["config_hash"]
    with pytest.raises(ValueError, match="setting"):
        bank_config("mvtec_ad", "hazelnut", 1, "m50", "patchcore", **KEYS)


# --- Atomic save -------------------------------------------------------------------------------


def _hidden(folder):
    return [p.name for p in folder.parent.iterdir() if p.name.startswith(".")]


def _with_hash(banks, h):
    return {
        s: Bank({**b.info, "config_hash": h}, b.features, b.setup_s, b.coreset_fraction,
                {**b.meta, "config_hash": h}, b.aso)
        for s, b in banks.items()
    }  # fmt: skip


def test_failed_save_leaves_the_old_folder_intact(built, saved, monkeypatch):
    _, banks, coreset = built
    before = {p.name: p.read_bytes() for p in saved["m10"].iterdir()}
    real = B._dump

    def failing(obj):
        if "schema_version" in obj:
            raise OSError("disk full")
        return real(obj)

    monkeypatch.setattr(B, "_dump", failing)
    with pytest.raises(OSError, match="disk full"):
        save_banks(banks, coreset, saved["m10"].parents[4])
    assert {p.name: p.read_bytes() for p in saved["m10"].iterdir()} == before
    assert _hidden(saved["m10"]) == [] and _hidden(saved["m100"]) == []


def test_resave_same_hash_and_force(built, saved):
    _, banks, coreset = built
    artifacts = saved["m10"].parents[4]
    save_banks(banks, coreset, artifacts)  # same hash: a rebuild
    (saved["m10"] / "stale.txt").write_text("old")
    other = _with_hash(banks, "0" * 12)
    with pytest.raises(FileExistsError, match=f"{banks['m100'].info['config_hash']}.*0{{12}}"):
        save_banks(other, coreset, artifacts)
    assert read_bank_json(saved["m10"])["config_hash"] == banks["m10"].info["config_hash"]
    save_banks(other, coreset, artifacts, force=True)
    assert read_bank_json(saved["m10"])["config_hash"] == "0" * 12
    assert not (saved["m10"] / "stale.txt").exists() and _hidden(saved["m10"]) == []
    assert load_bank(saved["aso"]).info["config_hash"] == "0" * 12


# --- Load validation ---------------------------------------------------------------------------


def _damage_meta(folder):
    (folder / "meta.json").unlink()


def _damage_length(folder):
    np.save(folder / "features.npy", np.load(folder / "features.npy")[:5])


def _damage_dtype(folder):
    np.save(folder / "features.npy", np.load(folder / "features.npy").astype(np.float32))


def _damage_setting(folder):
    body = json.loads((folder / "bank.json").read_text())
    (folder / "bank.json").write_text(json.dumps({**body, "setting": "m1"}))


@pytest.mark.parametrize(
    "damage, match",
    [
        (_damage_meta, "meta.json"),
        (_damage_length, "rows"),
        (_damage_dtype, "float16"),
        (_damage_setting, "folder path"),
    ],
)
def test_load_validation(saved, damage, match):
    damage(saved["m10"])
    with pytest.raises(ValueError, match=match):
        load_bank(saved["m10"])


def test_missing_folder_or_bank_json(saved, tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bank(tmp_path / "nowhere")
    (saved["m1"] / "bank.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_bank(saved["m1"])


def test_build_banks_rejects_bad_support():
    for bad in (np.zeros(5, np.float32), np.zeros((0, 4), np.float32), np.zeros((4, 2), int)):
        with pytest.raises(ValueError, match="support"):
            build_banks(bad, **KW, device="cpu")
    with pytest.raises(ValueError, match="evenly"):
        build_banks(np.ones((10, 2), np.float32), **KW, support_ids=["a", "b", "c"], device="cpu")


def test_detector_fixture_call_still_works(tmp_path):
    # #83's tests/test_detector.py fixture, verbatim (default device).
    support = np.random.default_rng(2).standard_normal((800, 32)).astype(np.float32)
    banks, coreset = build_banks(
        support, dataset="mvtec_ad", category="hazelnut", seed=1, preprocess="patchcore"
    )
    paths = save_banks(banks, coreset, tmp_path)
    for s in SETTINGS:
        assert list(read_bank_json(paths[s])) == INFO_KEYS
        assert (paths[s] / "features.npy").is_file()
    assert load_bank(paths["m100"]).meta["manifest_sha256"] is None


# --- Real-bank helpers on a tiny fake dataset --------------------------------------------------


class RandomExtractor:
    """(B, 784, 1024) float32, random but fixed per image (seeded by its pixels)."""

    def __call__(self, images):
        return np.stack(
            [
                np.random.default_rng(int(np.asarray(im).sum())).standard_normal((784, 1024))
                for im in images
            ]
        ).astype(np.float32)


@pytest.fixture
def fake(tmp_path):
    data, art = tmp_path / "data", tmp_path / "art"
    make_mvtec(data, "nut", train=10, good=2)
    for k, png in enumerate(sorted(data.rglob("*.png"))):
        Image.new("L", (40, 40), 5 + 7 * k).save(png)
    cfg = write_config(
        tmp_path / "m.yaml",
        "mvtec_ad",
        {"nut": {"train_good": 10, "test_good": 2, "test_defect": 3}},
        {"nut": {"support": 4, "calib": 3, "eval_normal": 2}},
        seeds=[1, 2],
    )
    common = ["--dataset", "mvtec_ad", "--data-dir", str(data), "--config", str(cfg)]
    assert cli.main(["splits", *common, "--out-dir", str(art / "splits")]) == 0

    def cache(features_dir=tmp_path / "features"):
        return FeatureCache(
            "patchcore", data_dir=data, features_dir=features_dir, device="cpu",
            extractor=RandomExtractor(), config={"test": "random"},
        )  # fmt: skip

    return {"data": data, "art": art, "cfg": cfg, "common": common, "cache": cache}


def test_support_features(fake):
    cache = fake["cache"]()
    s = support_features("mvtec_ad", "nut", 1, cache=cache, artifacts_dir=fake["art"],
                         config_path=fake["cfg"])  # fmt: skip
    manifest = splits.manifest_path(fake["art"], "mvtec_ad", "nut", 1)
    rows = [r for r in splits.read_manifest(manifest) if r["role"] == "support"]
    assert s.image_ids == [r["image_id"] for r in rows] and len(s.image_ids) == 4
    assert s.manifest_sha256 == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert s.patches_per_image == 784 and s.features.shape == (4 * 784, 1024)
    assert s.features.dtype == np.float16 and s.feature_key == cache.root.name
    first = cache.get_features(s.image_ids[:1])[0]
    assert np.array_equal(s.features[:784], first)  # image by image, in manifest order
    with pytest.raises(FileNotFoundError, match="make splits"):
        support_features("mvtec_ad", "nut", 9, cache=cache, artifacts_dir=fake["art"],
                         config_path=fake["cfg"])  # fmt: skip


def test_cli_banks_writes_four_folders_then_skips(fake, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_feature_cache", lambda preset, args, data_dir: fake["cache"]())
    argv = ["banks", *fake["common"], "--artifacts", str(fake["art"]), "--seed", "1",
            "--device", "cpu"]  # fmt: skip
    capsys.readouterr()
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    root = fake["art"] / "banks/mvtec_ad/nut"
    assert sorted(p.name for p in root.iterdir()) == sorted(SETTINGS)
    for s in SETTINGS:
        b = load_bank(root / s / "seed1")
        assert b.meta["patches_per_image"] == 784 and len(b.meta["support_ids"]) == 4
        assert f"hash {b.info['config_hash']}" in out
    assert "aso_search_s" in out and "size   3,136" in out
    assert cli.main(argv) == 0
    assert "skipped" in capsys.readouterr().out
    assert cli.main([*argv, "--force"]) == 0
    assert "skipped" not in capsys.readouterr().out
