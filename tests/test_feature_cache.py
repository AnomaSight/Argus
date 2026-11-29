"""Per-image feature cache (A1.4): no recomputation, the key, validation, writers, CLI."""

import json
import logging
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from PIL import Image

from argus import cli
from argus.data import splits
from argus.data import transforms as T
from argus.features import cache as C
from argus.features.cache import (
    BACKBONE_CONFIG,
    FeatureCache,
    backbone_extractor,
    feature_config,
    folder_name,
)
from argus.utils import config as paths
from tests.conftest import make_mvtec, write_config

TEST_CONFIG = {"test": "counting"}
P224, P256 = 784, 1024


def _images(root, n, prefix="mvtec_ad/hazelnut/train/good"):
    ids = []
    for i in range(n):
        image_id = f"{prefix}/{i:03d}"
        (root / image_id).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 48), (i * 20, 100, 50)).save(root / f"{image_id}.png")
        ids.append(image_id)
    return ids


class CountingExtractor:
    """(B, P, 1024) float32 filled with each image's mean value; counts images seen."""

    def __init__(self, patches=P224, fill=None, delay=0.0):
        self.images_seen, self.patches, self.fill, self.delay = 0, patches, fill, delay
        self.lock = threading.Lock()

    def __call__(self, images):
        with self.lock:
            self.images_seen += len(images)
        time.sleep(self.delay)
        out = np.stack(
            [np.full((self.patches, 1024), np.asarray(im).mean(), np.float32) for im in images]
        )
        if self.fill is not None:
            out[:, 0, 0] = self.fill
        return out


def _cache(tmp_path, ex=None, preset="patchcore", **kw):
    kw.setdefault("config", TEST_CONFIG)
    return FeatureCache(
        preset,
        data_dir=tmp_path / "data",
        features_dir=tmp_path / "features",
        device="cpu",
        extractor=ex or CountingExtractor(P224 if preset == "patchcore" else P256),
        **kw,
    )


# --- Pratyush's tests, on the new constructor ---------------------------------------------


def test_second_run_does_no_cnn_passes(tmp_path):
    ids = _images(tmp_path / "data", 5)
    ex = CountingExtractor()
    cache = _cache(tmp_path, ex, batch_size=2)
    first = cache.get_features(ids)
    assert ex.images_seen == 5 and (cache.hits, cache.misses) == (0, 5)
    again = _cache(tmp_path, ex).get_features(ids)
    assert ex.images_seen == 5  # nothing recomputed
    assert first.dtype == np.float16 and np.array_equal(first, again)


def test_only_missing_images_are_computed(tmp_path):
    ids = _images(tmp_path / "data", 4)
    ex = CountingExtractor()
    cache = _cache(tmp_path, ex)
    cache.get_features(ids[:2])
    out = cache.get_features(ids + ids[:1])  # duplicates allowed, returned in order
    assert ex.images_seen == 4 and (cache.hits, cache.misses) == (2, 4)
    assert np.array_equal(out[4], out[0]) and not np.array_equal(out[1], out[0])


def test_presets_and_backbones_get_separate_folders():
    real = folder_name("patchcore", feature_config("patchcore"))
    assert real != folder_name("deng", feature_config("deng"))
    assert real != folder_name("patchcore", feature_config("patchcore", weights=None))
    assert real.startswith("patchcore-") and len(real) == len("patchcore-") + 12


def test_cached_features_equal_fresh_ones_exactly_in_float16(tmp_path):
    torch.manual_seed(0)
    ids = _images(tmp_path / "data", 2)
    extract = backbone_extractor("patchcore", device="cpu", weights=None)
    fresh = extract([Image.open(tmp_path / "data" / f"{i}.png").convert("RGB") for i in ids])
    cfg = feature_config("patchcore", weights=None)
    cached = _cache(tmp_path, extract, config=cfg).get_features(ids)
    assert cached.shape == (2, P224, 1024) and cached.dtype == np.float16
    assert np.array_equal(cached, fresh.astype(np.float16))


# --- The key --------------------------------------------------------------------------------


def test_key_follows_the_real_configuration(monkeypatch):
    base = folder_name("patchcore", feature_config("patchcore"))
    assert base == folder_name("patchcore", feature_config("patchcore"))  # deterministic
    with monkeypatch.context() as m:
        m.setitem(T.PRESETS, "patchcore", T.Preset(resize=320, crop=224))
        assert folder_name("patchcore", feature_config("patchcore")) != base
    with monkeypatch.context() as m:
        m.setattr(C, "DIM", 512)
        assert folder_name("patchcore", feature_config("patchcore")) != base
    with monkeypatch.context() as m:
        m.setattr(C, "FEATURE_VERSION", C.FEATURE_VERSION + 1)
        assert folder_name("patchcore", feature_config("patchcore")) != base
    assert folder_name("patchcore", feature_config("patchcore", weights=None)) != base
    assert folder_name("patchcore", feature_config("patchcore")) == base  # restored


def test_backbone_config_is_a_stable_string():
    assert isinstance(BACKBONE_CONFIG, str)
    part = json.loads(BACKBONE_CONFIG)
    assert part["weights"] == "IMAGENET1K_V1" and part["dim"] == 1024 and "preset" not in part
    assert part["weights_url"].endswith(".pth")
    other = subprocess.run(
        [sys.executable, "-c", "from argus.features.cache import BACKBONE_CONFIG as B; print(B)"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert other.stdout.strip() == BACKBONE_CONFIG  # same in a fresh process


def test_config_file_mismatch_raises(tmp_path):
    ids = _images(tmp_path / "data", 1)
    cache = _cache(tmp_path)
    cache.get_features(ids)
    cfg_file = cache.root / "config.json"
    doc = json.loads(cfg_file.read_text())
    assert doc["config"] == TEST_CONFIG and doc["written_by"] == ["injected extractor"]
    doc["config"]["test"] = "edited"
    cfg_file.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match=r"does not match.*differs in: test"):
        _cache(tmp_path)


def test_real_config_json_records_the_writing_device(tmp_path):
    torch.manual_seed(0)
    ids = _images(tmp_path / "data", 1)
    extract = backbone_extractor("patchcore", device="cpu", weights=None)
    cache = _cache(tmp_path, extract, config=feature_config("patchcore", weights=None))
    cache.get_features(ids)
    doc = json.loads((cache.root / "config.json").read_text())
    assert doc["written_by"] == ["cpu"] and doc["config"]["weights"] is None
    assert doc["config"]["geometry"] == {"resize": 256, "crop": 224}


def test_no_key_without_a_config(tmp_path):
    with pytest.raises(ValueError, match="needs its own config"):
        FeatureCache("patchcore", features_dir=tmp_path, extractor=CountingExtractor())
    with pytest.raises(ValueError, match="cannot use the real feature_config"):
        FeatureCache(
            "patchcore",
            features_dir=tmp_path,
            extractor=CountingExtractor(),
            config=feature_config("patchcore"),
        )
    with pytest.raises(ValueError, match="only for an injected extractor"):
        FeatureCache("patchcore", features_dir=tmp_path, config=TEST_CONFIG)
    real = FeatureCache("patchcore", features_dir=tmp_path, device="cpu")  # builds no CNN yet
    rand = _cache(tmp_path, config=feature_config("patchcore", weights=None))
    assert real.root != rand.root and real.root.parent == tmp_path


# --- Validation -----------------------------------------------------------------------------


@pytest.mark.parametrize("damage", ["shape", "dtype", "nan", "truncated", "garbage"])
def test_bad_files_raise_on_load(tmp_path, damage):
    ids = _images(tmp_path / "data", 1)
    cache = _cache(tmp_path)
    cache.get_features(ids)
    path = cache.path(ids[0])
    good = path.read_bytes()
    if damage == "shape":
        np.save(path, np.zeros((P256, 1024), np.float16))  # a 256-input file under a 224 key
    elif damage == "dtype":
        np.save(path, np.zeros((P224, 1024), np.float32))
    elif damage == "nan":
        a = np.load(path)
        a[3, 5] = np.nan
        np.save(path, a)
    elif damage == "truncated":
        path.write_bytes(good[: len(good) // 2])  # e.g. an interrupted Drive sync
    else:
        path.write_bytes(b"not a numpy file")
    with pytest.raises(ValueError, match=str(path).replace("\\", "\\\\") + ".*delete it"):
        _cache(tmp_path).get_features(ids)


@pytest.mark.parametrize(
    "bad, match",
    [
        (np.nan, r"NaN or inf for \['mvtec_ad/hazelnut/train/good/000', .*nothing written"),
        (np.inf, r"NaN or inf for \[.*nothing written"),
        (1e6, r"overflow float16; nothing written"),  # finite in float32, inf in float16
    ],
)
def test_non_finite_output_is_not_written(tmp_path, bad, match):
    ids = _images(tmp_path / "data", 2)
    cache = _cache(tmp_path, CountingExtractor(fill=bad))
    with pytest.raises(ValueError, match=match):
        cache.get_features(ids)
    assert not list((tmp_path / "features").rglob("*.npy"))
    assert not list((tmp_path / "features").rglob("*.tmp"))


def test_wrong_extractor_shape_is_rejected(tmp_path):
    ids = _images(tmp_path / "data", 1)
    with pytest.raises(ValueError, match=r"expected \(1, 784, 1024\)"):
        _cache(tmp_path, CountingExtractor(patches=10)).get_features(ids)


# --- Writers, edge cases --------------------------------------------------------------------


def test_concurrent_writers_leave_valid_files(tmp_path):
    ids = _images(tmp_path / "data", 6)
    a = _cache(tmp_path, CountingExtractor(delay=0.01), batch_size=2)
    b = _cache(tmp_path, CountingExtractor(delay=0.01), batch_size=3)
    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(lambda c: c.get_features(ids), [a, b, a, b]))
    for r in results[1:]:
        assert np.array_equal(r, results[0])
    assert not list((tmp_path / "features").rglob("*.tmp"))
    assert np.array_equal(_cache(tmp_path).get_features(ids), results[0])


@pytest.mark.parametrize("preset, patches", [("patchcore", P224), ("deng", P256)])
def test_empty_list(tmp_path, preset, patches):
    out = _cache(tmp_path, preset=preset).get_features([])
    assert out.shape == (0, patches, 1024) and out.dtype == np.float16


def test_duplicates_paths_and_missing_images(tmp_path):
    data = tmp_path / "data"
    (data / "elsewhere").mkdir(parents=True)
    for name, colour in (("a.png", 10), ("b.png", 200)):
        Image.new("RGB", (32, 32), (colour,) * 3).save(data / "elsewhere" / name)
    ex = CountingExtractor()
    cache = _cache(tmp_path, ex)
    out = cache.get_features(
        ["id/a", "id/b", "id/a"], ["elsewhere/a.png", "elsewhere/b.png"] * 1 + ["elsewhere/a.png"]
    )
    assert ex.images_seen == 2 and out[0, 0, 0] == 10 and out[1, 0, 0] == 200
    assert np.array_equal(out[2], out[0])
    with pytest.raises(FileNotFoundError, match=r"'id/c' not found at .*missing\.png"):
        cache.get_features(["id/c"], ["missing.png"])
    with pytest.raises(FileNotFoundError, match="'mvtec_ad/x/000' not found"):
        cache.get_features(["mvtec_ad/x/000"])
    with pytest.raises(ValueError, match="2 paths for 1"):
        cache.get_features(["id/a"], ["a", "b"])


def test_stats_and_logging(tmp_path, caplog):
    ids = _images(tmp_path / "data", 3)
    cache = _cache(tmp_path)
    with caplog.at_level(logging.INFO, logger="argus.features.cache"):
        cache.get_features(ids[:2])
    assert any(
        "0 hits, 2 computed" in r.message and r.levelno == logging.INFO for r in caplog.records
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="argus.features.cache"):
        cache.get_features(ids[:2])  # all hits: DEBUG only
    assert not caplog.records
    cache.get_features(ids)
    st = cache.stats()
    assert (st["hits"], st["misses"], st["files"]) == (4, 3, 3)  # 0+2+2 hits, 2+0+1 misses
    assert st["size_bytes"] > 3 * P224 * 1024 * 2 and st["images_per_s"] > 0
    (cache.root / "mvtec_ad" / ".stray.npy.x.tmp").write_bytes(b"x" * 10_000)
    assert cache.stats()["size_bytes"] == st["size_bytes"]  # temporary files are ignored


def test_batch_size_defaults(tmp_path):
    assert _cache(tmp_path).batch_size == 4  # CPU
    assert _cache(tmp_path, batch_size=7).batch_size == 7


@pytest.mark.parametrize("workers", [0, 4])
def test_serial_and_threaded_loading_agree(tmp_path, workers):
    ids = _images(tmp_path / "data", 7)
    out = _cache(tmp_path, workers=workers, batch_size=3).get_features(ids)
    ref = np.stack(
        [
            np.full(
                (P224, 1024),
                np.asarray(Image.open(tmp_path / "data" / f"{i}.png").convert("RGB")).mean(),
                np.float16,
            )
            for i in ids
        ]
    )
    assert np.array_equal(out, ref)


def test_features_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("ARGUS_FEATURES_DIR", raising=False)
    monkeypatch.delenv("ARGUS_ARTIFACTS_DIR", raising=False)
    assert paths.features_dir() == paths.REPO_ROOT / "artifacts" / "features"
    monkeypatch.setenv("ARGUS_ARTIFACTS_DIR", str(tmp_path / "art"))
    assert paths.features_dir() == tmp_path / "art" / "features"
    monkeypatch.setenv("ARGUS_FEATURES_DIR", str(tmp_path / "feat"))
    assert paths.features_dir() == tmp_path / "feat"
    monkeypatch.setenv("ARGUS_FEATURES_DIR", "local/features")
    assert paths.features_dir() == paths.REPO_ROOT / "local" / "features"


# --- CLI ------------------------------------------------------------------------------------


def test_cli_fills_the_union_then_computes_nothing(tmp_path, capsys, monkeypatch):
    data = tmp_path / "data"
    make_mvtec(data, "nut", train=10, good=2)
    for k, png in enumerate(sorted(data.rglob("*.png"))):  # real pixels instead of fake bytes
        Image.new("L", (40, 40), 5 + 7 * k).save(png)
    cfg = write_config(
        tmp_path / "m.yaml",
        "mvtec_ad",
        {"nut": {"train_good": 10, "test_good": 2, "test_defect": 3}},
        {"nut": {"support": 4, "calib": 3, "eval_normal": 2}},  # 1 of 10 goods unused
        seeds=[1, 2],
    )
    split_dir = tmp_path / "splits"
    common = ["--dataset", "mvtec_ad", "--data-dir", str(data), "--config", str(cfg)]
    assert cli.main(["splits", *common, "--out-dir", str(split_dir)]) == 0
    union = set()
    for seed in (1, 2):
        union |= {
            r["image_id"]
            for r in splits.read_manifest(split_dir / "mvtec_ad/nut" / f"seed{seed}.csv")
        }
    ex = CountingExtractor()

    def fake_cache(preset, args, data_dir):
        assert preset == "patchcore" and args.device == "auto"
        return FeatureCache(
            preset, data_dir=data_dir, features_dir=args.features_dir, device="cpu",
            extractor=ex, config=TEST_CONFIG,
        )  # fmt: skip

    monkeypatch.setattr(cli, "_feature_cache", fake_cache)
    argv = [
        "features",
        *common,
        "--splits-dir",
        str(split_dir),
        "--features-dir",
        str(tmp_path / "f"),
    ]
    capsys.readouterr()
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert f"{len(union)} unique images, hits 0, computed {len(union)}" in out
    assert ex.images_seen == len(union) == 15  # 5 test images + the goods either seed drew
    assert cli.main([*argv, "--check", "3"]) == 0
    out = capsys.readouterr().out
    assert "hits 15, computed 0" in out and "check 3 images: 3 bit-identical" in out
    assert ex.images_seen == len(union) + 3  # --check recomputes without writing
    assert cli.main([*argv, "--seeds", "9"]) == 1  # no manifest for seed 9
    assert "run `make splits` first" in capsys.readouterr().err


def test_check_allows_one_float16_step_only(tmp_path):
    ids = _images(tmp_path / "data", 2)
    cache = _cache(tmp_path)
    cache.get_features(ids)
    r = cache.check(ids)
    assert r["images"] == 2 and r["exact"] == 2 and r["ok"] and r["max_abs"] == 0
    path = cache.path(ids[0])
    a = np.load(path)
    up = np.float16(np.inf)
    a[0, 0] = np.nextafter(a[0, 0], up)  # one step: another device's rounding
    np.save(path, a)
    r = cache.check(ids)
    assert r["exact"] == 1 and r["ok"] and r["max_steps"] == 1
    a[0, 0] = np.nextafter(np.nextafter(a[0, 0], up), up)  # three steps from fresh
    np.save(path, a)
    assert not cache.check(ids)["ok"]
