"""C3 detector on a tiny bank built from fake images (random backbone weights, CPU)."""

import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
from PIL import Image

import argus
from argus import detector as det_module
from argus.data.transforms import image_transform
from argus.features.backbone import Backbone
from argus.features.cache import FeatureCache, as_stored
from argus.features.patch_features import patch_features
from argus.memory.bank import build_banks, save_banks
from argus.scoring.patchcore import score_images

C3_KEYS = {
    "dataset",
    "category",
    "setting",
    "seed",
    "config_hash",
    "preprocess",
    "input_size",
    "coreset_size",
    "bank_mb",
    "device",
}


def _img(seed, defect=False):
    rng = np.random.default_rng(seed)
    a = np.kron(rng.normal(128, 12, (32, 32, 3)), np.ones((8, 8, 1)))
    if defect:
        a[146:186, 66:106] = (250, 30, 30)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


@pytest.fixture(scope="module")
def bank_dir(tmp_path_factory):
    old, det_module.BACKBONE_WEIGHTS = det_module.BACKBONE_WEIGHTS, None
    torch.manual_seed(0)
    net = det_module._backbone(None, "cpu")
    t = image_transform("patchcore")
    feats, _ = patch_features(net, torch.stack([t(_img(s)) for s in range(4)]))
    support = feats.reshape(-1, feats.shape[-1]).numpy()
    banks, coreset = build_banks(
        support, dataset="mvtec_ad", category="hazelnut", seed=1, preprocess="patchcore"
    )
    yield save_banks(banks, coreset, tmp_path_factory.mktemp("art"))
    det_module.BACKBONE_WEIGHTS = old


def test_c3_example_shape(bank_dir):
    det = argus.load_detector(bank_dir["m10"], device="cpu")
    assert set(det.info) == C3_KEYS and det.info["setting"] == "m10" and det.info["device"] == "cpu"
    score, heatmap = det.score(_img(10, defect=True))
    assert isinstance(score, float) and heatmap.shape == (224, 224) and heatmap.dtype == np.float32
    assert det.input_view(_img(10)).size == (224, 224)


def test_batch_matches_single_and_batch_size(bank_dir):
    det = argus.load_detector(bank_dir["m100"], device="cpu")
    images = [_img(11), _img(12, defect=True), _img(13)]
    s4, h4 = det.score_batch(images, batch_size=4)
    s1, h1 = det.score_batch(images, batch_size=1)
    assert s4.shape == (3,) and h4.shape == (3, 224, 224) and s4.dtype == np.float32
    assert np.allclose(s4, s1, rtol=1e-4, atol=1e-5) and np.allclose(h4, h1, atol=1e-4)
    assert det.score(images[1])[0] == pytest.approx(float(s1[1]), rel=1e-4)
    empty_s, empty_h = det.score_batch([])
    assert empty_s.shape == (0,) and empty_h.shape == (0, 224, 224)


def test_matches_the_pipeline_path(bank_dir):
    # C3 rule 1: the same code path as the pipeline (features rounded as the cache stores them,
    # then score_images) gives the same scores, here exactly.
    det = argus.load_detector(bank_dir["m10"], device="cpu")
    img = _img(14, defect=True)
    net = det_module._backbone(None, "cpu")
    feats, grid = patch_features(net, image_transform("patchcore")(img)[None])
    bank = torch.from_numpy(np.load(bank_dir["m10"] / "features.npy")).float()
    expected, maps = score_images(as_stored(feats), grid, bank, (224, 224))
    score, heatmap = det.score(img)
    assert score == float(expected[0]) and np.array_equal(heatmap, maps[0])


def test_defect_scores_higher_and_banks_share_the_backbone(bank_dir):
    a = argus.load_detector(bank_dir["m100"], device="cpu")
    b = argus.load_detector(bank_dir["m1"], device="cpu")
    assert a._net is b._net
    assert a.score(_img(20, defect=True))[0] > a.score(_img(20))[0]


def test_missing_or_bad_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        argus.load_detector(tmp_path / "nope")
    with pytest.raises(FileNotFoundError):
        argus.load_detector(tmp_path)
    (tmp_path / "bank.json").write_text('{"schema_version": 2}')
    with pytest.raises(ValueError):
        argus.load_detector(tmp_path)


def test_import_argus_stays_light():
    assert "Backbone" not in dir(argus) and callable(argus.load_detector)
    assert isinstance(Backbone, type)


# --- A2.5 review: rule 1 against the cache, as_stored, rules 2-4, validation, exports -------


def test_rule1_against_the_feature_cache(bank_dir, tmp_path):
    # A2.6 scores from the float16 feature cache; the detector must give the same scores.
    net = det_module._backbone(None, "cpu")
    t = image_transform("patchcore")

    def extract(images):
        return patch_features(net, torch.stack([t(im) for im in images]))[0].numpy()

    ids = []
    for i, (seed, defect) in enumerate([(30, False), (31, True), (32, False), (33, True)]):
        image_id = f"mvtec_ad/hazelnut/train/good/{i:03d}"
        (tmp_path / "data" / image_id).parent.mkdir(parents=True, exist_ok=True)
        _img(seed, defect).save(tmp_path / "data" / f"{image_id}.png")
        ids.append(image_id)
    cache = FeatureCache(
        "patchcore", data_dir=tmp_path / "data", features_dir=tmp_path / "features",
        device="cpu", extractor=extract, config={"test": "detector"},
    )  # fmt: skip
    cached = torch.from_numpy(cache.get_features(ids))  # (4, 784, 1024) float16
    images = [Image.open(tmp_path / "data" / f"{i}.png") for i in ids]
    for setting in ("m100", "m10", "m1", "aso"):
        det = argus.load_detector(bank_dir[setting], device="cpu")
        bank = torch.from_numpy(np.load(bank_dir[setting] / "features.npy")).float()
        pipe_s, pipe_m = score_images(cached, (28, 28), bank, (224, 224))
        s, m = det.score_batch(images)
        np.testing.assert_allclose(s, pipe_s, rtol=1e-4, atol=1e-5)  # C3 rule 1
        assert np.array_equal(s, pipe_s) and np.array_equal(m, pipe_m)  # same device: exact
    # Without as_stored, fresh float32 features give different scores.
    fresh_s, _ = score_images(torch.from_numpy(extract(images)), (28, 28), bank, (224, 224))
    assert not np.array_equal(fresh_s, s)


def test_as_stored():
    x = torch.randn(2, 5, 7) * 10
    y = as_stored(x)
    assert y.dtype == torch.float32 and torch.equal(y, y.half().float())
    assert torch.equal(y, torch.from_numpy(x.numpy().astype(np.float16)).float())  # = cache
    for bad in (1e5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="float16"):
            as_stored(torch.full((1, 3), bad))


def test_greyscale_and_rgba_input(bank_dir):
    det = argus.load_detector(bank_dir["m10"], device="cpu")
    grey = _img(40, defect=True).convert("L")
    s_l, h_l = det.score(grey)
    s_rgb, h_rgb = det.score(grey.convert("RGB"))
    assert s_l == s_rgb and np.array_equal(h_l, h_rgb)
    s_a, h_a = det.score(_img(41).convert("RGBA"))
    assert isinstance(s_a, float) and h_a.shape == (224, 224)
    assert det.input_view(grey).mode == "RGB"


def test_batch_sizes_give_identical_results(bank_dir):
    det = argus.load_detector(bank_dir["m1"], device="cpu")
    images = [_img(50 + i, defect=i % 2 == 1) for i in range(5)]
    ref_s, ref_m = det.score_batch(images, batch_size=5)
    for bs in (1, 2, 16):
        s, m = det.score_batch(images, batch_size=bs)
        np.testing.assert_allclose(s, ref_s, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(m, ref_m, atol=1e-5)


def test_no_side_effects(bank_dir):
    folder = bank_dir["m10"]
    files = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
    det = argus.load_detector(folder, device="cpu")
    bank = det._bank.clone()
    img = _img(60, defect=True)
    before = img.tobytes()
    det.score(img)
    det.score_batch([img, img], batch_size=1)
    det.input_view(img)
    assert torch.equal(det._bank, bank) and img.tobytes() == before
    assert {p.name: p.stat().st_mtime_ns for p in folder.iterdir()} == files


def test_validation(bank_dir, tmp_path):
    det = argus.load_detector(bank_dir["m1"], device="cpu")
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="batch_size"):
            det.score_batch([_img(1)], batch_size=bad)
    with pytest.raises(TypeError, match=r"images\[1\]"):
        det.score_batch([_img(1), np.zeros((8, 8, 3))])
    with pytest.raises(TypeError, match="list of PIL images"):
        det.score_batch(_img(1))
    with pytest.raises(TypeError):
        det.score("image.png")
    for damage in ("length", "dtype"):
        copy = tmp_path / damage / "banks/mvtec_ad/hazelnut/m1/seed1"
        shutil.copytree(bank_dir["m1"], copy)
        feats = np.load(copy / "features.npy")
        np.save(
            copy / "features.npy", feats[:3] if damage == "length" else feats.astype(np.float32)
        )
        with pytest.raises(ValueError, match="features.npy"):
            argus.load_detector(copy, device="cpu")


def test_one_backbone_per_normalised_device():
    assert det_module._backbone(None, torch.device("cpu")) is det_module._backbone(None, "cpu")
    assert det_module._device_key("mps:0") == det_module._device_key("mps") == "mps"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_cuda_and_cuda0_share_a_backbone():
    assert det_module._backbone(None, "cuda") is det_module._backbone(None, "cuda:0")


def test_exports_and_import_without_torch():
    from argus import Detector, load_detector

    assert load_detector is det_module.load_detector and Detector is det_module.Detector
    assert "load_detector" in dir(argus) and "Detector" in dir(argus)
    code = "import argus, sys; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
