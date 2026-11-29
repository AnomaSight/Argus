"""PatchCore scoring and heatmaps (A2.4): k = 1 scores, official heatmap parity, Eq. 7, paste."""

import inspect

import numpy as np
import pytest
import torch
from PIL import Image

from argus.data.transforms import get_preset, image_transform, input_size
from argus.features.backbone import Backbone
from argus.features.patch_features import patch_features
from argus.scoring import heatmap as H
from argus.scoring.heatmap import heatmaps
from argus.scoring.patchcore import score_images, score_patches
from tests._patchcore_reference import RescaleSegmentor


@pytest.fixture(scope="module")
def backbone():
    torch.manual_seed(0)
    return Backbone(weights=None)


def _texture(seed, size=256):
    rng = np.random.default_rng(seed)
    base = rng.normal(128, 12, (size // 8, size // 8, 3))
    img = np.kron(base, np.ones((8, 8, 1)))  # blocky texture, like a surface
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


def _features(backbone, arrays, preset="patchcore"):
    t = image_transform(preset)
    x = torch.stack([t(Image.fromarray(a)) for a in arrays])
    return patch_features(backbone, x)


def raw_box(preset, raw_hw, top, left, side):
    """An input-frame square -> the raw-pixel box (r0, r1, c0, c1) through the preset's
    resize and centre crop (argus.data.transforms geometry)."""
    p, (h, w) = get_preset(preset), raw_hw
    if isinstance(p.resize, int):
        s = p.resize / min(h, w)
        sy = sx = s
        rh, rw = (p.resize, int(p.resize * w / h)) if h <= w else (int(p.resize * h / w), p.resize)
    else:
        rh, rw = p.resize
        sy, sx = rh / h, rw / w
    oy = int(round((rh - p.crop) / 2.0)) if p.crop else 0
    ox = int(round((rw - p.crop) / 2.0)) if p.crop else 0
    return (
        round((top + oy) / sy),
        round((top + side + oy) / sy),
        round((left + ox) / sx),
        round((left + side + ox) / sx),
    )


# --- Pratyush's tests, tightened ---------------------------------------------------------------


def test_image_identical_to_support_scores_zero(backbone):
    support = [_texture(s) for s in range(3)]
    feats, _ = _features(backbone, support)
    bank = feats.reshape(-1, feats.shape[-1])
    image, patch = score_patches(feats[1:2], bank)
    assert image.item() == 0 and torch.all(patch == 0)  # exactly 0, even with random weights


@pytest.mark.parametrize("preset, top, left", [("patchcore", 130, 66), ("deng", 150, 90)])
def test_pasted_defect_is_hottest_inside_the_paste(backbone, preset, top, left):
    side = 32
    support = [_texture(s) for s in range(4)]
    feats, grid = _features(backbone, support, preset)
    bank = feats.reshape(-1, feats.shape[-1])
    test = _texture(10)
    r0, r1, c0, c1 = raw_box(preset, test.shape[:2], top, left, side)
    test[r0:r1, c0:c1] = (250, 30, 30)
    t_feats, _ = _features(backbone, [test], preset)
    image, patch = score_patches(t_feats, bank)
    size = input_size(preset)
    hm = heatmaps(patch, grid, size)[0]
    r, c = np.unravel_index(np.argmax(hm), hm.shape)
    assert top <= r < top + side and left <= c < left + side, (r, c)  # no margin needed
    assert hm.shape == size and hm.dtype == np.float32
    assert hm.max() <= image.item() + 1e-5  # smoothing keeps the heatmap below the score


def test_score_is_max_patch_distance():
    torch.manual_seed(1)
    bank, feats = torch.randn(50, 8), torch.randn(2, 6, 8)
    image, patch = score_patches(feats, bank)
    assert torch.allclose(image, patch.max(dim=1).values)
    ref = torch.cdist(feats.double(), bank.double()).min(dim=-1).values
    assert torch.allclose(patch.double(), ref, atol=1e-6)


def test_heatmap_upsamples_a_constant_to_the_same_constant():
    hm = heatmaps(torch.full((1, 784), 2.5), (28, 28), (224, 224))
    assert np.allclose(hm, 2.5, atol=1e-5)


# --- Heatmaps against the official RescaleSegmentor --------------------------------------------


@pytest.mark.parametrize("grid, size", [((28, 28), (224, 224)), ((32, 32), (256, 256))])
def test_heatmap_matches_official_segmentor(grid, size):
    scores = torch.rand(3, grid[0] * grid[1], generator=torch.Generator().manual_seed(4)) * 3
    ours = heatmaps(scores, grid, size)
    ref = np.stack(
        RescaleSegmentor("cpu", target_size=size).convert_to_segmentation(
            scores.reshape(-1, *grid).numpy()
        )
    )
    assert ref.dtype == np.float32 and ours.dtype == np.float32
    assert np.array_equal(ours, ref)


def test_heatmap_pins_scipy_defaults():
    assert (H.SIGMA, H.MODE, H.TRUNCATE) == (4, "reflect", 4.0)


def test_impulse_peaks_at_the_patch_centre_symmetrically():
    i, j = 10, 17
    scores = torch.zeros(1, 28, 28)
    scores[0, i, j] = 1.0
    hm = heatmaps(scores.reshape(1, -1), (28, 28), (224, 224))[0]
    r, c = np.unravel_index(np.argmax(hm), hm.shape)
    cy, cx = (i + 0.5) * 8 - 0.5, (j + 0.5) * 8 - 0.5  # patch centre in input pixels
    assert abs(r - cy) <= 1 and abs(c - cx) <= 1, (r, c, cy, cx)
    row = hm[int(cy - 0.5)]  # centre at x.5: hm[x - t] mirrors hm[x + 1 + t]
    left, right = row[int(cx - 0.5) :: -1][:30], row[int(cx + 0.5) :][:30]
    np.testing.assert_allclose(left, right, rtol=1e-5, atol=1e-8)


# --- Eq. 7 -------------------------------------------------------------------------------------


def _eq7_numpy(features, bank, b):
    """Eq. 7 in float64: s' = (1 - exp(d*) / sum over N_b(m*) of exp(|m_test - m|)) * s*."""
    out = []
    for f in features.astype(np.float64):
        d = np.linalg.norm(f[:, None, :] - bank[None].astype(np.float64), axis=-1)  # (P, N)
        nearest = d.min(axis=1)
        p_star = int(np.argmax(nearest))
        s_star, m_star = nearest[p_star], int(np.argmin(d[p_star]))
        to_m_star = np.linalg.norm(bank.astype(np.float64) - bank[m_star], axis=1)
        nb = np.argsort(to_m_star, kind="stable")[: min(b, len(bank))]  # N_b(m*), m* included
        w = 1 - np.exp(s_star) / np.exp(d[p_star, nb]).sum()
        out.append(w * s_star)
    return np.array(out)


def test_eq7_matches_the_formula():
    rng = np.random.default_rng(5)
    bank, feats = rng.standard_normal((40, 6)), rng.standard_normal((3, 9, 6))
    tb, tf = torch.from_numpy(bank).float(), torch.from_numpy(feats).float()
    for b in (2, 5, 40):
        s, _ = score_patches(tf, tb, reweight_b=b)
        np.testing.assert_allclose(s.numpy(), _eq7_numpy(feats, bank, b), atol=1e-6)
    capped, _ = score_patches(tf, tb, reweight_b=1000)
    full, _ = score_patches(tf, tb, reweight_b=40)
    assert torch.equal(capped, full)
    plain, _ = score_patches(tf, tb)
    assert torch.all(full <= plain) and torch.all(full >= 0)
    for bad in (0, 1, -3, 2.5, True):
        with pytest.raises(ValueError, match="reweight_b"):
            score_patches(tf, tb, reweight_b=bad)


# --- Batches, validation, the shared path -------------------------------------------------------


def test_batch_invariance(backbone):
    feats, grid = _features(backbone, [_texture(s) for s in range(20, 24)])
    bank = _features(backbone, [_texture(s) for s in range(3)])[0].reshape(-1, 1024)
    scores, maps = score_images(feats, grid, bank, (224, 224))
    for i in range(4):
        s, m = score_images(feats[i : i + 1], grid, bank, (224, 224))
        np.testing.assert_allclose(s, scores[i : i + 1], rtol=1e-5)
        np.testing.assert_allclose(m, maps[i : i + 1], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "features, bank, match",
    [
        (torch.zeros(4, 8), torch.zeros(5, 8), "same D"),
        (torch.zeros(1, 4, 8), torch.zeros(5, 8, 1), "same D"),
        (torch.zeros(1, 4, 8), torch.zeros(5, 7), "same D"),
        (torch.zeros(1, 4, 8), torch.zeros(0, 8), "empty"),
        (torch.full((1, 4, 8), float("nan")), torch.zeros(5, 8), "NaN"),
    ],
)
def test_score_validation(features, bank, match):
    with pytest.raises(ValueError, match=match):
        score_patches(features, bank)


@pytest.mark.parametrize(
    "grid, size, match",
    [
        ((28, 27), (224, 224), "patch_scores"),
        ((28,), (224, 224), "grid"),
        ((28, 28), (224, 0), "size"),
        ((28, 28), (224.0, 224), "size"),
        ((28, 28), 224, "size"),
    ],
)
def test_heatmap_validation(grid, size, match):
    with pytest.raises(ValueError, match=match):
        heatmaps(torch.zeros(1, 784), grid, size)


def test_score_images_is_score_patches_then_heatmaps():
    torch.manual_seed(2)
    feats, bank = torch.randn(3, 784, 16), torch.randn(200, 16)
    scores, maps = score_images(feats, (28, 28), bank, (224, 224))
    image, patch = score_patches(feats, bank)
    assert scores.dtype == np.float32 and scores.shape == (3,) and isinstance(scores, np.ndarray)
    assert maps.dtype == np.float32 and maps.shape == (3, 224, 224)
    assert np.array_equal(scores, image.numpy())
    assert np.array_equal(maps, heatmaps(patch, (28, 28), (224, 224)))
    s16, _ = score_images(feats.half(), (28, 28), bank, (224, 224))  # float16 queries work
    np.testing.assert_allclose(s16, scores, rtol=2e-3)


def test_detector_calls_keep_their_signatures():
    # #83's detector.py: score_patches(feats, self._bank); heatmaps(patch_scores, grid, size)
    assert list(inspect.signature(score_patches).parameters) == ["features", "bank", "reweight_b"]
    assert list(inspect.signature(heatmaps).parameters) == ["patch_scores", "grid", "size"]
    image, patch = score_patches(torch.randn(2, 784, 8), torch.randn(30, 8))
    assert image.dtype == patch.dtype == torch.float32 and patch.shape == (2, 784)
    assert isinstance(heatmaps(patch, (28, 28), (224, 224)), np.ndarray)


ACCEL = (
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
)


@pytest.mark.skipif(ACCEL is None, reason="no CUDA or MPS")
def test_mixed_devices_raise_and_accelerator_matches_cpu():
    torch.manual_seed(3)
    feats, bank = torch.randn(2, 784, 16), torch.randn(300, 16)
    with pytest.raises(ValueError, match="on"):
        score_patches(feats, bank.to(ACCEL))
    cpu, cpu_maps = score_images(feats, (28, 28), bank, (224, 224))
    acc, acc_maps = score_images(feats.to(ACCEL), (28, 28), bank.to(ACCEL), (224, 224))
    np.testing.assert_allclose(acc, cpu, rtol=1e-5)
    np.testing.assert_allclose(acc_maps, cpu_maps, rtol=1e-4, atol=1e-5)
