import base64
import io
import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, features

from app import config
from app.main import app
from app.schemas import InspectResponse, ReviewBand
from app.services import inference, model_registry
from app.services.model_registry import ALPHA, DELTA, RATIO, registry
from argus import detector as det_module
from argus.calibration.review_zone import fit_review_zone, read_calib_scores, save_review_zone
from argus.data.transforms import image_transform, view_transform
from argus.evaluation.fake_scores import write_fake_run
from argus.evaluation.report import calibrate
from argus.features.patch_features import patch_features
from argus.memory.bank import build_banks, save_banks

client = TestClient(app, raise_server_exceptions=False)
SEED = 20260801
MODEL = f"mvtec_ad/hazelnut/m100/seed{SEED}"


@pytest.fixture(scope="module", autouse=True)
def artifacts(tmp_path_factory):
    """Real C3 banks from fake images (random weights, CPU) and fake C2 runs with a tau.

    m100 and m10 get a threshold, m1 gets none (so it is not listed), and aso's run comes
    from another bank (config_hash mismatch, so not listed either)."""
    old = det_module.BACKBONE_WEIGHTS, config.ARTIFACTS_DIR, model_registry.DEVICE
    det_module.BACKBONE_WEIGHTS, model_registry.DEVICE = None, "cpu"  # one shared random net
    torch.manual_seed(0)
    art = tmp_path_factory.mktemp("art")
    net = det_module._backbone(None, "cpu")
    t = image_transform("patchcore")
    feats, _ = patch_features(
        net, torch.stack([t(Image.open(io.BytesIO(_png(seed=s)))) for s in range(3)])
    )
    banks, coreset = build_banks(
        feats.reshape(-1, feats.shape[-1]).numpy(),
        dataset="mvtec_ad",
        category="hazelnut",
        seed=SEED,
        preprocess="patchcore",
    )
    dirs = save_banks(banks, coreset, art)
    for setting in ("m100", "m10", "m1", "aso"):
        run = write_fake_run(art, setting=setting, seed=SEED)
        info = json.loads((run / "run.json").read_text())
        if setting != "aso":
            info["config_hash"] = json.loads((dirs[setting] / "bank.json").read_text())[
                "config_hash"
            ]
        (run / "run.json").write_text(json.dumps(info))
        if setting != "m1":
            calibrate(run, ALPHA, DELTA)
        if setting == "m100":  # P4.4: only m100 gets a review band
            save_review_zone(fit_review_zone(read_calib_scores(run), ALPHA, RATIO, DELTA), run)
    config.ARTIFACTS_DIR = art
    registry.reload()
    yield art
    det_module.BACKBONE_WEIGHTS, config.ARTIFACTS_DIR, model_registry.DEVICE = old
    registry.reload()


def _png(size=(300, 260), seed=0, fmt="PNG"):
    rng = np.random.default_rng(seed)
    arr = (rng.random((size[1], size[0], 3)) * 60 + 100).astype(np.uint8)
    arr[100:140, 120:170] = 255  # a bright "defect"
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def _post(data, name="part.png", ctype="image/png", model=MODEL):
    return client.post("/inspect", files={"image": (name, data, ctype)}, data={"model_id": model})


def _assert_error(r, status, code):
    assert r.status_code == status, r.text
    assert set(r.json()) == {"error"} and r.json()["error"]["code"] == code


def test_models_lists_only_banks_with_a_matching_tau():
    models = client.get("/models").json()
    assert [m["model_id"] for m in models] == [MODEL.replace("m100", "m10"), MODEL]
    m = models[1]
    assert m["alpha"] == ALPHA and m["delta"] == DELTA
    assert (
        m["tau"]
        == json.loads(
            (
                config.ARTIFACTS_DIR
                / "scores"
                / MODEL
                / f"thresholds/alpha{ALPHA:g}_delta{DELTA:g}.json"
            ).read_text()
        )["tau"]
    )


def test_score_matches_the_detector_and_model_loads_once(monkeypatch):
    model = registry.get(MODEL)
    model._detector = None
    loads = []
    real = det_module.load_detector
    monkeypatch.setattr("argus.load_detector", lambda *a, **k: loads.append(1) or real(*a, **k))
    img = Image.open(io.BytesIO(_png(seed=5)))
    first, second = _post(_png(seed=5)).json(), _post(_png(seed=5)).json()
    assert len(loads) == 1  # second request reuses the loaded bank
    expected = real(model.bank_dir, device="cpu").score(img)[0]
    assert first["score"] == second["score"] == pytest.approx(expected, rel=1e-5)


def test_valid_upload_returns_every_c5_field():
    r = _post(_png())
    assert r.status_code == 200, r.text
    body = InspectResponse(**r.json())  # extra="forbid": exactly the C5 fields
    assert body.model_id == MODEL
    assert body.verdict == ("defect" if body.score > body.tau else "good")
    view = Image.open(io.BytesIO(base64.b64decode(body.input_png_base64)))
    heat = Image.open(io.BytesIO(base64.b64decode(body.heatmap_png_base64)))
    assert view.size == heat.size == (672, 672) and heat.mode == "RGBA"
    lo, hi = body.heatmap_range
    assert lo <= body.tau < hi and body.latency_ms >= 0


@pytest.mark.parametrize("size", [(300, 260), (260, 300), (1024, 1024), (701, 333)])
def test_hi_res_view_is_the_model_crop(size):
    # Downscaled back to 224, the 3x view equals C3's input_view: same crop, so it lines up.
    img = Image.open(io.BytesIO(_png(size=size)))
    big = inference.hi_res_view(img, "patchcore", (672, 672))
    small = np.asarray(big.resize((224, 224), Image.BILINEAR), dtype=float)
    ref = np.asarray(view_transform("patchcore")(img), dtype=float)
    assert np.abs(small - ref).mean() < 6


def test_heatmap_is_smooth_not_blocky():
    hm = np.zeros((224, 224), np.float32)
    hm[96:128, 96:128] = 1.0  # a hard-edged block
    rgba = np.asarray(inference.colour_heatmap(hm, 0.0, 1.0, (672, 672)))
    alpha = rgba[300:400, 288 - 6 : 288 + 6, 3]  # across the left edge of the block
    assert len(np.unique(alpha)) > 6  # a ramp over several pixels, not one hard step


def test_same_image_same_score():
    a, b = _post(_png(seed=3)).json(), _post(_png(seed=3)).json()
    assert a["score"] == b["score"]


@pytest.mark.parametrize(
    "fmt, ctype",
    [
        ("JPEG", "image/jpeg"),
        ("WEBP", "image/webp"),
        pytest.param(
            "AVIF",
            "image/avif",
            marks=pytest.mark.skipif(not features.check("avif"), reason="no AVIF codec"),
        ),
        ("BMP", "image/bmp"),
        ("TIFF", "image/tiff"),
    ],
)
def test_other_allowed_formats(fmt, ctype):
    assert _post(_png(fmt=fmt), name=f"x.{fmt.lower()}", ctype=ctype).status_code == 200


def test_unknown_model_is_404():
    _assert_error(_post(_png(), model="../../etc/passwd"), 404, "model_not_found")
    _assert_error(_post(_png(), model=MODEL.replace("m100", "m1")), 404, "model_not_found")


def test_not_an_image_type_is_415():
    _assert_error(
        _post(b"%PDF-1.4", name="doc.pdf", ctype="application/pdf"), 415, "unsupported_media_type"
    )


def test_gif_is_415_even_when_it_decodes():
    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, format="GIF")
    _assert_error(
        _post(buf.getvalue(), name="x.png", ctype="image/png"), 415, "unsupported_media_type"
    )


def test_corrupt_png_is_422():
    _assert_error(_post(b"\x89PNG\r\n\x1a\n garbage"), 422, "invalid_image")


def test_over_10_mb_is_413():
    _assert_error(_post(b"\0" * (10 * 1024 * 1024 + 1)), 413, "file_too_large")


def test_missing_field_is_400():
    r = client.post("/inspect", data={"model_id": MODEL})
    _assert_error(r, 400, "bad_request")


def test_missing_bank_is_503(monkeypatch, tmp_path):
    model = registry.get(MODEL)
    monkeypatch.setattr(model, "_detector", None)
    monkeypatch.setattr(model, "bank_dir", tmp_path / "gone")
    _assert_error(_post(_png()), 503, "model_unavailable")


def test_results_reads_csv_tables(tmp_path, monkeypatch):
    table = tmp_path / "results/mvtec_ad/hazelnut/memory_sweep_alpha0.05.csv"
    table.parent.mkdir(parents=True)
    table.write_text("setting,fpr,n,note\nm100,0.048,131,\nm10,nan,131,flag\n")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path)
    body = client.get("/results").json()
    assert body == [
        {
            "name": "mvtec_ad/hazelnut/memory_sweep_alpha0.05",
            "columns": ["setting", "fpr", "n", "note"],
            "rows": [["m100", 0.048, 131, None], ["m10", None, 131, "flag"]],
        }
    ]


def test_results_empty_without_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path)
    assert client.get("/results").json() == []


def test_models_carry_the_review_band_when_fitted():
    by_id = {m["model_id"]: m for m in client.get("/models").json()}
    band = by_id[MODEL]["review_band"]
    assert band["tau_low"] <= by_id[MODEL]["tau"] <= band["tau_high"]
    assert by_id[MODEL.replace("m100", "m10")]["review_band"] is None


def test_score_inside_the_band_is_review(monkeypatch):
    score = _post(_png(seed=7)).json()["score"]
    meta = registry.get(MODEL).meta
    band = ReviewBand(tau_low=score - 0.01, tau_high=score + 0.01)
    monkeypatch.setattr(meta, "review_band", band)
    body = _post(_png(seed=7)).json()
    assert body["verdict"] == "review" and body["review_band"] == band.model_dump()
