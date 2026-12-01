"""Decode an upload, score it, and render the C5 inspect response."""

from __future__ import annotations

import base64
import io
import time

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.errors import ApiError
from app.schemas import InspectResponse, decide_verdict
from app.services.model_registry import Model
from argus.data.transforms import get_preset

MAX_BYTES = 10 * 1024 * 1024
FORMATS = {"PNG", "JPEG", "WEBP", "AVIF", "BMP", "TIFF"}
MEDIA_TYPES = {
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/avif",
    "image/bmp",
    "image/x-ms-bmp",
    "image/tiff",
}
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".avif", ".bmp", ".tif", ".tiff"}
UPSCALE = 3  # the view and heatmap are sent at 3x the model input (672 px for patchcore)

# Transparent -> red -> orange -> pale yellow, the same scale the frontend legend draws.
_STOPS = np.array(
    [
        [0.0, 215, 38, 61, 0],
        [0.35, 215, 38, 61, 150],
        [0.7, 255, 154, 46, 210],
        [1.0, 255, 243, 168, 240],
    ]
)


def decode(data: bytes, filename: str, content_type: str) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise ApiError(413, "file_too_large", "The upload is over 10 MB.")
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if content_type not in MEDIA_TYPES and ext not in EXTENSIONS:
        raise ApiError(
            415, "unsupported_media_type", "Use a PNG, JPEG, WebP, AVIF, BMP or TIFF image."
        )
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise ApiError(422, "invalid_image", "The file could not be decoded as an image.") from e
    if image.format not in FORMATS:
        raise ApiError(
            415, "unsupported_media_type", "Use a PNG, JPEG, WebP, AVIF, BMP or TIFF image."
        )
    return image


def _png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def view_box(width: int, height: int, preset: str) -> tuple[float, float, float, float]:
    """The region of the original image that the model's input view covers.

    Mirrors the preset's torchvision resize + centre crop (argus.data.transforms), so a crop
    of the original at this box lines up with the heatmap pixel for pixel."""
    p = get_preset(preset)
    if isinstance(p.resize, int):
        short, long = sorted((width, height))
        new_long = int(p.resize * long / short)
        rw, rh = (p.resize, new_long) if width <= height else (new_long, p.resize)
    else:
        rh, rw = p.resize
    if p.crop is None:
        return (0.0, 0.0, float(width), float(height))
    left, top = round((rw - p.crop) / 2.0), round((rh - p.crop) / 2.0)
    sx, sy = width / rw, height / rh
    return (left * sx, top * sy, (left + p.crop) * sx, (top + p.crop) * sy)


def hi_res_view(image: Image.Image, preset: str, size: tuple[int, int]) -> Image.Image:
    """The model's input view, cut from the original at native resolution (not upscaled 224)."""
    img = image.convert("RGB")
    return img.resize(size, Image.LANCZOS, box=view_box(img.width, img.height, preset))


def colour_heatmap(heatmap: np.ndarray, lo: float, hi: float, size: tuple[int, int]) -> Image.Image:
    """Fixed range per model (C5), so good images look calm instead of stretched.

    The float map is upsampled with bicubic interpolation before colouring and the colour
    scale is interpolated per pixel, so there are no patch blocks and no 256-step banding."""
    big = np.asarray(
        Image.fromarray(heatmap.astype(np.float32), mode="F").resize(size, Image.BICUBIC)
    )
    t = np.clip((big - lo) / (hi - lo), 0, 1)
    rgba = np.stack([np.interp(t, _STOPS[:, 0], _STOPS[:, i]) for i in range(1, 5)], axis=-1)
    return Image.fromarray(np.rint(rgba).astype(np.uint8), mode="RGBA")


def inspect_image(image: Image.Image, model: Model) -> InspectResponse:
    """Blocking (model load on first use, then scoring): call from a worker thread."""
    start = time.perf_counter()
    meta = model.meta
    with model.lock:  # C3 rule 3: one call at a time per detector
        detector = model.detector()
        score, heatmap = detector.score(image)
        info = detector.info
    h, w = info["input_size"]
    size = (w * UPSCALE, h * UPSCALE)
    lo, hi = model.heatmap_range
    response = InspectResponse(
        model_id=meta.model_id,
        score=score,
        tau=meta.tau,
        review_band=meta.review_band,
        verdict=decide_verdict(score, meta.tau, meta.review_band),
        input_png_base64=_png(hi_res_view(image, info["preprocess"], size)),
        heatmap_png_base64=_png(colour_heatmap(heatmap, lo, hi, size)),
        heatmap_range=(lo, hi),
        latency_ms=0.0,
    )
    response.latency_ms = round((time.perf_counter() - start) * 1000, 1)
    return response
