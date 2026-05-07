"""
Two-stage local enhancement runner:
1. BRIA RMBG 2.0 removes the background and generates an alpha mask.
2. Real-ESRGAN upscales the foreground crop and the alpha is resized to match.

The output is a transparent WebP on an upscaled canvas for downstream product
asset serving.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision import transforms
from transformers import AutoModelForImageSegmentation
import torchvision.transforms._functional_tensor as tv_functional_tensor

sys.modules.setdefault("torchvision.transforms.functional_tensor", tv_functional_tensor)

from local_vision_layout import render_showcase_canvas

from basicsr.archs.rrdbnet_arch import RRDBNet
from basicsr.utils.download_util import load_file_from_url
from realesrgan import RealESRGANer
from realesrgan.archs.srvgg_arch import SRVGGNetCompact


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_FP16 = DEVICE == "cuda" and os.environ.get("LOCAL_VISION_FP16", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def _resample() -> Image.Resampling:
    return Image.Resampling.LANCZOS


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _normalize_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


def _weights_dir() -> Path:
    return Path(os.environ.get("LOCAL_VISION_WEIGHTS_DIR", "E:/auton dropshipper/local-vision/models"))


def _round_int(value: float) -> int:
    return int(round(float(value)))


def _default_logo_path() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "frontend" / "public" / "logo_enhanced.png"


def _mask_bbox(mask: Image.Image, *, threshold: int, padding: int) -> tuple[int, int, int, int]:
    alpha = np.asarray(mask, dtype=np.uint8)
    coords = np.argwhere(alpha > threshold)
    width, height = mask.size
    if coords.size == 0:
        return (0, 0, width, height)

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    left = max(0, int(x0) - padding)
    top = max(0, int(y0) - padding)
    right = min(width, int(x1) + 1 + padding)
    bottom = min(height, int(y1) + 1 + padding)
    return (left, top, right, bottom)


def _compose_cutout_rgb(cutout: Image.Image, *, matte_color: tuple[int, int, int]) -> Image.Image:
    rgba = cutout.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (*matte_color, 255))
    return Image.alpha_composite(background, rgba).convert("RGB")


def _significant_components(mask: Image.Image, *, threshold: int, min_area_ratio: float) -> list[dict[str, int | float]]:
    alpha = np.asarray(mask.convert("L"), dtype=np.uint8)
    binary = np.where(alpha > threshold, 255, 0).astype(np.uint8)
    labels_total, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    image_area = max(1, int(mask.width * mask.height))
    components: list[dict[str, int | float]] = []
    for label_idx in range(1, int(labels_total)):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < int(image_area * min_area_ratio):
            continue
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        components.append(
            {
                "label": label_idx,
                "area": area,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
            }
        )
    components.sort(key=lambda item: int(item["area"]), reverse=True)
    foreground_area = sum(int(item["area"]) for item in components)
    if foreground_area > 0:
        for item in components:
            item["share"] = float(item["area"]) / float(foreground_area)
    return components


def _prune_mask_components(
    cutout: Image.Image,
    mask: Image.Image,
    *,
    threshold: int,
    min_area_ratio: float = 0.006,
    dominant_share_min: float = 0.58,
    secondary_share_max: float = 0.28,
) -> tuple[Image.Image, Image.Image, dict[str, float | int | bool]]:
    components = _significant_components(mask, threshold=threshold, min_area_ratio=min_area_ratio)
    alpha = np.asarray(mask.convert("L"), dtype=np.uint8)
    binary = np.where(alpha > threshold, 255, 0).astype(np.uint8)
    _, labels, _, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    foreground_area = sum(int(item["area"]) for item in components)
    largest_share = float(components[0]["share"]) if components else 0.0
    second_share = float(components[1]["share"]) if len(components) > 1 else 0.0
    keep_labels: set[int]
    pruned = False
    if not components:
        keep_labels = set()
    elif len(components) == 1:
        keep_labels = {int(components[0]["label"])}
    elif largest_share >= dominant_share_min and second_share <= secondary_share_max:
        keep_labels = {int(components[0]["label"])}
        pruned = True
    else:
        keep_labels = {
            int(item["label"])
            for item in components
            if float(item.get("share", 0.0)) >= 0.14
        }
        if not keep_labels:
            keep_labels = {int(components[0]["label"])}
    if keep_labels:
        filtered_alpha = np.where(np.isin(labels, list(keep_labels)), alpha, 0).astype(np.uint8)
    else:
        filtered_alpha = alpha
    filtered_mask = Image.fromarray(filtered_alpha, mode="L")
    filtered_cutout = cutout.convert("RGBA")
    filtered_cutout.putalpha(filtered_mask)
    kept_components = _significant_components(filtered_mask, threshold=threshold, min_area_ratio=min_area_ratio)
    metadata: dict[str, float | int | bool] = {
        "components_detected": len(components),
        "components_kept": len(kept_components),
        "largest_component_share": largest_share,
        "second_component_share": second_share,
        "pruned_secondary_components": pruned,
        "foreground_area_ratio": float(foreground_area) / float(max(1, mask.width * mask.height)),
    }
    return filtered_cutout, filtered_mask, metadata


@lru_cache(maxsize=4)
def _load_brand_logo(path_str: str) -> Image.Image | None:
    path = Path(path_str)
    if not path.exists():
        return None
    try:
        logo = Image.open(path).convert("RGBA")
    except Exception:
        return None

    # Apr 26 2026: the shipped logo PNGs (logo.png, logo_enhanced.png,
    # logo-square.png) all have an opaque navy background. Pasted at low
    # opacity onto a product, that navy bleeds and looks like a corrupted
    # bar — exactly what we saw on the Lazy Susan render. Auto-key the
    # navy out so only the orange stripe, sun, and white text remain.
    try:
        import numpy as np

        rgba = np.asarray(logo, dtype=np.uint8).copy()
        r, g, b, a = rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3]
        # Navy = blue-dominant + dark. Be conservative so we don't kill the
        # blue glow around the sun on lighter logos.
        navy_mask = (b > r + 8) & (b > g + 8) & (b < 90) & (r < 50) & (g < 60)
        a[navy_mask] = 0
        # Soft falloff for near-navy edges so we don't fringe.
        near_navy = (
            (b > r) & (b > g) & (b < 130) & (r < 80) & (g < 90) & (~navy_mask)
        )
        a[near_navy] = (a[near_navy].astype(np.uint16) * 110 // 255).astype(np.uint8)
        rgba[..., 3] = a

        # Trim transparent borders so the surviving badge sits flush.
        opaque = a > 8
        if opaque.any():
            ys, xs = np.where(opaque)
            top, bottom = int(ys.min()), int(ys.max()) + 1
            left, right = int(xs.min()), int(xs.max()) + 1
            rgba = rgba[top:bottom, left:right]

        return Image.fromarray(rgba, "RGBA")
    except Exception:
        # If numpy/keying fails for any reason, fall back to the raw logo
        # rather than no watermark at all.
        return logo


def apply_brand_watermark(
    image: Image.Image,
    *,
    logo_path: Path,
    corner: str,
    width_ratio: float,
    opacity: int,
    margin_ratio: float,
) -> Image.Image:
    logo = _load_brand_logo(str(logo_path))
    if logo is None:
        return image

    canvas = image.convert("RGBA")
    target_w = max(120, _round_int(canvas.width * width_ratio))
    scale = target_w / float(max(1, logo.width))
    target_h = max(1, _round_int(logo.height * scale))
    resized_logo = logo.resize((target_w, target_h), Image.Resampling.LANCZOS)

    alpha = resized_logo.getchannel("A")
    alpha = alpha.point(lambda value: max(0, min(255, int(value * opacity / 255))))
    resized_logo.putalpha(alpha)

    margin = max(18, _round_int(canvas.width * margin_ratio))
    corner_key = str(corner or "bottom_left").strip().lower()
    if corner_key == "top_left":
        paste_x, paste_y = margin, margin
    elif corner_key == "top_right":
        paste_x, paste_y = canvas.width - resized_logo.width - margin, margin
    elif corner_key == "bottom_left":
        paste_x, paste_y = margin, canvas.height - resized_logo.height - margin
    else:
        paste_x = canvas.width - resized_logo.width - margin
        paste_y = canvas.height - resized_logo.height - margin

    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    shadow_logo = resized_logo.copy()
    shadow_alpha = shadow_logo.getchannel("A").filter(ImageFilter.GaussianBlur(radius=max(4, _round_int(canvas.width * 0.0035))))
    shadow_logo.putalpha(shadow_alpha.point(lambda value: max(0, min(255, int(value * 0.28)))))
    shadow.alpha_composite(shadow_logo, (paste_x + 2, paste_y + 3))
    canvas.alpha_composite(shadow)
    canvas.alpha_composite(resized_logo, (paste_x, paste_y))
    return canvas.convert("RGB")


def load_rmbg(model_id: str):
    cached = _RMBG_MODELS.get(model_id)
    if cached is not None:
        return cached
    with _RMBG_LOCK:
        cached = _RMBG_MODELS.get(model_id)
        if cached is not None:
            return cached
        torch.set_float32_matmul_precision("high")
        model = AutoModelForImageSegmentation.from_pretrained(model_id, trust_remote_code=True)
        model.to(DEVICE)
        model.eval()
        if USE_FP16:
            model.half()
        _RMBG_MODELS[model_id] = model
        return model


from aura_sr import AuraSR

def load_aurasr(model_id: str) -> AuraSR:
    cached = _AURASR_MODELS.get(model_id)
    if cached is not None:
        return cached
    with _AURASR_LOCK:
        cached = _AURASR_MODELS.get(model_id)
        if cached is not None:
            return cached
        model = AuraSR.from_pretrained(model_id=model_id)
        _AURASR_MODELS[model_id] = model
        return model


_RMBG_MODELS: dict[str, Any] = {}
_AURASR_MODELS: dict[str, AuraSR] = {}
_RMBG_LOCK = threading.Lock()
_AURASR_LOCK = threading.Lock()


def warm_models(*, rmbg_model_id: str, sr_model_name: str) -> None:
    load_rmbg(rmbg_model_id)
    load_aurasr(sr_model_name or "fal/AuraSR-v2")


def evict_models() -> None:
    """Apr 26 2026 — release BiRefNet + AuraSR from VRAM so a 13GB FLUX
    pipeline can fit on the 16GB box. Idempotent. Re-warm via warm_models()
    when the worker resumes normal asset processing."""
    global _RMBG_MODELS, _AURASR_MODELS
    import gc
    with _RMBG_LOCK:
        for k in list(_RMBG_MODELS.keys()):
            try:
                m = _RMBG_MODELS.pop(k)
                m.cpu()
                del m
            except Exception:
                pass
    with _AURASR_LOCK:
        for k in list(_AURASR_MODELS.keys()):
            try:
                _AURASR_MODELS.pop(k)
            except Exception:
                pass
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    except Exception:
        pass


# Apr 26 2026 — small LRU cache for BiRefNet results keyed by image bytes
# hash. When the worker runs FLUX it computes a mask, then the AuraSR
# finishing pass would re-run BiRefNet on the same image. Cache saves
# ~5-8s per FLUX-routed asset.
import hashlib as _hashlib
from collections import OrderedDict as _OrderedDict

_RMBG_RESULT_CACHE: "_OrderedDict[str, tuple[Image.Image, Image.Image]]" = _OrderedDict()
_RMBG_RESULT_CACHE_MAX = 24


def _rmbg_cache_key(image: Image.Image, model_id: str, input_size: int) -> str:
    # Hash a downsampled grayscale of the image; cheap and stable.
    small = image.convert("L").resize((64, 64), Image.LANCZOS)
    return _hashlib.sha1(
        b"|".join([model_id.encode(), str(input_size).encode(), small.tobytes()])
    ).hexdigest()[:24]


# Apr 26 2026 — cache the torchvision Compose pipeline keyed by input_size
# to avoid re-instantiating per call. Saves ~50-100ms per remove_background.
_TRANSFORM_CACHE: dict[int, Any] = {}


def _get_transform_pipeline(input_size: int):
    pipeline = _TRANSFORM_CACHE.get(input_size)
    if pipeline is None:
        pipeline = transforms.Compose(
            [
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        _TRANSFORM_CACHE[input_size] = pipeline
    return pipeline


def remove_background(
    image: Image.Image,
    *,
    model_id: str,
    input_size: int,
) -> tuple[Image.Image, Image.Image]:
    # Cache lookup
    try:
        cache_key = _rmbg_cache_key(image, model_id, input_size)
        if cache_key in _RMBG_RESULT_CACHE:
            _RMBG_RESULT_CACHE.move_to_end(cache_key)
            cached_cutout, cached_mask = _RMBG_RESULT_CACHE[cache_key]
            return cached_cutout.copy(), cached_mask.copy()
    except Exception:
        cache_key = None

    model = load_rmbg(model_id)
    transform_image = _get_transform_pipeline(input_size)
    rgb_image = _normalize_rgb(image)
    input_tensor = transform_image(rgb_image).unsqueeze(0).to(DEVICE)
    if USE_FP16:
        input_tensor = input_tensor.half()

    with torch.inference_mode():
        preds = model(input_tensor)[-1].sigmoid().float().cpu()
    pred = preds[0].squeeze(0)
    mask = transforms.ToPILImage()(pred).resize(rgb_image.size, _resample())

    cutout = rgb_image.convert("RGBA")
    cutout.putalpha(mask)

    # Cache store (LRU)
    if cache_key is not None:
        try:
            _RMBG_RESULT_CACHE[cache_key] = (cutout.copy(), mask.copy())
            while len(_RMBG_RESULT_CACHE) > _RMBG_RESULT_CACHE_MAX:
                _RMBG_RESULT_CACHE.popitem(last=False)
        except Exception:
            pass

    return cutout, mask


def upscale_cutout(
    cutout: Image.Image,
    mask: Image.Image,
    *,
    sr_model_name: str,
    sr_denoise_strength: float,
    sr_tile: int,
    sr_outscale: float,
    threshold: int,
    padding: int,
    matte_color: tuple[int, int, int],
) -> Image.Image:
    aura = load_aurasr(sr_model_name or "fal/AuraSR-v2")
    bbox = _mask_bbox(mask, threshold=threshold, padding=padding)
    crop = cutout.crop(bbox)
    alpha_crop = crop.getchannel("A")
    rgb_crop = _compose_cutout_rgb(crop, matte_color=matte_color)

    upscaled_rgb = aura.upscale_4x_overlapped(rgb_crop, max_batch_size=4)
    upscaled_alpha = alpha_crop.resize(upscaled_rgb.size, _resample())

    upscaled_rgba = upscaled_rgb.convert("RGBA")
    upscaled_rgba.putalpha(upscaled_alpha)

    canvas_w = int(round(cutout.width * 4))
    canvas_h = int(round(cutout.height * 4))
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    paste_xy = (int(round(bbox[0] * 4)), int(round(bbox[1] * 4)))
    canvas.paste(upscaled_rgba, paste_xy, upscaled_rgba)

    return canvas


def run(
    input_path: Path,
    output_path: Path,
    *,
    rmbg_model_id: str,
    rmbg_input_size: int,
    sr_model_name: str,
    sr_denoise_strength: float,
    sr_tile: int,
    sr_outscale: float,
    mask_threshold: int,
    mask_padding: int,
    matte_color: tuple[int, int, int],
    showcase_target_fill_ratio: float,
    showcase_bottom_margin_ratio: float,
    showcase_background_color: tuple[int, int, int],
    showcase_canvas_min_size: int,
    showcase_canvas_max_size: int,
    output_quality: int,
    output_method: int,
    watermark_logo_path: Path | str | None = None,
    watermark_corner: str | None = None,
    watermark_width_ratio: float | None = None,
    watermark_opacity: int | None = None,
    watermark_margin_ratio: float | None = None,
) -> None:
    image = Image.open(input_path)
    cutout, mask = remove_background(
        image,
        model_id=rmbg_model_id,
        input_size=rmbg_input_size,
    )
    cutout, mask, prune_meta = _prune_mask_components(
        cutout,
        mask,
        threshold=mask_threshold,
    )
    output = upscale_cutout(
        cutout,
        mask,
        sr_model_name=sr_model_name,
        sr_denoise_strength=sr_denoise_strength,
        sr_tile=sr_tile,
        sr_outscale=sr_outscale,
        threshold=mask_threshold,
        padding=mask_padding,
        matte_color=matte_color,
    )
    showcase, showcase_meta = render_showcase_canvas(
        output,
        target_fill_ratio=showcase_target_fill_ratio,
        bottom_margin_ratio=showcase_bottom_margin_ratio,
        background_color=showcase_background_color,
        bbox_threshold=max(2, int(mask_threshold / 2)),
        canvas_min_size=showcase_canvas_min_size,
        canvas_max_size=showcase_canvas_max_size,
    )
    # Prefer explicit kwargs from worker; fall back to env vars (legacy).
    if watermark_logo_path is None:
        watermark_logo_path = Path(os.environ.get("LOCAL_VISION_WATERMARK_LOGO_PATH", str(_default_logo_path())))
    else:
        watermark_logo_path = Path(watermark_logo_path)
    if watermark_corner is None:
        watermark_corner = os.environ.get("LOCAL_VISION_WATERMARK_CORNER", "bottom_left")
    if watermark_width_ratio is None:
        watermark_width_ratio = float(os.environ.get("LOCAL_VISION_WATERMARK_WIDTH_RATIO", "0.10"))
    if watermark_opacity is None:
        watermark_opacity = max(20, min(255, int(os.environ.get("LOCAL_VISION_WATERMARK_OPACITY", "88"))))
    else:
        watermark_opacity = max(20, min(255, int(watermark_opacity)))
    if watermark_margin_ratio is None:
        watermark_margin_ratio = float(os.environ.get("LOCAL_VISION_WATERMARK_MARGIN_RATIO", "0.022"))
    showcase = apply_brand_watermark(
        showcase,
        logo_path=watermark_logo_path,
        corner=watermark_corner,
        width_ratio=watermark_width_ratio,
        opacity=watermark_opacity,
        margin_ratio=watermark_margin_ratio,
    )
    _ensure_parent(output_path)
    showcase.save(
        output_path,
        format="WEBP",
        quality=max(1, min(100, int(output_quality))),
        method=max(0, min(6, int(output_method))),
    )
    sidecar = output_path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "pipeline": "bria_rmbg_realesrgan_showcase",
                "source_size": [int(image.width), int(image.height)],
                "watermark_logo_path": str(watermark_logo_path),
                "watermark_corner": watermark_corner,
                "watermark_width_ratio": watermark_width_ratio,
                "watermark_opacity": watermark_opacity,
                "showcase_target_fill_ratio": showcase_target_fill_ratio,
                "showcase_bottom_margin_ratio": showcase_bottom_margin_ratio,
                "showcase_background_color": list(showcase_background_color),
                "showcase_canvas_min_size": showcase_canvas_min_size,
                "showcase_canvas_max_size": showcase_canvas_max_size,
                "output_quality": output_quality,
                "output_method": output_method,
                **prune_meta,
                **showcase_meta,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _parse_rgb_triplet(raw: str, *, env_name: str) -> tuple[int, int, int]:
    parts = [segment.strip() for segment in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"{env_name} must be a comma-separated RGB triple")
    return tuple(max(0, min(255, int(part))) for part in parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument(
        "--rmbg-model-id",
        default=os.environ.get("LOCAL_VISION_RMBG_MODEL_ID", "briaai/RMBG-2.0"),
    )
    parser.add_argument(
        "--rmbg-input-size",
        type=int,
        default=int(os.environ.get("LOCAL_VISION_RMBG_INPUT_SIZE", "1280")),
    )
    parser.add_argument(
        "--sr-model-name",
        default=os.environ.get("LOCAL_VISION_SR_MODEL_NAME", "realesr-general-x4v3"),
    )
    parser.add_argument(
        "--sr-denoise-strength",
        type=float,
        default=float(os.environ.get("LOCAL_VISION_SR_DENOISE_STRENGTH", "0.35")),
    )
    parser.add_argument(
        "--sr-tile",
        type=int,
        default=int(os.environ.get("LOCAL_VISION_SR_TILE", "512")),
    )
    parser.add_argument(
        "--sr-outscale",
        type=float,
        default=float(os.environ.get("LOCAL_VISION_SR_OUTSCALE", "4")),
    )
    parser.add_argument(
        "--mask-threshold",
        type=int,
        default=int(os.environ.get("LOCAL_VISION_MASK_THRESHOLD", "8")),
    )
    parser.add_argument(
        "--mask-padding",
        type=int,
        default=int(os.environ.get("LOCAL_VISION_MASK_PADDING", "12")),
    )
    parser.add_argument(
        "--matte-color",
        default=os.environ.get("LOCAL_VISION_MATTE_COLOR", "255,255,255"),
    )
    parser.add_argument(
        "--showcase-target-fill-ratio",
        type=float,
        default=float(os.environ.get("LOCAL_VISION_SHOWCASE_TARGET_FILL_RATIO", "0.85")),
    )
    parser.add_argument(
        "--showcase-bottom-margin-ratio",
        type=float,
        default=float(os.environ.get("LOCAL_VISION_SHOWCASE_BOTTOM_MARGIN_RATIO", "0.055")),
    )
    parser.add_argument(
        "--showcase-background-color",
        default=os.environ.get("LOCAL_VISION_SHOWCASE_BACKGROUND_COLOR", "248,248,246"),
    )
    parser.add_argument(
        "--showcase-canvas-min-size",
        type=int,
        default=int(os.environ.get("LOCAL_VISION_SHOWCASE_CANVAS_MIN_SIZE", "1400")),
    )
    parser.add_argument(
        "--showcase-canvas-max-size",
        type=int,
        default=int(os.environ.get("LOCAL_VISION_SHOWCASE_CANVAS_MAX_SIZE", "2400")),
    )
    parser.add_argument(
        "--output-quality",
        type=int,
        default=int(os.environ.get("LOCAL_VISION_OUTPUT_QUALITY", "96")),
    )
    parser.add_argument(
        "--output-method",
        type=int,
        default=int(os.environ.get("LOCAL_VISION_OUTPUT_METHOD", "6")),
    )
    args = parser.parse_args()

    run(
        Path(args.input),
        Path(args.output),
        rmbg_model_id=args.rmbg_model_id,
        rmbg_input_size=args.rmbg_input_size,
        sr_model_name=args.sr_model_name,
        sr_denoise_strength=args.sr_denoise_strength,
        sr_tile=args.sr_tile,
        sr_outscale=args.sr_outscale,
        mask_threshold=args.mask_threshold,
        mask_padding=args.mask_padding,
        matte_color=_parse_rgb_triplet(args.matte_color, env_name="LOCAL_VISION_MATTE_COLOR"),
        showcase_target_fill_ratio=args.showcase_target_fill_ratio,
        showcase_bottom_margin_ratio=args.showcase_bottom_margin_ratio,
        showcase_background_color=_parse_rgb_triplet(
            args.showcase_background_color,
            env_name="LOCAL_VISION_SHOWCASE_BACKGROUND_COLOR",
        ),
        showcase_canvas_min_size=args.showcase_canvas_min_size,
        showcase_canvas_max_size=args.showcase_canvas_max_size,
        output_quality=args.output_quality,
        output_method=args.output_method,
    )


if __name__ == "__main__":
    main()
