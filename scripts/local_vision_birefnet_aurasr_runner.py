"""
Two-stage local enhancement runner:
1. BiRefNet removes the background and generates an alpha mask.
2. AuraSR upscales the foreground crop 4x and the alpha is resized to match.

The output is a transparent WebP on a 4x canvas so hero and variant assets can
be served directly without reintroducing a baked background.
"""

from __future__ import annotations

import argparse
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

from aura_sr import AuraSR


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_FP16 = DEVICE == "cuda" and os.environ.get("LOCAL_VISION_FP16", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def _resample() -> Image.Resampling:
    return Image.Resampling.LANCZOS


def _normalize_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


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


@lru_cache(maxsize=2)
def load_birefnet(model_id: str):
    torch.set_float32_matmul_precision("high")
    model = AutoModelForImageSegmentation.from_pretrained(model_id, trust_remote_code=True)
    model.to(DEVICE)
    model.eval()
    if USE_FP16:
        model.half()
    return model


@lru_cache(maxsize=2)
def load_aurasr(model_id: str) -> AuraSR:
    return AuraSR.from_pretrained(model_id=model_id)


def remove_background(
    image: Image.Image,
    *,
    model_id: str,
    input_size: int,
) -> tuple[Image.Image, Image.Image]:
    model = load_birefnet(model_id)
    transform_image = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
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
    return cutout, mask


def upscale_cutout(
    cutout: Image.Image,
    mask: Image.Image,
    *,
    aura_model_id: str,
    batch_size: int,
    threshold: int,
    padding: int,
    matte_color: tuple[int, int, int],
    overlapped: bool,
) -> Image.Image:
    aura = load_aurasr(aura_model_id)
    bbox = _mask_bbox(mask, threshold=threshold, padding=padding)
    crop = cutout.crop(bbox)
    alpha_crop = crop.getchannel("A")
    rgb_crop = _compose_cutout_rgb(crop, matte_color=matte_color)

    if overlapped:
        upscaled_rgb = aura.upscale_4x_overlapped(rgb_crop, max_batch_size=batch_size)
    else:
        upscaled_rgb = aura.upscale_4x(rgb_crop, max_batch_size=batch_size)
    upscaled_alpha = alpha_crop.resize(upscaled_rgb.size, _resample())

    upscaled_rgba = upscaled_rgb.convert("RGBA")
    upscaled_rgba.putalpha(upscaled_alpha)

    canvas = Image.new("RGBA", (cutout.width * 4, cutout.height * 4), (0, 0, 0, 0))
    canvas.paste(upscaled_rgba, (bbox[0] * 4, bbox[1] * 4), upscaled_rgba)
    return canvas


def run(
    input_path: Path,
    output_path: Path,
    *,
    birefnet_model_id: str,
    birefnet_input_size: int,
    aura_model_id: str,
    aura_batch_size: int,
    mask_threshold: int,
    mask_padding: int,
    matte_color: tuple[int, int, int],
    overlapped: bool,
) -> None:
    image = Image.open(input_path)
    cutout, mask = remove_background(
        image,
        model_id=birefnet_model_id,
        input_size=birefnet_input_size,
    )
    output = upscale_cutout(
        cutout,
        mask,
        aura_model_id=aura_model_id,
        batch_size=aura_batch_size,
        threshold=mask_threshold,
        padding=mask_padding,
        matte_color=matte_color,
        overlapped=overlapped,
    )
    _ensure_parent(output_path)
    output.save(output_path, format="WEBP", quality=95, method=6)


def _parse_matte_color(raw: str) -> tuple[int, int, int]:
    parts = [segment.strip() for segment in raw.split(",")]
    if len(parts) != 3:
        raise ValueError("LOCAL_VISION_MATTE_COLOR must be a comma-separated RGB triple")
    values = tuple(max(0, min(255, int(part))) for part in parts)
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument(
        "--birefnet-model-id",
        default=os.environ.get("LOCAL_VISION_BIREFNET_MODEL_ID", "ZhengPeng7/BiRefNet_dynamic-matting"),
    )
    parser.add_argument(
        "--birefnet-input-size",
        type=int,
        default=int(os.environ.get("LOCAL_VISION_BIREFNET_INPUT_SIZE", "1024")),
    )
    parser.add_argument(
        "--aurasr-model-id",
        default=os.environ.get("LOCAL_VISION_AURASR_MODEL_ID", "fal/AuraSR-v2"),
    )
    parser.add_argument(
        "--aurasr-batch-size",
        type=int,
        default=int(os.environ.get("LOCAL_VISION_AURASR_BATCH_SIZE", "4")),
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
        "--no-overlapped",
        action="store_true",
        help="Use plain AuraSR tiling instead of the overlapped pass.",
    )
    args = parser.parse_args()

    run(
        Path(args.input),
        Path(args.output),
        birefnet_model_id=args.birefnet_model_id,
        birefnet_input_size=args.birefnet_input_size,
        aura_model_id=args.aurasr_model_id,
        aura_batch_size=args.aurasr_batch_size,
        mask_threshold=args.mask_threshold,
        mask_padding=args.mask_padding,
        matte_color=_parse_matte_color(args.matte_color),
        overlapped=not args.no_overlapped,
    )


if __name__ == "__main__":
    main()
