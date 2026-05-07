"""
Deterministic local enhancement runner for the RTX worker.

Uses Real-ESRGAN x4plus on CUDA and writes a WebP output.
The prompt is accepted for contract compatibility but is not consumed by this
model; deterministic SR is intentional so variant colors/materials do not drift.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import torchvision.transforms._functional_tensor as tv_functional_tensor


# basicsr still imports the pre-0.18 torchvision path on Windows.
sys.modules.setdefault("torchvision.transforms.functional_tensor", tv_functional_tensor)

from basicsr.utils.download_util import load_file_from_url
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer
from realesrgan.archs.srvgg_arch import SRVGGNetCompact


def _weights_dir() -> Path:
    return Path(os.environ.get("LOCAL_VISION_WEIGHTS_DIR", "E:/auton dropshipper/local-vision/models"))


def build_model_spec(model_name: str) -> tuple[object, int, list[str]]:
    normalized = model_name.strip()
    if normalized == "RealESRGAN_x4plus":
        return (
            RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4),
            4,
            ["https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"],
        )
    if normalized == "RealESRNet_x4plus":
        return (
            RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4),
            4,
            ["https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth"],
        )
    if normalized == "RealESRGAN_x2plus":
        return (
            RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2),
            2,
            ["https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"],
        )
    if normalized == "realesr-general-x4v3":
        return (
            SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type="prelu"),
            4,
            [
                "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
                "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
            ],
        )
    raise ValueError(f"Unsupported model_name: {model_name}")


def ensure_weights(weights_dir: Path, model_name: str) -> list[Path]:
    weights_dir.mkdir(parents=True, exist_ok=True)
    _, _, urls = build_model_spec(model_name)
    paths: list[Path] = []
    for url in urls:
        filename = url.rsplit("/", 1)[-1]
        weights_path = weights_dir / filename
        if not weights_path.exists():
            downloaded = load_file_from_url(url=url, model_dir=str(weights_dir), progress=True, file_name=None)
            weights_path = Path(downloaded)
        paths.append(weights_path)
    return paths


def build_upsampler(*, model_name: str, denoise_strength: float, tile: int) -> RealESRGANer:
    model, scale, _ = build_model_spec(model_name)
    weight_paths = ensure_weights(_weights_dir(), model_name)
    model_path: str | list[str]
    dni_weight: list[float] | None = None
    if model_name == "realesr-general-x4v3" and denoise_strength != 1:
        model_path = [str(weight_paths[1]), str(weight_paths[0])]
        dni_weight = [float(denoise_strength), 1 - float(denoise_strength)]
    else:
        model_path = str(weight_paths[-1])

    return RealESRGANer(
        scale=scale,
        model_path=model_path,
        dni_weight=dni_weight,
        model=model,
        tile=tile,
        tile_pad=16,
        pre_pad=0,
        half=True,
        gpu_id=0,
    )


def run(
    input_path: Path,
    output_path: Path,
    *,
    model_name: str,
    denoise_strength: float,
    outscale: float,
    tile: int,
) -> None:
    upsampler = build_upsampler(model_name=model_name, denoise_strength=denoise_strength, tile=tile)
    image = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Could not read input image: {input_path}")

    output, _ = upsampler.enhance(image, outscale=outscale)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), output, [cv2.IMWRITE_WEBP_QUALITY, 95]):
        raise RuntimeError(f"Could not write output image: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument(
        "--model-name",
        default=os.environ.get("LOCAL_VISION_MODEL_NAME", "realesr-general-x4v3"),
    )
    parser.add_argument(
        "--denoise-strength",
        type=float,
        default=float(os.environ.get("LOCAL_VISION_DENOISE_STRENGTH", "0.4")),
    )
    parser.add_argument(
        "--outscale",
        type=float,
        default=float(os.environ.get("LOCAL_VISION_OUTSCALE", "2")),
    )
    parser.add_argument(
        "--tile",
        type=int,
        default=int(os.environ.get("LOCAL_VISION_TILE", "512")),
    )
    args = parser.parse_args()
    run(
        Path(args.input),
        Path(args.output),
        model_name=args.model_name,
        denoise_strength=args.denoise_strength,
        outscale=args.outscale,
        tile=args.tile,
    )


if __name__ == "__main__":
    main()
