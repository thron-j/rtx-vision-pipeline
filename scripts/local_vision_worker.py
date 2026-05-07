"""
Local RTX worker for vision enhancement.

This script polls the Fly backend for pending local-vision jobs, runs a local
enhancer command, uploads passing outputs to S3, then reports metrics back.

Set these env vars before running:
- LOCAL_VISION_BASE_URL=https://your-backend.example.com
- LOCAL_VISION_ADMIN_API_KEY=<your-admin-api-key>
- LOCAL_VISION_RUNNER_COMMAND=python your_runner.py --input {input} --output {output} --prompt {prompt}

The runner command is intentionally external so you can plug in AuraSR or any
future 5070 Ti stack without changing backend orchestration.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import threading
import local_vision_rmbg_realesrgan_runner as runner_module
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import boto3
import requests
from botocore.exceptions import BotoCoreError, ClientError
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.replace("\x00", "").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or not key.replace("_", "A").isalnum() or key[0].isdigit():
            continue
        os.environ.setdefault(key, value.strip())

@dataclass
class MetricResult:
    clip_drift: float | None
    brisque_gain: float | None
    passed: bool
    reference_count: int | None = None
    identity_similarity_before: float | None = None
    identity_similarity_after: float | None = None
    identity_similarity_delta: float | None = None
    foreground_coverage: float | None = None
    subject_fill_ratio: float | None = None
    background_white_ratio: float | None = None
    background_clean_ratio: float | None = None
    bottom_margin_ratio: float | None = None
    largest_component_share: float | None = None
    qa_mode: str | None = None
    qa_decision: str | None = None
    extra_rinse_profile: str | None = None
    notes: str | None = None


@dataclass
class SourceAssessment:
    denoise_strength: float
    source_kind: str
    source_confidence: float
    clean_confidence: float
    scores: dict[str, float]
    structure: dict[str, float | int]
    should_enhance: bool
    preflight_decision: str = "skip_original"
    notes: str | None = None
    detectors: dict[str, Any] | None = None


@dataclass
class PreparedAsset:
    asset: dict[str, Any]
    asset_id: str
    prompt: str
    label: str
    source_path: Path
    output_path: Path
    reference_paths: list[Path]
    download_seconds: float


class FluxDeferred(Exception):
    """Raised by `_render_flux_repaint` when the worker is in `fast` role
    and FLUX should be skipped for the bulk-FLUX worker to handle later.
    Apr 27 2026 — dual-pipeline pivot."""


class S3UploadClient:
    def __init__(self) -> None:
        region = os.environ.get("AWS_REGION", "us-east-1").strip() or "us-east-1"
        access_key = os.environ.get("AWS_ACCESS_KEY_ID", "").strip()
        secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY", "").strip()
        self.bucket = (
            os.environ.get("S3_BUCKET_IMAGES", "").strip()
            or os.environ.get("S3_BUCKET", "").strip()
        )
        if access_key and secret_key:
            self.s3 = boto3.client(
                "s3",
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                region_name=region,
            )
        else:
            self.s3 = boto3.client("s3", region_name=region)

    async def upload_local_file(self, *, local_path: str, s3_key: str, content_type: str) -> str | None:
        if not self.bucket:
            return None
        file_path = Path(local_path)
        if not file_path.exists() or not file_path.is_file():
            return None

        data = file_path.read_bytes()

        def _put_object() -> str | None:
            try:
                self.s3.put_object(
                    Bucket=self.bucket,
                    Key=s3_key,
                    Body=data,
                    ContentType=content_type,
                )
                return f"https://{self.bucket}.s3.amazonaws.com/{s3_key}"
            except (ClientError, BotoCoreError):
                return None

        return await asyncio.to_thread(_put_object)


class LocalVisionWorker:
    def __init__(self) -> None:
        self.base_url = os.environ.get("LOCAL_VISION_BASE_URL", "").strip()
        self.admin_api_key = (
            os.environ.get("LOCAL_VISION_ADMIN_API_KEY", "").strip()
            or os.environ.get("ADMIN_API_KEY", "").strip()
        )
        self.worker_name = os.environ.get("LOCAL_VISION_WORKER_NAME", "rtx5070ti-local").strip()
        self.concurrency = int(os.environ.get("LOCAL_VISION_CONCURRENCY", "1"))
        self.download_concurrency = int(os.environ.get("LOCAL_VISION_DOWNLOAD_CONCURRENCY", "12"))
        self.upload_concurrency = int(os.environ.get("LOCAL_VISION_UPLOAD_CONCURRENCY", "4"))
        self.poll_seconds = int(os.environ.get("LOCAL_VISION_POLL_SECONDS", "20"))
        self.temp_root = Path(
            os.environ.get("LOCAL_VISION_TEMP_DIR", str(ROOT / "tmp" / "local-vision-worker"))
        )
        self.temp_root.mkdir(parents=True, exist_ok=True)
        self.review_dir = Path(os.environ.get("LOCAL_VISION_REVIEW_DIR", "")).expanduser()
        self.save_review_outputs = bool(str(self.review_dir).strip())
        if self.save_review_outputs:
            self.review_dir.mkdir(parents=True, exist_ok=True)
        self.disable_upload = os.environ.get("LOCAL_VISION_DISABLE_UPLOAD", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.source_preflight_enabled = os.environ.get(
            "LOCAL_VISION_SOURCE_PREFLIGHT_ENABLED",
            "true",
        ).strip().lower() not in {"0", "false", "no", "off"}
        self.force_enhance = os.environ.get("LOCAL_VISION_FORCE_ENHANCE", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.source_model_id = (
            os.environ.get("LOCAL_VISION_SOURCE_MODEL_ID", "google/siglip-large-patch16-384").strip()
            or "google/siglip-large-patch16-384"
        )
        self.source_model_fallback_id = (
            os.environ.get("LOCAL_VISION_SOURCE_MODEL_FALLBACK_ID", "openai/clip-vit-large-patch14").strip()
            or "openai/clip-vit-large-patch14"
        )
        self.source_skip_confidence = float(os.environ.get("LOCAL_VISION_SOURCE_SKIP_CONFIDENCE", "0.30"))
        self.source_skip_margin = float(os.environ.get("LOCAL_VISION_SOURCE_SKIP_MARGIN", "0.02"))
        # Apr 24 2026: the source classifier moved to SigLIP + physical human
        # detectors. That lets us restore a more conservative semantic held
        # threshold because hands/faces now hard-veto obvious person shots.
        self.hand_source_remove_confidence = float(
            os.environ.get("LOCAL_VISION_HAND_SOURCE_REMOVE_CONFIDENCE", "0.35")
        )
        self.human_detector_enabled = os.environ.get(
            "LOCAL_VISION_HUMAN_DETECTOR_ENABLED",
            "true",
        ).strip().lower() not in {"0", "false", "no", "off"}
        self.human_detector_hand_confidence = float(
            os.environ.get("LOCAL_VISION_HUMAN_DETECTOR_HAND_CONFIDENCE", "0.35")
        )
        self.human_detector_face_confidence = float(
            os.environ.get("LOCAL_VISION_HUMAN_DETECTOR_FACE_CONFIDENCE", "0.35")
        )
        self.human_detector_body_enabled = os.environ.get(
            "LOCAL_VISION_HUMAN_DETECTOR_BODY_ENABLED",
            "false",
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.human_detector_min_hand_area = float(
            os.environ.get("LOCAL_VISION_HUMAN_DETECTOR_MIN_HAND_AREA", "0.008")
        )
        self.human_detector_min_face_area = float(
            os.environ.get("LOCAL_VISION_HUMAN_DETECTOR_MIN_FACE_AREA", "0.015")
        )
        self.runner_template = os.environ.get("LOCAL_VISION_RUNNER_COMMAND", "").strip()
        self.rmbg_model_id = os.environ.get("LOCAL_VISION_RMBG_MODEL_ID", "briaai/RMBG-2.0").strip() or "briaai/RMBG-2.0"
        self.rmbg_input_size = int(os.environ.get("LOCAL_VISION_RMBG_INPUT_SIZE", "1280"))
        self.sr_model_name = os.environ.get("LOCAL_VISION_SR_MODEL_NAME", "fal/AuraSR-v2").strip() or "fal/AuraSR-v2"
        self.sr_tile = int(os.environ.get("LOCAL_VISION_SR_TILE", "512"))
        self.sr_outscale = float(os.environ.get("LOCAL_VISION_SR_OUTSCALE", "4"))
        self.mask_threshold = int(os.environ.get("LOCAL_VISION_MASK_THRESHOLD", "8"))
        self.mask_padding = int(os.environ.get("LOCAL_VISION_MASK_PADDING", "12"))
        self.output_quality = int(os.environ.get("LOCAL_VISION_OUTPUT_QUALITY", "96"))
        self.output_method = int(os.environ.get("LOCAL_VISION_OUTPUT_METHOD", "6"))
        # Apr 24 2026: catalog uniformity contract — every output is a 2000×2000
        # pure-white square with a consistent subject fill and grounding.
        # Previously the canvas floated 1400–2400 and the layout script
        # adjusted fill per aspect ratio, so PDPs and grid tiles looked like
        # they came from different stores.
        self.showcase_target_fill_ratio = float(os.environ.get("LOCAL_VISION_SHOWCASE_TARGET_FILL_RATIO", "0.74"))
        self.showcase_bottom_margin_ratio = float(os.environ.get("LOCAL_VISION_SHOWCASE_BOTTOM_MARGIN_RATIO", "0.08"))
        self.showcase_background_color = self._parse_rgb_triplet(
            os.environ.get("LOCAL_VISION_SHOWCASE_BACKGROUND_COLOR", "255,255,255"),
            fallback=(255, 255, 255),
        )
        self.showcase_canvas_min_size = int(os.environ.get("LOCAL_VISION_SHOWCASE_CANVAS_MIN_SIZE", "2000"))
        self.showcase_canvas_max_size = int(os.environ.get("LOCAL_VISION_SHOWCASE_CANVAS_MAX_SIZE", "2000"))
        # Apr 26 2026: switched default to logo-square.png — the wide
        # logo_enhanced.png shrunk to a 200px-wide stripe that reads as
        # a corrupted bar at low opacity. Square crops cleaner. The
        # navy background gets auto-keyed in _load_brand_logo so what
        # actually paints is the orange stripe + sun + white wordmark
        # over the product image.
        _square_logo = Path(__file__).resolve().parent.parent.parent / "frontend" / "public" / "logo-square.png"
        _default_watermark_logo = (
            _square_logo if _square_logo.exists() else runner_module._default_logo_path()
        )
        self.watermark_logo_path = Path(
            os.environ.get(
                "LOCAL_VISION_WATERMARK_LOGO_PATH",
                str(_default_watermark_logo),
            )
        )
        self.watermark_corner = os.environ.get("LOCAL_VISION_WATERMARK_CORNER", "bottom_left").strip() or "bottom_left"
        # Tighter default: 8% width (~160px on a 2000px canvas) reads as
        # a brand badge, not a feature element. Override via env if needed.
        self.watermark_width_ratio = float(os.environ.get("LOCAL_VISION_WATERMARK_WIDTH_RATIO", "0.08"))
        self.watermark_opacity = max(20, min(255, int(os.environ.get("LOCAL_VISION_WATERMARK_OPACITY", "88"))))
        self.watermark_margin_ratio = float(os.environ.get("LOCAL_VISION_WATERMARK_MARGIN_RATIO", "0.022"))
        # Apr 24 2026: relaxed QA thresholds. Previous defaults rejected
        # ~80% of catalog assets; owner wants a much higher pass-through
        # rate now that watermarked-original fallbacks cover the tail.
        self.clip_drift_max = float(os.environ.get("LOCAL_VISION_CLIP_DRIFT_MAX", "3.5"))
        self.brisque_gain_min = float(os.environ.get("LOCAL_VISION_BRISQUE_GAIN_MIN", "8"))
        self.showcase_clip_drift_max = float(os.environ.get("LOCAL_VISION_SHOWCASE_CLIP_DRIFT_MAX", "11.0"))
        self.showcase_min_fill_ratio = float(os.environ.get("LOCAL_VISION_SHOWCASE_MIN_FILL_RATIO", "0.22"))
        self.showcase_max_fill_ratio = float(os.environ.get("LOCAL_VISION_SHOWCASE_MAX_FILL_RATIO", "0.92"))
        self.showcase_min_coverage = float(os.environ.get("LOCAL_VISION_SHOWCASE_MIN_COVERAGE", "0.03"))
        self.showcase_min_background_white_ratio = float(os.environ.get("LOCAL_VISION_SHOWCASE_MIN_BG_WHITE_RATIO", "0.45"))
        self.showcase_max_bottom_margin = float(os.environ.get("LOCAL_VISION_SHOWCASE_MAX_BOTTOM_MARGIN", "0.24"))
        self.identity_min_similarity = float(os.environ.get("LOCAL_VISION_IDENTITY_MIN_SIMILARITY", "0.76"))
        self.identity_drop_max = float(os.environ.get("LOCAL_VISION_IDENTITY_DROP_MAX", "0.12"))
        self.identity_retry_drop_max = float(os.environ.get("LOCAL_VISION_IDENTITY_RETRY_DROP_MAX", "0.07"))
        # Pipeline split: when True, human-detected assets go to Worker B
        # (SAM2 dehumanize) instead of skip+watermark.
        self.dehumanize_enabled = os.environ.get(
            "LOCAL_VISION_DEHUMANIZE_ENABLED", "true"
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        self.storage = S3UploadClient()
        self._source_processor = None
        self._source_model = None
        self._clip_processor = None
        self._clip_model = None
        self._brisque = None
        self._cv_face_detector = None
        self._cv_people_detector = None
        self._easyocr_reader = None
        self._easyocr_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._source_model_lock = threading.Lock()
        self._detector_lock = threading.Lock()
        self._enhancer_warm_lock = threading.Lock()
        self._enhancer_warmed = False

    @contextlib.contextmanager
    def _temporary_worker_dir(self, *, prefix: str):
        with tempfile.TemporaryDirectory(prefix=prefix, dir=str(self.temp_root)) as tmp_dir:
            tmp_path = Path(tmp_dir)
            active_marker = tmp_path / ".active"
            active_marker.write_text(
                json.dumps(
                    {
                        "worker_name": self.worker_name,
                        "pid": os.getpid(),
                        "created_at": time.time(),
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            try:
                yield tmp_path
            finally:
                try:
                    active_marker.unlink(missing_ok=True)
                except Exception:
                    pass

    def _headers(self) -> dict[str, str]:
        return {
            "X-Admin-API-Key": self.admin_api_key,
            "X-Admin-App": "true",
        }

    def claim_job(self) -> dict[str, Any] | None:
        if not self.base_url:
            raise RuntimeError("LOCAL_VISION_BASE_URL is required")
        response = requests.post(
            f"{self.base_url.rstrip('/')}/api/v1/admin/local-vision/claim-next",
            headers=self._headers(),
            json={"worker_name": self.worker_name},
            timeout=60,
        )
        response.raise_for_status()
        return response.json().get("job")

    def complete_job(self, product_id: str, assets: list[dict[str, Any]], summary: dict[str, Any]) -> None:
        response = requests.post(
            f"{self.base_url.rstrip('/')}/api/v1/admin/local-vision/products/{product_id}/complete",
            headers=self._headers(),
            json={
                "worker_name": self.worker_name,
                "assets": assets,
                "summary": summary,
            },
            timeout=120,
        )
        response.raise_for_status()

    def fail_job(self, product_id: str, error: str) -> None:
        response = requests.post(
            f"{self.base_url.rstrip('/')}/api/v1/admin/local-vision/products/{product_id}/fail",
            headers=self._headers(),
            json={"worker_name": self.worker_name, "error": error[:500]},
            timeout=60,
        )
        response.raise_for_status()

    def _download(self, url: str, path: Path) -> None:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        response = requests.get(url, headers=headers, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)

    def _log(self, message: str) -> None:
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)
        # Apr 30 2026 — any log activity ticks watchdog so long-running
        # products (multi-asset jobs, FLUX) don't trip the silent-hang timer.
        try:
            self._last_progress_ts = time.time()
        except Exception:
            pass

    def _build_asset_s3_key(self, product_id: str, asset_id: str) -> str:
        return f"products/{time.strftime('%Y/%m')}/{product_id}/vision/{asset_id.replace(':', '_')}.webp"

    def _build_download_error_result(self, asset_id: str, exc: Exception) -> dict[str, Any]:
        return {
            "asset_id": asset_id,
            "passed": False,
            "decision": "error",
            "metrics": {"notes": f"download_failed: {str(exc)[:100]}"},
        }

    def _safe_name(self, value: str) -> str:
        safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(value or ""))
        return safe.strip("_")[:120] or "asset"

    def _parse_rgb_triplet(self, raw: str, *, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
        try:
            parts = [segment.strip() for segment in str(raw or "").split(",")]
            if len(parts) != 3:
                return fallback
            return tuple(max(0, min(255, int(part))) for part in parts)
        except Exception:
            return fallback

    def _save_review_artifacts(
        self,
        *,
        product_id: str,
        asset_id: str,
        source_path: Path,
        output_path: Path | None,
        result: dict[str, Any],
    ) -> None:
        if not self.save_review_outputs:
            return
        try:
            review_path = self.review_dir / self._safe_name(product_id) / self._safe_name(asset_id)
            review_path.mkdir(parents=True, exist_ok=True)
            if source_path.exists():
                shutil.copy2(source_path, review_path / f"source{source_path.suffix or '.img'}")
            if output_path and output_path.exists():
                shutil.copy2(output_path, review_path / output_path.name)
                sidecar = output_path.with_suffix(".json")
                if sidecar.exists():
                    shutil.copy2(sidecar, review_path / sidecar.name)
            (review_path / "result.json").write_text(
                json.dumps(result, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001
            self._log(f"review_save_error product={product_id} asset={asset_id} error={str(exc)[:300]}")

    def _render_branded_blank_canvas(self, output_path: Path) -> None:
        """Render a 2000x2000 white canvas with only the JE Horizon watermark.

        Used for variant slots where the supplier source is unusable
        (lifestyle/text/human content) AND we can't remove the variant
        without breaking the storefront color picker. A blank-but-branded
        canvas is strictly better than shipping a wrong-product image.
        """
        canvas_size = int(self.showcase_canvas_max_size) or 2000
        canvas = Image.new(
            "RGBA",
            (canvas_size, canvas_size),
            (*self.showcase_background_color, 255),
        )
        branded = runner_module.apply_brand_watermark(
            canvas,
            logo_path=self.watermark_logo_path,
            corner=self.watermark_corner,
            width_ratio=self.watermark_width_ratio,
            opacity=self.watermark_opacity,
            margin_ratio=self.watermark_margin_ratio,
        )
        branded.convert("RGB").save(
            output_path,
            format="WEBP",
            quality=max(1, min(100, int(self.output_quality))),
            method=max(0, min(6, int(self.output_method))),
        )

    def _render_watermarked_original(self, source_path: Path, output_path: Path) -> None:
        # Apr 24 2026 catalog-uniformity contract: skip_original + fallback
        # outputs are letterboxed onto the same square white canvas the
        # enhanced pass uses, so every image the storefront sees (enhanced
        # or passthrough) shares the same 2000×2000 aspect and background.
        image = Image.open(source_path).convert("RGBA")
        canvas_size = int(self.showcase_canvas_max_size) or 2000
        src_w, src_h = image.size
        scale = 1.0
        if src_w > 0 and src_h > 0:
            scale = min(
                (canvas_size * 0.94) / float(src_w),
                (canvas_size * 0.94) / float(src_h),
            )
            scaled = image.resize(
                (max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))),
                Image.Resampling.LANCZOS,
            )
        else:
            scaled = image
        if scale > 1.02:
            # Fallback originals are still storefront assets. Give upscaled
            # lifestyle/source images a light retail polish without changing
            # product identity.
            scaled = scaled.filter(ImageFilter.UnsharpMask(radius=1.2, percent=115, threshold=3))
            scaled = ImageEnhance.Sharpness(scaled).enhance(1.08)
            scaled = ImageEnhance.Contrast(scaled).enhance(1.03)
        canvas = Image.new(
            "RGBA",
            (canvas_size, canvas_size),
            (*self.showcase_background_color, 255),
        )
        paste_x = max(0, (canvas_size - scaled.size[0]) // 2)
        paste_y = max(0, (canvas_size - scaled.size[1]) // 2)
        canvas.alpha_composite(scaled, (paste_x, paste_y))
        branded = runner_module.apply_brand_watermark(
            canvas,
            logo_path=self.watermark_logo_path,
            corner=self.watermark_corner,
            width_ratio=self.watermark_width_ratio,
            opacity=self.watermark_opacity,
            margin_ratio=self.watermark_margin_ratio,
        )
        branded.convert("RGB").save(
            output_path,
            format="WEBP",
            quality=max(1, min(100, int(self.output_quality))),
            method=max(0, min(6, int(self.output_method))),
        )

    def _render_flux_repaint(self, source_path: Path, output_path: Path) -> None:
        """Apr 27 2026 — FLUX-Fill background repaint.

        Dual-worker pipeline: per-product workers DEFER FLUX. When the
        worker decides FLUX is needed, raise FluxDeferred so the caller
        marks the asset `flux_pending=true` and keeps moving. The bulk-
        FLUX worker (LOCAL_VISION_WORKER_ROLE=flux) drains the deferred
        backlog as a separate pass after the main enhancement queue is
        empty. Loads FLUX once, processes all flagged assets serially.

        Workers in `fast` role short-circuit here. Workers in `flux` role
        run the inner render path normally.
        """
        role = os.environ.get("LOCAL_VISION_WORKER_ROLE", "fast").strip().lower()
        if role == "fast":
            raise FluxDeferred("flux_deferred_to_bulk_pass")
        return self._render_flux_repaint_inner(source_path, output_path)

    def _render_flux_repaint_inner(self, source_path: Path, output_path: Path) -> None:
        """The actual FLUX render — only the bulk-FLUX worker reaches here."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mask_path = tmp_path / "mask.png"
            flux_out_path = tmp_path / "flux_out.png"

            # 1. BiRefNet mask.
            with Image.open(source_path) as src_img:
                rgb = src_img.convert("RGB")
                _, mask = runner_module.remove_background(
                    rgb,
                    model_id=self.rmbg_model_id,
                    input_size=int(self.rmbg_input_size),
                )
            mask.save(mask_path, "PNG")

            # 1b. Transparent / mesh / glass guard (Apr 26 2026).
            # FLUX cannot fix through-product content (gazebo mesh, glass
            # shelves) — the mask correctly identifies the product as
            # foreground, but background-only repaint leaves visible
            # through-mask content untouched. Bail out and let the caller
            # fall back to the standard watermarked-original path.
            try:
                import sys as _sys
                _sys.path.insert(0, str(Path(__file__).parent))
                from local_vision_quality_gate import detect_transparent_product
                if detect_transparent_product(mask):
                    self._log(
                        "flux_skipped reason=transparent_product"
                    )
                    raise RuntimeError("transparent_product_skip_flux")
            except RuntimeError:
                raise
            except Exception as exc:
                # Detector failure is non-fatal — proceed with FLUX.
                self._log(f"transparent_detector_error err={str(exc)[:200]}")

            bg_prompt = os.environ.get(
                "LOCAL_VISION_GENERATIVE_BACKGROUND_PROMPT",
                "clean white seamless studio backdrop, soft diffused lighting, "
                "high-end e-commerce product photography, no shadows, no text",
            )
            steps = int(os.environ.get("LOCAL_VISION_GENERATIVE_STEPS", "28"))
            guidance = float(os.environ.get("LOCAL_VISION_GENERATIVE_GUIDANCE", "30.0"))

            # 2a. HTTP transport (preferred — FLUX stays resident).
            server_url = os.environ.get("LOCAL_FLUX_SERVER_URL", "").strip().rstrip("/")
            used_http = False
            if server_url:
                try:
                    self._flux_via_http(
                        server_url=server_url,
                        source_path=source_path,
                        mask_path=mask_path,
                        prompt=bg_prompt,
                        steps=steps,
                        guidance=guidance,
                        output_path=flux_out_path,
                    )
                    used_http = True
                except Exception as exc:
                    self._log(
                        f"flux_http_failed url={server_url} err={str(exc)[:200]} "
                        f"— falling back to in-process load"
                    )

            # 2b. In-process fallback (slow path; pays cold-load tax).
            if not used_http:
                # Evict AuraSR to free VRAM for FLUX. The model auto-reloads
                # on the next normal asset.
                self._evict_enhancer_for_flux()
                import local_vision_generative_runner as flux_runner
                try:
                    flux_runner.inpaint_background(
                        source_path=source_path,
                        mask_path=mask_path,
                        prompt=bg_prompt,
                        output_path=flux_out_path,
                        steps=steps,
                        guidance_scale=guidance,
                        seed=42,
                    )
                finally:
                    # Apr 26 2026 — CRITICAL: evict FLUX after each call so
                    # the next asset's FLUX load doesn't deadlock with
                    # leftover bnb-quantized weights pinning VRAM. Without
                    # this, asset 2's FLUX call hangs at 100% GPU util with
                    # no inference progress (observed in production at
                    # 03:40-03:48 — worker had to be killed by supervisor).
                    try:
                        flux_runner._evict_inpaint_pipe()
                    except Exception as exc:
                        self._log(f"flux_evict_failed err={str(exc)[:200]}")

            # 3+4. Letterbox + watermark via the same skip_original path.
            self._render_watermarked_original(flux_out_path, output_path)

    async def _prepare_asset_downloads(
        self,
        asset: dict[str, Any],
        *,
        job_tmp_path: Path,
        download_semaphore: asyncio.Semaphore,
    ) -> PreparedAsset | dict[str, Any]:
        asset_id = str(asset.get("asset_id") or "").strip()
        prompt = str(asset.get("prompt") or "").strip()
        label = str(asset.get("variant_label") or "Product").strip()
        asset_tmp_path = job_tmp_path / self._safe_name(asset_id)
        asset_tmp_path.mkdir(parents=True, exist_ok=True)
        source_path = asset_tmp_path / f"{asset_id.replace(':', '_')}-src"
        output_path = asset_tmp_path / f"{asset_id.replace(':', '_')}-out.webp"
        reference_paths: list[Path] = []

        download_started = time.perf_counter()
        try:
            source_url = str(asset["source_url"]).strip()
            if "www.doba.com/product/" in source_url:
                raise ValueError(f"URL is a product page, not an image: {source_url}")
            async with download_semaphore:
                await asyncio.to_thread(self._download, source_url, source_path)
        except Exception as exc:
            return self._build_download_error_result(asset_id, exc)

        for index, ref_url in enumerate(asset.get("reference_urls") or []):
            if not ref_url or "www.doba.com/product/" in str(ref_url):
                continue
            ref_path = asset_tmp_path / f"{asset_id.replace(':', '_')}-ref-{index}.img"
            try:
                async with download_semaphore:
                    await asyncio.to_thread(self._download, str(ref_url), ref_path)
                reference_paths.append(ref_path)
            except Exception:
                continue

        return PreparedAsset(
            asset=asset,
            asset_id=asset_id,
            prompt=prompt,
            label=label,
            source_path=source_path,
            output_path=output_path,
            reference_paths=reference_paths,
            download_seconds=time.perf_counter() - download_started,
        )

    async def _run_enhancer(self, source_path: Path, output_path: Path, prompt: str, denoise_strength: float) -> str:
        import local_vision_rmbg_realesrgan_runner as runner_module

        def _run():
            runner_module.run(
                source_path,
                output_path,
                rmbg_model_id=self.rmbg_model_id,
                rmbg_input_size=self.rmbg_input_size,
                sr_model_name=self.sr_model_name,
                sr_denoise_strength=denoise_strength,
                sr_tile=self.sr_tile,
                sr_outscale=self.sr_outscale,
                mask_threshold=self.mask_threshold,
                mask_padding=self.mask_padding,
                matte_color=(255, 255, 255),
                showcase_target_fill_ratio=self.showcase_target_fill_ratio,
                showcase_bottom_margin_ratio=self.showcase_bottom_margin_ratio,
                showcase_background_color=self.showcase_background_color,
                showcase_canvas_min_size=self.showcase_canvas_min_size,
                showcase_canvas_max_size=self.showcase_canvas_max_size,
                output_quality=self.output_quality,
                output_method=self.output_method,
                watermark_logo_path=self.watermark_logo_path,
                watermark_corner=self.watermark_corner,
                watermark_width_ratio=self.watermark_width_ratio,
                watermark_opacity=self.watermark_opacity,
                watermark_margin_ratio=self.watermark_margin_ratio,
            )

        await asyncio.to_thread(_run)
        return "internal_runner_aurasr"

    def _warm_enhancer_models(self) -> None:
        if self._enhancer_warmed:
            return
        with self._enhancer_warm_lock:
            if self._enhancer_warmed:
                return
            runner_module.warm_models(
                rmbg_model_id=self.rmbg_model_id,
                sr_model_name=self.sr_model_name,
            )
            self._enhancer_warmed = True

    def _evict_enhancer_for_flux(self) -> None:
        """Apr 26 2026 — free AuraSR VRAM (~6GB) so an in-process FLUX load
        fits the 16GB box. Idempotent. The next normal asset triggers a
        re-warm via _warm_enhancer_models (cached on disk; ~5s reload)."""
        try:
            with self._enhancer_warm_lock:
                if hasattr(runner_module, "evict_models"):
                    runner_module.evict_models()
                # Best-effort: torch.cuda.empty_cache to release fragments.
                try:
                    import gc
                    import torch
                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                self._enhancer_warmed = False
            self._log("enhancer_evicted_for_flux")
        except Exception as exc:
            self._log(f"enhancer_evict_failed err={str(exc)[:200]}")

    def _flux_via_http(
        self,
        *,
        server_url: str,
        source_path: Path,
        mask_path: Path,
        prompt: str,
        steps: int,
        guidance: float,
        output_path: Path,
    ) -> None:
        """POST a repaint to the persistent FLUX server. The server holds
        FLUX in VRAM, so this is the fast path (no cold-load).

        Raises on any failure (404, 5xx, network, image decode). Caller
        falls back to in-process FLUX.
        """
        import base64
        import httpx

        with open(source_path, "rb") as f:
            src_b64 = base64.b64encode(f.read()).decode("ascii")
        with open(mask_path, "rb") as f:
            mask_b64 = base64.b64encode(f.read()).decode("ascii")

        # /health probe first — cheap (~1ms). Skips the round-trip if the
        # server is up but FLUX isn't loaded (would race with another caller
        # cold-loading; not safe to trigger that from here).
        with httpx.Client(timeout=900.0) as client:
            try:
                hc = client.get(f"{server_url}/health", timeout=5.0)
                hc.raise_for_status()
                hd = hc.json()
                if not hd.get("ok"):
                    raise RuntimeError(f"server unhealthy: {hd}")
                if not hd.get("loaded"):
                    # Server alive but FLUX not yet resident. We could ping
                    # /repaint anyway (it loads on first request), but that
                    # blocks for ~30s — caller treats this as a soft fail and
                    # re-tries via in-process. For now we DO call it: the
                    # server's preload should have run, and if not, it's
                    # still better than re-cold-loading in our process.
                    self._log("flux_server_not_loaded warming via /repaint")
            except Exception as exc:
                raise RuntimeError(f"server unreachable: {exc}")

            payload = {
                "source_b64": src_b64,
                "mask_b64": mask_b64,
                "prompt": prompt,
                "steps": int(steps),
                "guidance": float(guidance),
                "seed": 42,
            }
            r = client.post(f"{server_url}/repaint", json=payload, timeout=900.0)
            r.raise_for_status()
            data = r.json()
        out_b64 = data.get("image_b64") or ""
        if not out_b64:
            raise RuntimeError("server returned no image_b64")
        with open(output_path, "wb") as f:
            f.write(base64.b64decode(out_b64))
        self._log(
            f"flux_http_done elapsed={data.get('elapsed_s', 0):.1f}s "
            f"size={data.get('width')}x{data.get('height')}"
        )

    async def _upload_output(
        self,
        *,
        product_id: str,
        asset_id: str,
        output_path: Path,
        result: dict[str, Any],
        upload_semaphore: asyncio.Semaphore,
        started: float,
        download_seconds: float,
        gpu_seconds: float,
        source_path: Optional[Path] = None,
        product_title: Optional[str] = None,
    ) -> None:
        # Apr 26 2026 — POST-RENDER QA. Catches catastrophic outputs that
        # passed earlier gates (preflight + dehumanize + threshold) but
        # contain skin pixels (botched dehumanize) or fragmented foreground.
        # The bracelet incident (chopped arm on white canvas) was the
        # trigger: SAM2 mask was imperfect, output looked sharp+exposed
        # so it passed CLIP/BRISQUE, but visually it was unusable.
        try:
            import sys as _sys
            _sys.path.insert(0, str(Path(__file__).parent))
            from local_vision_post_render_qa import decide_output

            with open(output_path, "rb") as _f:
                _final_bytes = _f.read()

            metrics_in = result.get("metrics") or {}
            verdict = decide_output(
                _final_bytes,
                source_kind=str(metrics_in.get("source_kind") or ""),
                product_title=product_title,
            )
            result.setdefault("metrics", {}).update(
                {"post_render_qa": verdict.get("metrics", {})}
            )

            # Owner directive 2026-04-27 v3 — re-audit caught English text
            # overlays slipping through ("360° degree rotation", "Automatic
            # food replenishment..."). Run easyocr on the OUTPUT and reject
            # if text-bbox coverage > 5% of canvas. Foreign-text was already
            # caught at preflight; this catches any-language overlay on the
            # final render.
            try:
                from PIL import Image as _PIL
                _output_img = _PIL.open(output_path).convert("RGB")
                text_density = self._detect_output_text_density(_output_img)
                result["metrics"]["post_render_qa"]["output_text_density"] = round(text_density, 4)
                # Apr 30 2026 — owner directive: clean text instead of
                # rejecting. Run OpenCV inpaint over detected text regions,
                # then re-check density. Only reject if cleaning fails to
                # bring density under threshold.
                if text_density > 0.05 and verdict.get("action") != "reject":
                    cleaned_img, regions_removed, area_cleaned = self._clean_text_overlays(_output_img)
                    if regions_removed > 0:
                        post_clean_density = self._detect_output_text_density(cleaned_img)
                        result["metrics"]["post_render_qa"]["text_overlay_cleaned"] = {
                            "regions_removed": regions_removed,
                            "area_cleaned": round(area_cleaned, 4),
                            "post_clean_density": round(post_clean_density, 4),
                        }
                        if post_clean_density <= 0.05:
                            self._log(
                                f"post_render_text_cleaned product={product_id} asset={asset_id} "
                                f"removed={regions_removed} pre={text_density:.3f} post={post_clean_density:.3f}"
                            )
                            cleaned_img.save(output_path, "WEBP", quality=92, method=6)
                            _output_img = cleaned_img
                            text_density = post_clean_density
                            result["metrics"]["post_render_qa"]["output_text_density"] = round(text_density, 4)
                if text_density > 0.05 and verdict.get("action") != "reject":
                    self._log(
                        f"post_render_text_density_reject product={product_id} asset={asset_id} "
                        f"text_density={text_density:.3f} > 0.05 (post-clean)"
                    )
                    verdict = {
                        "action": "reject",
                        "reason": f"output_text_density={text_density:.3f} > 0.05 (text overlay uncleanable)",
                        "metrics": verdict.get("metrics", {}),
                    }
                # Apr 27 2026 — brand-plaque detector. Catches small competitor
                # logos that text-density misses (owner audit found a "MIA K.
                # COLLECTION" gold plaque <0.5% canvas slipped through 5%
                # threshold). Independent of canvas size.
                if verdict.get("action") != "reject":
                    is_brand, brand_match = self._detect_brand_plaque(_output_img)
                    if is_brand:
                        result["metrics"]["post_render_qa"]["brand_plaque_text"] = brand_match[:120]
                        self._log(
                            f"post_render_brand_plaque_reject product={product_id} asset={asset_id} "
                            f"matched='{brand_match[:80]}'"
                        )
                        verdict = {
                            "action": "reject",
                            "reason": f"brand_plaque_detected='{brand_match[:80]}' (competitor brand on output)",
                            "metrics": verdict.get("metrics", {}),
                        }
            except Exception as _td_exc:
                self._log(f"output_text_density_check_error err={str(_td_exc)[:160]}")
            if verdict.get("action") == "reject":
                reject_reason = str(verdict.get("reason", ""))
                self._log(
                    f"post_render_qa_reject product={product_id} asset={asset_id} "
                    f"reason={reject_reason}"
                )
                # Apr 27 2026 — distinguish two reject paths:
                # 1) Source is supplier-junk (infographic/lifestyle/collage/
                #    worn_or_held) AND post-render still has skin pixels OR
                #    multi-component fragmentation. Stamping a watermark on
                #    the raw supplier collage ships supplier text + humans +
                #    "US Seller" banners. HARD REMOVE — no upload, asset
                #    falls back to the original_media_backup so the gallery
                #    just loses this slot instead of shipping garbage.
                # 2) Source was a clean product but render glitched
                #    (botched dehumanize on a held-product source). Falling
                #    back to a watermarked supplier original is acceptable
                #    because the original was itself a clean photo.
                metrics_for_route = result.get("metrics") or {}
                src_kind = str(metrics_for_route.get("source_kind") or "").strip().lower()
                # Owner directive 2026-04-27: only `collage_multi_view` is a
                # hard reject. Every other source kind — infographic, lifestyle,
                # worn_or_held, foreign_text — must be cleaned and recovered.
                # The post-render QA fallback ships a 2000×2000 white-canvas
                # watermarked supplier original so the gallery never collapses.
                # GAPS_AND_BUGS quality audit: product 682daa03 flipped ACTIVE
                # with 0/21 passing assets because all 21 were hard-removed.
                supplier_junk_kinds = {
                    "collage_multi_view",
                }
                # Owner directive 2026-04-27: variant assets are NEVER
                # removed even when they classify as collage. The variant
                # image is the swatch for the color/option picker; losing
                # it breaks storefront variant selection. Variant collages
                # fall back to a watermarked-original on the white canvas.
                is_variant_asset = str(asset_id).startswith("variant:")
                if src_kind in supplier_junk_kinds and not is_variant_asset:
                    self._log(
                        f"post_render_qa_hard_remove product={product_id} asset={asset_id} "
                        f"src_kind={src_kind} reason={reject_reason} "
                        f"(collage-only hard-reject, product asset)"
                    )
                    result["passed"] = False
                    result["decision"] = "remove"
                    result["metrics"]["post_render_qa_action"] = "hard_remove_collage"
                    return
                # Owner directive 2026-04-27 v4 — re-audit at 11:20 EDT
                # found v3 was too aggressive: 94 assets/2.5hr hard-removed
                # because src_kind=infographic_text + skin_share>0.03 fired
                # on beige/tan supplier products. Net catalog pass rate ~25%.
                #
                # Owner ruling: only `collage_multi_view` is hard-killed.
                # Every other source kind (infographic_text, lifestyle_scene,
                # worn_or_held, foreign_text_on_product, unknown) ships a
                # watermarked-original fallback so the gallery never collapses.
                # The text-density gate (>5% literal text) stays as a separate
                # hard reject so we don't ship "360° rotation" overlays.
                fallback_eligible_kinds = {
                    "clean_product",
                    "clean_product_structure",
                    "infographic_text",
                    "lifestyle_scene",
                    "worn_or_held",
                    "foreign_text_on_product",
                    "",  # unknown / unclassified
                }
                # Apr 27 v4: text-density rejects must NOT fall back when
                # source itself is text-bearing — the watermarked-original
                # would ship the same text. Only allow fallback for clean
                # source kinds when reject reason is text density.
                # v5 (17:00): brand-plaque rejects ALWAYS hard-remove,
                # regardless of source kind — the supplier original WILL
                # have the same brand mark, so falling back ships the
                # offender. Better to drop the asset than ship a competitor
                # brand on storefront.
                _is_text_density_reject = "output_text_density" in reject_reason
                _is_brand_plaque_reject = "brand_plaque_detected" in reject_reason
                _src_is_clean = src_kind in {"clean_product", "clean_product_structure"}
                if _is_brand_plaque_reject:
                    self._log(
                        f"post_render_qa_hard_remove_brand product={product_id} asset={asset_id} "
                        f"src_kind={src_kind} reason={reject_reason} "
                        f"(brand-plaque on output: original would ship same brand)"
                    )
                    result["passed"] = False
                    result["decision"] = "remove"
                    result["metrics"]["post_render_qa_action"] = "hard_remove_brand_plaque"
                    return
                if _is_text_density_reject and not _src_is_clean:
                    self._log(
                        f"post_render_qa_hard_remove_text product={product_id} asset={asset_id} "
                        f"src_kind={src_kind} reason={reject_reason} "
                        f"(text-bearing source: original would ship same text)"
                    )
                    result["passed"] = False
                    result["decision"] = "remove"
                    result["metrics"]["post_render_qa_action"] = "hard_remove_text_density"
                    return
                if src_kind in fallback_eligible_kinds and source_path and Path(source_path).exists():
                    try:
                        self._render_watermarked_original(Path(source_path), output_path)
                        result["decision"] = "skip_original_post_qa_veto"
                        result["passed"] = True
                        result["metrics"]["post_render_qa_action"] = "rejected_to_skip_original"
                        return
                    except Exception as exc:
                        self._log(
                            f"post_render_qa_fallback_failed product={product_id} "
                            f"asset={asset_id} err={str(exc)[:200]}"
                        )
                        result["passed"] = False
                        result["decision"] = "remove"
                        return  # don't upload

                # Non-clean source with failing enhancement.
                if is_variant_asset:
                    # Variant slot must be filled — ship a branded blank canvas.
                    try:
                        self._render_branded_blank_canvas(output_path)
                        result["decision"] = "skip_original_post_qa_veto"
                        result["passed"] = True
                        result["metrics"]["post_render_qa_action"] = "blank_canvas_for_variant"
                        self._log(
                            f"post_render_qa_blank_for_variant product={product_id} "
                            f"asset={asset_id} src_kind={src_kind} (preserves variant slot)"
                        )
                        return
                    except Exception as exc:
                        self._log(
                            f"post_render_qa_blank_canvas_failed product={product_id} "
                            f"asset={asset_id} err={str(exc)[:200]}"
                        )
                        result["passed"] = False
                        result["decision"] = "remove"
                        return

                # Product asset with non-clean source + failing enhancement → remove.
                self._log(
                    f"post_render_qa_remove_unclean_source product={product_id} "
                    f"asset={asset_id} src_kind={src_kind} reason={reject_reason} "
                    f"(refusing to ship watermarked-source for non-clean kind)"
                )
                result["passed"] = False
                result["decision"] = "remove"
                result["metrics"]["post_render_qa_action"] = "remove_unclean_source"
                return
        except Exception as exc:
            self._log(f"post_render_qa_error product={product_id} asset={asset_id} err={str(exc)[:200]}")

        upload_seconds = 0.0
        enhanced_url = None
        try:
            upload_started = time.perf_counter()
            async with upload_semaphore:
                enhanced_url = await self.storage.upload_local_file(
                    local_path=str(output_path),
                    s3_key=self._build_asset_s3_key(product_id, asset_id),
                    content_type="image/webp",
                )
            upload_seconds = time.perf_counter() - upload_started
        except Exception as exc:
            self._log(f"upload_error product={product_id} asset={asset_id} error={str(exc)[:300]}")
        result["enhanced_url"] = enhanced_url
        total_seconds = time.perf_counter() - started
        self._log(
            "asset_done "
            f"product={product_id} asset={asset_id} decision={result.get('decision')} "
            f"passed={result.get('passed')} total={total_seconds:.1f}s "
            f"download={download_seconds:.1f}s gpu={gpu_seconds:.1f}s upload={upload_seconds:.1f}s "
            f"enhanced_url={enhanced_url or ''}"
        )

    async def _process_prepared_asset(
        self,
        product_id: str,
        prepared: PreparedAsset,
        *,
        gpu_semaphore: asyncio.Semaphore,
        upload_semaphore: asyncio.Semaphore,
    ) -> tuple[dict[str, Any], asyncio.Task | None]:
        asset_id = prepared.asset_id
        started = time.perf_counter()
        gpu_started = time.perf_counter()
        async with gpu_semaphore:
            source_assessment = SourceAssessment(
                denoise_strength=0.35,
                source_kind="unknown",
                source_confidence=0.0,
                clean_confidence=0.0,
                scores={},
                structure={},
                should_enhance=True,
                detectors={},
            )
            try:
                source_assessment = await asyncio.to_thread(self._assess_source_image, prepared.source_path)
                if not source_assessment.should_enhance:
                    decision = str(source_assessment.preflight_decision or "skip_original").strip().lower() or "skip_original"
                    # Apr 25 2026 owner rule: the only hard storefront reject is
                    # a collage/multi-view source. Humans route through Worker B;
                    # every other non-showcase or failed single-product source
                    # remains available as a branded original fallback.
                    human_reject_kinds = {
                        "worn_or_held",
                        "worn_or_held_absolute",
                        "worn_or_held_ambiguous",
                        "worn_or_held_detected",
                    }
                    original_source_kind = str(source_assessment.source_kind or "").strip().lower()
                    # Pipeline split (Apr 2026): humans → Worker B (SAM2)
                    # instead of skip+watermark. Backend's apply_local_vision_results
                    # picks up needs_dehumanize and queues phase=dehumanize_pending.
                    needs_dehumanize = (
                        (
                            original_source_kind in human_reject_kinds
                            or original_source_kind.startswith("worn_or_held_")
                        )
                        and bool(getattr(self, "dehumanize_enabled", True))
                    )
                    if needs_dehumanize:
                        decision = "needs_dehumanize"
                    elif decision == "remove" and original_source_kind != "collage_multi_view":
                        decision = "skip_original"
                    elif decision == "remove" and str(asset_id).startswith("variant:"):
                        # Owner directive 2026-04-27: variant images are
                        # storefront swatches — never remove, even on
                        # collage classification. Fall back to watermarked
                        # original so the color picker keeps the slot.
                        decision = "skip_original"
                    if decision == "skip_original":
                        # Apr 26 2026 — generative replacement branch. When env flag
                        # is on AND source isn't a human/collage hard-reject, try
                        # FLUX-Fill background repaint before falling back to a
                        # watermarked-original. The runner composites the original
                        # product silhouette back over the result so the product
                        # itself is byte-identical (anti-hallucination).
                        flux_used = False
                        flux_deferred = False
                        if (
                            os.environ.get("LOCAL_VISION_GENERATIVE_FALLBACK_ENABLED", "false").lower() == "true"
                            and not needs_dehumanize
                            and original_source_kind not in {"collage_multi_view"}
                        ):
                            try:
                                await asyncio.to_thread(
                                    self._render_flux_repaint,
                                    prepared.source_path,
                                    prepared.output_path,
                                )
                                flux_used = True
                                decision = "flux_repaint"
                            except FluxDeferred:
                                # Apr 27 2026 — `fast` workers defer FLUX so they
                                # don't pay the ~9 min cold-load tax per asset.
                                # Mark this asset for the bulk-FLUX worker pass
                                # and emit a watermarked-original placeholder
                                # in the meantime (storefront still has SOMETHING
                                # branded — better than a raw supplier collage).
                                flux_deferred = True
                                decision = "skip_original_flux_pending"
                                self._log(
                                    f"flux_deferred product={product_id} asset={asset_id} "
                                    f"kind={original_source_kind}"
                                )
                            except Exception as exc:
                                self._log(
                                    f"flux_fallback_error product={product_id} asset={asset_id} "
                                    f"error={str(exc)[:200]}"
                                )
                        if not flux_used:
                            await asyncio.to_thread(
                                self._render_watermarked_original,
                                prepared.source_path,
                                prepared.output_path,
                            )
                    result = {
                        "asset_id": asset_id,
                        "passed": decision in {"skip_original", "flux_repaint", "skip_original_flux_pending"},
                        "decision": decision,
                        "needs_dehumanize": needs_dehumanize,
                        "dehumanize_reason": original_source_kind if needs_dehumanize else None,
                        "flux_pending": bool(flux_deferred) if 'flux_deferred' in locals() else False,
                        "retry_recommended": False,
                        "enhanced_url": None,
                        "metrics": {
                            "qa_decision": decision,
                            "notes": source_assessment.notes,
                            "source_kind": source_assessment.source_kind,
                            "source_confidence": source_assessment.source_confidence,
                            "clean_product_confidence": source_assessment.clean_confidence,
                            "source_scores": source_assessment.scores,
                            "source_structure": source_assessment.structure,
                            "human_detectors": source_assessment.detectors or {},
                            "needs_dehumanize": needs_dehumanize,
                            "flux_pending": bool(flux_deferred) if 'flux_deferred' in locals() else False,
                        },
                    }
                    self._save_review_artifacts(
                        product_id=product_id,
                        asset_id=asset_id,
                        source_path=prepared.source_path,
                        output_path=prepared.output_path,
                        result=result,
                    )
                    self._log(
                        f"{'asset_skipped' if decision == 'skip_original' else 'asset_removed_source'} "
                        f"product={product_id} asset={asset_id} kind={source_assessment.source_kind} "
                        f"confidence={source_assessment.source_confidence:.3f} clean={source_assessment.clean_confidence:.3f}"
                    )
                    gpu_seconds = time.perf_counter() - gpu_started
                    upload_task = None
                    # `flux_repaint` is treated as an enhanced output for upload purposes.
                    # `skip_original_flux_pending` also uploads the watermarked-original
                    # placeholder so the storefront has a branded asset while waiting for
                    # the bulk-FLUX worker to replace it.
                    if decision in {"skip_original", "flux_repaint", "skip_original_flux_pending"} and not self.disable_upload:
                        upload_task = asyncio.create_task(
                            self._upload_output(
                                product_id=product_id,
                                asset_id=asset_id,
                                output_path=prepared.output_path,
                                result=result,
                                upload_semaphore=upload_semaphore,
                                started=started,
                                download_seconds=prepared.download_seconds,
                                gpu_seconds=gpu_seconds,
                                source_path=prepared.source_path,
                                product_title=prepared.label,
                            )
                        )
                    else:
                        total_seconds = time.perf_counter() - started
                        self._log(
                            "asset_done "
                            f"product={product_id} asset={asset_id} decision={decision} "
                            f"passed={decision == 'skip_original'} total={total_seconds:.1f}s "
                            f"download={prepared.download_seconds:.1f}s gpu={gpu_seconds:.1f}s upload=0.0s "
                            "enhanced_url="
                        )
                    return result, upload_task
            except Exception as exc:
                self._log(f"source_preflight_error product={product_id} asset={asset_id} error={str(exc)[:300]}")

            runner = await self._run_enhancer(
                prepared.source_path,
                prepared.output_path,
                prepared.prompt,
                source_assessment.denoise_strength,
            )
            metrics = await asyncio.to_thread(
                self._qa_metrics,
                prepared.source_path,
                prepared.output_path,
                prepared.label,
                reference_paths=prepared.reference_paths,
            )
        gpu_seconds = time.perf_counter() - gpu_started

        result = {
            "asset_id": asset_id,
            "runner": runner,
            "passed": metrics.passed,
            "decision": metrics.qa_decision,
            "retry_recommended": metrics.qa_decision == "retry_once",
            "extra_rinse_profile": metrics.extra_rinse_profile,
            "enhanced_url": None,
            "metrics": {
                "clip_drift": metrics.clip_drift,
                "brisque_gain": metrics.brisque_gain,
                "reference_count": metrics.reference_count,
                "identity_similarity_before": metrics.identity_similarity_before,
                "identity_similarity_after": metrics.identity_similarity_after,
                "identity_similarity_delta": metrics.identity_similarity_delta,
                "foreground_coverage": metrics.foreground_coverage,
                "subject_fill_ratio": metrics.subject_fill_ratio,
                "background_white_ratio": metrics.background_white_ratio,
                "background_clean_ratio": metrics.background_clean_ratio,
                "bottom_margin_ratio": metrics.bottom_margin_ratio,
                "largest_component_share": metrics.largest_component_share,
                "qa_mode": metrics.qa_mode,
                "qa_decision": metrics.qa_decision,
                "extra_rinse_profile": metrics.extra_rinse_profile,
                "notes": metrics.notes,
                "source_kind": source_assessment.source_kind,
                "source_confidence": source_assessment.source_confidence,
                "clean_product_confidence": source_assessment.clean_confidence,
                "source_scores": source_assessment.scores,
                "source_structure": source_assessment.structure,
                "human_detectors": source_assessment.detectors or {},
            },
        }
        self._save_review_artifacts(
            product_id=product_id,
            asset_id=asset_id,
            source_path=prepared.source_path,
            output_path=prepared.output_path,
            result=result,
        )

        # Apr 24 2026: "every image gets a branded version" contract.
        # Previously only pass-decisions uploaded. That meant QA-rejected
        # photos fell back to the raw (unbranded, cluttered) supplier URL
        # on the storefront — visually inconsistent and off-brand.
        # New rule: any image that got past preflight (i.e. not a
        # human-in-frame source rejection) emits a watermarked-original
        # as a branded fallback, and we flip the decision to skip_original
        # so the service layer promotes it to storefront.
        upload_task = None
        effective_passed = metrics.passed
        if not metrics.passed and not self.disable_upload:
            try:
                await asyncio.to_thread(
                    self._render_watermarked_original,
                    prepared.source_path,
                    prepared.output_path,
                )
                original_decision = str(metrics.qa_decision or "").strip().lower()
                result["decision"] = "skip_original"
                result["passed"] = True
                result["retry_recommended"] = False
                result["metrics"]["qa_decision"] = "skip_original"
                existing_notes = str(result["metrics"].get("notes") or "").strip()
                fallback_note = f"watermarked_fallback:{original_decision}" if original_decision else "watermarked_fallback"
                result["metrics"]["notes"] = (
                    f"{existing_notes};{fallback_note}" if existing_notes else fallback_note
                )
                effective_passed = True
            except Exception as exc:  # noqa: BLE001
                self._log(
                    f"watermark_fallback_error product={product_id} asset={asset_id} "
                    f"error={str(exc)[:300]}"
                )
        if effective_passed and not self.disable_upload:
            self._log(
                "asset_ready "
                f"product={product_id} asset={asset_id} decision={result.get('decision')} "
                f"passed={effective_passed} download={prepared.download_seconds:.1f}s gpu={gpu_seconds:.1f}s upload=queued"
            )
            upload_task = asyncio.create_task(
                self._upload_output(
                    product_id=product_id,
                    asset_id=asset_id,
                    output_path=prepared.output_path,
                    result=result,
                    upload_semaphore=upload_semaphore,
                    started=started,
                    download_seconds=prepared.download_seconds,
                    gpu_seconds=gpu_seconds,
                    source_path=prepared.source_path,
                    product_title=prepared.label,
                )
            )
        else:
            total_seconds = time.perf_counter() - started
            self._log(
                "asset_done "
                f"product={product_id} asset={asset_id} decision={result.get('decision')} "
                f"passed={effective_passed} total={total_seconds:.1f}s "
                f"download={prepared.download_seconds:.1f}s gpu={gpu_seconds:.1f}s upload=0.0s "
                "enhanced_url="
            )
        return result, upload_task

    def _ensure_clip(self):
        from transformers import AutoProcessor, CLIPModel
        import torch

        with self._model_lock:
            if self._clip_processor is None or self._clip_model is None:
                model_id = "openai/clip-vit-large-patch14"
                self._clip_processor = AutoProcessor.from_pretrained(model_id)
                model = CLIPModel.from_pretrained(model_id)
                if torch.cuda.is_available():
                    model.to("cuda")
                model.eval()
                self._clip_model = model
        return self._clip_processor, self._clip_model

    def _ensure_source_classifier(self):
        from transformers import AutoModel, AutoProcessor
        import torch

        with self._source_model_lock:
            if self._source_processor is None or self._source_model is None:
                model_id = self.source_model_id
                try:
                    self._source_processor = AutoProcessor.from_pretrained(model_id)
                    model = AutoModel.from_pretrained(model_id)
                except Exception as exc:
                    fallback_id = self.source_model_fallback_id
                    if not fallback_id or fallback_id == model_id:
                        raise
                    self._log(
                        f"source_model_fallback primary={model_id} "
                        f"fallback={fallback_id} error={str(exc)[:240]}"
                    )
                    self._source_processor = AutoProcessor.from_pretrained(fallback_id)
                    model = AutoModel.from_pretrained(fallback_id)
                if torch.cuda.is_available():
                    model.to("cuda")
                model.eval()
                self._source_model = model
        return self._source_processor, self._source_model

    def _source_prompt_scores(self, image: Image.Image) -> dict[str, float]:
        prompts = {
            "clean_product": "a clean studio ecommerce product photo of a product or included accessories on a white background with no human, no skin, and no person visible",
            "infographic_text": "an ecommerce infographic or marketing graphic with text labels, callouts, measurements, or design overlays",
            "collage_multi_view": "a product collage or multi-panel image showing several views or several separate product cutouts in one frame",
            "lifestyle_scene": "a lifestyle or in-use scene showing a product in a room, bathroom, kitchen, car, or outdoor environment",
            "worn_or_held": "a photo with visible human skin, a hand, fingers, an arm, a face, or a body holding, wearing, or using a product",
        }
        processor, model = self._ensure_source_classifier()
        inputs = processor(
            text=list(prompts.values()),
            images=image,
            return_tensors="pt",
            padding="max_length",
        )
        device = next(model.parameters()).device
        inputs = {key: (value.to(device) if hasattr(value, "to") else value) for key, value in inputs.items()}
        outputs = model(**inputs)
        logits = outputs.logits_per_image[0]
        probs = logits.softmax(dim=0).detach().cpu().tolist()
        return {key: float(probs[index]) for index, key in enumerate(prompts.keys())}

    def _detect_human_presence(self, image: Image.Image) -> dict[str, Any]:
        baseline = {
            "person_visible": False,
            "hand_count": 0,
            "face_count": 0,
            "person_count": 0,
            "hand_areas": [],
            "face_areas": [],
            "person_areas": [],
            "primary_evidence": None,
        }
        if not self.human_detector_enabled:
            return baseline
        try:
            import cv2
            import numpy as np

            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            image_area = max(1, int(rgb.shape[0] * rgb.shape[1]))
            with self._detector_lock:
                if self._cv_face_detector is None:
                    self._cv_face_detector = cv2.CascadeClassifier(
                        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                    )
                if self.human_detector_body_enabled and self._cv_people_detector is None:
                    self._cv_people_detector = cv2.HOGDescriptor()
                    self._cv_people_detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
                faces = self._cv_face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(36, 36))
                people_rects = []
                people_weights = []
                if self.human_detector_body_enabled and self._cv_people_detector is not None:
                    people_rects, people_weights = self._cv_people_detector.detectMultiScale(
                        bgr,
                        winStride=(8, 8),
                        padding=(8, 8),
                        scale=1.05,
                    )

            face_areas: list[float] = []
            face_iterable = faces if faces is not None else []
            for (_x, _y, width, height) in list(face_iterable):
                area = float(width * height) / float(image_area)
                if area >= self.human_detector_min_face_area:
                    face_areas.append(area)

            person_areas: list[float] = []
            people_iterable = people_rects if people_rects is not None else []
            weight_iterable = people_weights if people_weights is not None else []
            for rect, weight in zip(list(people_iterable), list(weight_iterable)):
                x, y, width, height = [int(value) for value in rect]
                area = float(width * height) / float(image_area)
                confidence = float(weight[0] if isinstance(weight, (list, tuple, np.ndarray)) else weight)
                if area >= 0.015 and confidence >= 0.45:
                    person_areas.append(area)

            primary_evidence = None
            if face_areas:
                primary_evidence = "face"
            elif person_areas:
                primary_evidence = "person"
            return {
                "person_visible": bool(face_areas or person_areas),
                "hand_count": 0,
                "face_count": len(face_areas),
                "person_count": len(person_areas),
                "hand_areas": [],
                "face_areas": face_areas,
                "person_areas": person_areas,
                "primary_evidence": primary_evidence,
            }
        except Exception as exc:
            self._log(f"human_detector_error error={str(exc)[:240]}")
            return baseline

    def _clip_drift(self, before_path: Path, after_path: Path, label: str) -> float | None:
        try:
            before = self._metric_image(before_path)
            after = self._metric_image(after_path)
            processor, model = self._ensure_clip()
            device = next(model.parameters()).device

            def _score(image: Image.Image) -> float:
                inputs = processor(text=[label], images=image, return_tensors="pt", padding=True)
                inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
                outputs = model(**inputs)
                return float(outputs.logits_per_image[0][0].detach())

            before_score = _score(before)
            after_score = _score(after)
            return before_score - after_score
        except Exception:
            return None

    def _clip_image_feature(self, image: Image.Image):
        import torch

        processor, model = self._ensure_clip()
        device = next(model.parameters()).device
        with torch.no_grad():
            inputs = processor(images=image, return_tensors="pt")
            inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
            image_features = model.get_image_features(pixel_values=inputs["pixel_values"])
            if hasattr(image_features, "pooler_output"):
                image_features = image_features.pooler_output
            elif hasattr(image_features, "image_embeds"):
                image_features = image_features.image_embeds
            if image_features.ndim == 1:
                image_features = image_features.unsqueeze(0)
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        return image_features[0]

    def _reference_identity(
        self,
        before_path: Path,
        after_path: Path,
        reference_paths: list[Path],
    ) -> dict[str, float | int] | None:
        import torch

        refs = [path for path in reference_paths if path.exists()]
        if len(refs) < 2:
            return None
        try:
            before_feature = self._clip_image_feature(self._metric_image(before_path))
            after_feature = self._clip_image_feature(self._metric_image(after_path))
            ref_features = [self._clip_image_feature(self._metric_image(path)) for path in refs]
            if len(ref_features) > 2:
                pairwise_avg: list[tuple[float, int]] = []
                for idx, ref_feature in enumerate(ref_features):
                    scores = [
                        float(torch.dot(ref_feature, other_feature).detach())
                        for other_idx, other_feature in enumerate(ref_features)
                        if other_idx != idx
                    ]
                    pairwise_avg.append(((sum(scores) / len(scores)) if scores else 0.0, idx))
                keep_indexes = {
                    idx for _, idx in sorted(pairwise_avg, key=lambda item: item[0], reverse=True)[:2]
                }
                ref_features = [feature for idx, feature in enumerate(ref_features) if idx in keep_indexes]
            before_scores = [float(torch.dot(before_feature, ref_feature).detach()) for ref_feature in ref_features]
            after_scores = [float(torch.dot(after_feature, ref_feature).detach()) for ref_feature in ref_features]
            before_best = max(before_scores) if before_scores else 0.0
            after_best = max(after_scores) if after_scores else 0.0
            before_avg = sum(before_scores) / len(before_scores) if before_scores else 0.0
            after_avg = sum(after_scores) / len(after_scores) if after_scores else 0.0
            return {
                "reference_count": len(refs),
                "before_best_similarity": before_best,
                "after_best_similarity": after_best,
                "before_avg_similarity": before_avg,
                "after_avg_similarity": after_avg,
                "after_delta": after_best - before_best,
            }
        except Exception:
            return None

    def _brisque_gain(self, before_path: Path, after_path: Path) -> float | None:
        try:
            from brisque import BRISQUE

            if self._brisque is None:
                self._brisque = BRISQUE()
            before_score = float(self._brisque.score(self._metric_image(before_path)))
            after_score = float(self._brisque.score(self._metric_image(after_path)))
            return before_score - after_score
        except Exception:
            return None

    def _metric_image(self, path: Path) -> Image.Image:
        image = Image.open(path)
        if image.mode in {"RGBA", "LA"}:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(background, rgba).convert("RGB")
        if image.info.get("transparency") is not None:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(background, rgba).convert("RGB")
        return image.convert("RGB")

    def _load_sidecar(self, output_path: Path) -> dict[str, Any]:
        sidecar = output_path.with_suffix(".json")
        if not sidecar.exists():
            return {}
        try:
            return json.loads(sidecar.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _assess_source_image(self, source_path: Path) -> SourceAssessment:
        image = Image.open(source_path).convert("RGB")
        width, height = image.size
        pixels = width * height
        denoise = 0.35
        if pixels < 500 * 500:
            denoise = 0.6
        elif pixels > 1000 * 1000:
            denoise = 0.15

        if not self.source_preflight_enabled or self.force_enhance:
            return SourceAssessment(
                denoise_strength=denoise,
                source_kind="forced",
                source_confidence=1.0,
                clean_confidence=1.0,
                scores={"clean_product": 1.0},
                structure={},
                should_enhance=True,
                preflight_decision="pass",
                detectors={},
            )

        scores = self._source_prompt_scores(image)
        source_kind = max(scores, key=scores.get)
        source_confidence = float(scores[source_kind])
        clean_confidence = float(scores.get("clean_product", 0.0))
        structure = self._source_structure_metrics(image)
        detectors = self._detect_human_presence(image)

        # Apr 27 2026 — hard-reject CJK / Cyrillic / non-Latin characters on
        # ANY product surface. CLIP's "clean_product" verdict doesn't care
        # whether the print on the product is English or Chinese — it just
        # sees a clean studio shot. Toilet/printer paper, window film,
        # decorative prints, packaging — all routinely ship with Chinese
        # characters baked into the product itself. Hard-skip to branded
        # fallback regardless of source_kind so we never expose foreign
        # text on the storefront.
        foreign_text = self._detect_foreign_text(image)
        if foreign_text:
            structure["foreign_text_detected"] = 1
            structure["foreign_text_script"] = foreign_text  # noqa: PLW0127
            # Owner directive 2026-04-27: do NOT skip on foreign text — run
            # BiRefNet+AuraSR so the product silhouette ends up on a clean
            # white canvas (background text gets dropped). Post-render QA
            # falls back to watermarked-original if extraction fails.
            return SourceAssessment(
                denoise_strength=max(denoise, 0.45),
                source_kind="foreign_text_on_product",
                source_confidence=1.0,
                clean_confidence=clean_confidence,
                scores=scores,
                structure=structure,
                should_enhance=True,
                preflight_decision="pass",
                notes=f"foreign_text_detected:{foreign_text}:enhance_to_clean",
                detectors=detectors,
            )

        # Apr 28 2026 — VLM escalation REMOVED (was Qwen2.5-VL-3B sidecar).
        # Sidecar wedged after 14 min of uptime, every escalation hit 60s
        # timeout, 0 verdicts ever returned. Owner directive: close the gap
        # in pixel logic instead. The expanded `_looks_text_heavy_promo_graphic`
        # now catches both many-small and few-big text patterns; post-render
        # QA (text-density, brand-plaque, skin-pixel) still gates outputs.
        #
        # The block below remains as a no-op for compatibility but
        # `vlm_enabled` is gated to False by env so `should_escalate` never
        # fires. Code is preserved so re-enabling is one env flip rather
        # than a code revert.
        vlm_enabled = os.environ.get(
            "LOCAL_VISION_VLM_ESCALATION_ENABLED", "false"
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        vlm_gray_max = float(os.environ.get("LOCAL_VISION_VLM_GRAY_THRESHOLD", "0.70"))
        vlm_clean_min = float(os.environ.get("LOCAL_VISION_VLM_CLEAN_CONFIRM_THRESHOLD", "0.85"))
        text_promo_flag = bool(self._looks_text_heavy_promo_graphic(image, structure))
        if text_promo_flag:
            structure["text_promo_detected"] = 1
        # Apr 28 2026 — gray-zone safety net: when CLIP is unsure (<0.70) AND
        # the asset isn't already flagged as text-promo, bias the kind
        # toward `lifestyle_scene` (skip_original → branded fallback). This
        # is what the VLM would have done in the worst-case CLIP-confused
        # path, and matches the conservative routing Owner has asked for
        # ("only remove true collages; route everything else to enhance or
        # branded fallback"). Pure "enhance bad source" was the failure mode
        # being avoided here.
        gray_zone_bias_enabled = os.environ.get(
            "LOCAL_VISION_GRAY_ZONE_FALLBACK", "true"
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        if (
            gray_zone_bias_enabled
            and not vlm_enabled
            and source_confidence < vlm_gray_max
            and not text_promo_flag
            and source_kind == "clean_product"
            and clean_confidence < vlm_clean_min
        ):
            structure["gray_zone_fallback"] = 1
            self._log(
                f"gray_zone_fallback "
                f"clip_clean={clean_confidence:.2f} top_conf={source_confidence:.2f} "
                f"-> route_as_lifestyle_scene"
            )
            source_kind = "lifestyle_scene"
            source_confidence = max(source_confidence, 0.55)
        should_escalate = vlm_enabled and (
            source_confidence < vlm_gray_max
            or (text_promo_flag and source_kind == "clean_product")
            or (source_kind == "clean_product" and clean_confidence < vlm_clean_min)
        )
        vlm_verdict: dict[str, Any] | None = None
        if should_escalate:
            try:
                # Apr 27 2026 v3 — Qwen lives ONLY in the sidecar (single GPU
                # tenant). Both Worker A and Worker B route gray-zone classify
                # over loopback HTTP. NO in-process fallback — that path was
                # the source of the deadlock (double-load Qwen while BiRefNet
                # + AuraSR were resident → BnB CPU/disk spill rejection →
                # repeated retry loop wedged the worker for 10+ min). If the
                # sidecar is down, fail-open: vlm_verdict stays None and CLIP
                # keeps the verdict it already has.
                _qwen_remote = os.environ.get("LOCAL_VISION_QWEN_REMOTE_URL", "").strip()
                vlm_verdict = None
                if _qwen_remote:
                    try:
                        import base64 as _b64
                        import io as _io
                        import requests as _req

                        buf = _io.BytesIO()
                        _resized = image.copy()
                        _max_side = int(os.environ.get("LOCAL_VISION_VLM_MAX_SIDE", "768"))
                        if max(_resized.size) > _max_side:
                            _scale = _max_side / max(_resized.size)
                            _resized = _resized.resize(
                                (int(_resized.size[0] * _scale), int(_resized.size[1] * _scale)),
                                Image.Resampling.LANCZOS,
                            )
                        _resized.convert("RGB").save(buf, format="JPEG", quality=85)
                        b64 = _b64.b64encode(buf.getvalue()).decode("ascii")
                        # 60s timeout: warmed sidecar steady-state ~4.4s/call,
                        # but cold-start (first request after restart, before
                        # the eager-warm completes on the peer worker) can
                        # push 30s. 60s gives slack without wedging the
                        # caller indefinitely.
                        _r = _req.post(
                            f"{_qwen_remote.rstrip('/')}/classify",
                            json={"image_b64": b64},
                            timeout=60.0,
                        )
                        if _r.status_code == 200:
                            vlm_verdict = _r.json()
                            structure["vlm_remote"] = True
                        else:
                            self._log(f"vlm_remote_http={_r.status_code}")
                    except Exception as remote_exc:  # noqa: BLE001 — fail-open
                        self._log(f"vlm_remote_unavailable err={str(remote_exc)[:120]}")
                if vlm_verdict:
                    structure["vlm_kind"] = vlm_verdict.get("kind")
                    structure["vlm_confidence"] = vlm_verdict.get("confidence")
                    structure["vlm_text_overlay"] = vlm_verdict.get("has_text_overlay")
                    structure["vlm_human"] = vlm_verdict.get("has_human")
                    structure["vlm_lifestyle"] = vlm_verdict.get("is_lifestyle_scene")
                    structure["vlm_reasoning"] = vlm_verdict.get("reasoning", "")[:200]
                    # Trust the VLM kind unless it disagrees with a high-confidence
                    # CLIP "clean_product" — there CLIP+pixel were probably right.
                    if not (source_kind == "clean_product" and clean_confidence >= 0.90):
                        new_kind = str(vlm_verdict.get("kind") or "")
                        if new_kind:
                            source_kind = new_kind
                            source_confidence = max(
                                source_confidence,
                                float(vlm_verdict.get("confidence") or 0.5),
                            )
                    # If VLM flags text overlay anywhere, force the same routing
                    # the pixel detector would: skip → branded canvas. Even if
                    # CLIP claimed it was a clean product.
                    if vlm_verdict.get("has_text_overlay") and not text_promo_flag:
                        text_promo_flag = True
                        structure["text_promo_detected"] = 1
            except Exception as exc:  # noqa: BLE001
                self._log(f"vlm_escalation_error err={str(exc)[:200]}")

        non_showcase_kinds = {"collage_multi_view", "lifestyle_scene", "worn_or_held", "infographic_text"}
        if text_promo_flag:
            # Apr 26 2026: text-heavy promo art was previously flagged but
            # never rejected — vanity mirrors with "Oversize Mirror" labels
            # and Chinese-translation captions slipped through.
            # Owner directive 2026-04-27: enhance text-promo sources, do not
            # skip. BiRefNet extracts the product silhouette; the text overlay
            # falls away with the background. Post-render QA still vetoes
            # garbage outputs and falls back to the watermarked original.
            structure["text_promo_detected"] = 1
            return SourceAssessment(
                denoise_strength=max(denoise, 0.45),
                source_kind="infographic_text",
                source_confidence=max(source_confidence, 0.95),
                clean_confidence=clean_confidence,
                scores=scores,
                structure=structure,
                should_enhance=True,
                preflight_decision="pass",
                notes="text_promo_detected:enhance_to_clean",
                detectors=detectors,
            )
        if detectors.get("person_visible"):
            detector_reason = str(detectors.get("primary_evidence") or "person").strip().lower() or "person"
            return SourceAssessment(
                denoise_strength=denoise,
                source_kind="worn_or_held_detected",
                source_confidence=max(source_confidence, float(scores.get("worn_or_held", 0.0))),
                clean_confidence=clean_confidence,
                scores=scores,
                structure=structure,
                should_enhance=False,
                preflight_decision="needs_dehumanize",
                notes=f"source_not_single_showcase:human_detected_{detector_reason}",
                detectors=detectors,
            )
        # Apr 24 2026 (revised after false-positive audit): absolute
        # human-in-frame safety. Only rejects if:
        #   1. worn_or_held score exceeds a HIGH threshold (0.35 default),
        #      AND
        #   2. clean_product is NOT the overwhelming top signal (<0.55).
        # Earlier 0.15 threshold caught false positives on pure product
        # shots (blue massage gun held=0.18, clean=0.78; phone-on-speaker
        # held=0.16, clean=0.57). CLIP routinely scores 0.15–0.30 for
        # worn_or_held on any product that fits in a hand, even on
        # isolated-on-white shots. The Gua Sha face hero (clean=0.68,
        # held=0.18) that originally motivated this check will now be
        # covered by the hand-ambiguous-clean path instead.
        absolute_held_threshold = float(
            os.environ.get("LOCAL_VISION_ABSOLUTE_HELD_THRESHOLD", "0.35")
        )
        absolute_clean_bypass = float(
            os.environ.get("LOCAL_VISION_ABSOLUTE_CLEAN_BYPASS", "0.55")
        )
        absolute_held_score = float(scores.get("worn_or_held", 0.0))
        if (
            absolute_held_score >= absolute_held_threshold
            and source_kind != "worn_or_held"
            and clean_confidence < absolute_clean_bypass
        ):
            return SourceAssessment(
                denoise_strength=denoise,
                source_kind="worn_or_held_absolute",
                source_confidence=absolute_held_score,
                clean_confidence=clean_confidence,
                scores=scores,
                structure=structure,
                should_enhance=False,
                preflight_decision="needs_dehumanize",
                notes=(
                    f"source_not_single_showcase:worn_or_held_absolute"
                    f"(held={absolute_held_score:.2f},kind={source_kind})"
                ),
                detectors=detectors,
            )
        if self._looks_hand_ambiguous_clean_product(
            scores=scores,
            structure=structure,
        ):
            return SourceAssessment(
                denoise_strength=denoise,
                source_kind="worn_or_held_ambiguous",
                source_confidence=max(float(scores.get("worn_or_held", 0.0)), clean_confidence),
                clean_confidence=clean_confidence,
                scores=scores,
                structure=structure,
                should_enhance=False,
                preflight_decision="needs_dehumanize",
                notes="source_not_single_showcase:worn_or_held_ambiguous",
                detectors=detectors,
            )
        if self._should_remove_worn_or_held_source(
            source_kind=source_kind,
            source_confidence=source_confidence,
        ):
            return SourceAssessment(
                denoise_strength=denoise,
                source_kind=source_kind,
                source_confidence=source_confidence,
                clean_confidence=clean_confidence,
                scores=scores,
                structure=structure,
                should_enhance=False,
                preflight_decision="needs_dehumanize",
                notes="source_not_single_showcase:worn_or_held",
                detectors=detectors,
            )
        if self._allows_structural_single_product_override(
            source_kind=source_kind,
            clean_confidence=clean_confidence,
            structure=structure,
        ):
            source_kind = "clean_product_structure"
            source_confidence = max(source_confidence, clean_confidence)
            return SourceAssessment(
                denoise_strength=denoise,
                source_kind=source_kind,
                source_confidence=source_confidence,
                clean_confidence=clean_confidence,
                scores=scores,
                structure=structure,
                should_enhance=True,
                preflight_decision="pass",
                detectors=detectors,
            )

        # Owner directive 2026-04-27: only collage_multi_view is a hard
        # storefront reject. worn_or_held* still routes to Worker B for
        # SAM2 dehumanize. Everything else (lifestyle, infographic, etc.)
        # falls through into BiRefNet+AuraSR enhancement: the product
        # silhouette gets pulled onto a clean 2000×2000 white canvas, and
        # the post-render QA fallback ships a watermarked original if the
        # extraction looks bad. Galleries no longer collapse on non-clean
        # supplier images.
        is_collage = (
            source_kind == "collage_multi_view"
            and source_confidence >= self.source_skip_confidence
            and (source_confidence - clean_confidence) >= self.source_skip_margin
        )
        is_worn = (
            source_kind == "worn_or_held"
            and source_confidence >= self.source_skip_confidence
            and (source_confidence - clean_confidence) >= self.source_skip_margin
        )
        if is_collage:
            should_skip = True
            preflight_decision = "remove"
        elif is_worn:
            should_skip = True
            preflight_decision = "needs_dehumanize"
        else:
            # Includes "lifestyle_scene" / "infographic_text" / unknown —
            # enhance and recover. Slightly stronger denoise to help
            # BiRefNet pull the product out of busy backgrounds.
            should_skip = False
            preflight_decision = "pass"
            if source_kind in {"lifestyle_scene", "infographic_text"}:
                denoise = max(denoise, 0.45)
        return SourceAssessment(
            denoise_strength=denoise,
            source_kind=source_kind,
            source_confidence=source_confidence,
            clean_confidence=clean_confidence,
            scores=scores,
            structure=structure,
            should_enhance=not should_skip,
            preflight_decision=preflight_decision,
            notes=(
                f"source_not_single_showcase:{source_kind}:enhance_to_clean"
                if (not should_skip and source_kind in {"lifestyle_scene", "infographic_text"})
                else (f"source_not_single_showcase:{source_kind}" if should_skip else None)
            ),
            detectors=detectors,
        )

    def _clean_text_overlays(self, image: Image.Image) -> tuple[Image.Image, int, float]:
        """Apr 30 2026 — clean text instead of rejecting.

        Owner directive: don't drop assets just because they have text.
        Use the same EasyOCR bbox results to inpaint the text regions with
        OpenCV cv2.inpaint (Telea algorithm). Fast (~200ms on CPU), no GPU.
        Returns (cleaned_image, regions_removed, area_cleaned_fraction).
        On any failure, returns the original image unchanged.
        """
        try:
            import cv2  # type: ignore
            import numpy as _np
            from PIL import Image as _PIL

            with self._easyocr_lock:
                if self._easyocr_reader is None:
                    import easyocr  # type: ignore
                    self._easyocr_reader = easyocr.Reader(
                        ["en", "ch_sim"], gpu=False, verbose=False,
                    )
                reader = self._easyocr_reader

            rgb = image.convert("RGB")
            w, h = rgb.size
            arr = _np.asarray(rgb)
            results = reader.readtext(arr, detail=1, paragraph=False)
            mask = _np.zeros((h, w), dtype=_np.uint8)
            regions = 0
            text_area = 0.0
            for entry in results or []:
                try:
                    bbox, text, conf = entry
                except (TypeError, ValueError):
                    continue
                if not text or float(conf) < 0.40:
                    continue
                if len(str(text).strip()) < 3:
                    continue
                xs = [int(p[0]) for p in bbox]
                ys = [int(p[1]) for p in bbox]
                x0, x1 = max(0, min(xs) - 4), min(w, max(xs) + 4)
                y0, y1 = max(0, min(ys) - 4), min(h, max(ys) + 4)
                if x1 <= x0 or y1 <= y0:
                    continue
                # Don't inpaint regions covering >40% of canvas — those are
                # whole-image text overlays, not cleanable.
                bbox_area = (x1 - x0) * (y1 - y0)
                if bbox_area / float(w * h) > 0.40:
                    continue
                mask[y0:y1, x0:x1] = 255
                regions += 1
                text_area += bbox_area
            if regions == 0:
                return image, 0, 0.0
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            cleaned_bgr = cv2.inpaint(bgr, mask, 5, cv2.INPAINT_TELEA)
            cleaned_rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)
            return _PIL.fromarray(cleaned_rgb), regions, text_area / float(w * h)
        except Exception as exc:  # noqa: BLE001 — fail-open
            self._log(f"text_overlay_clean_error err={str(exc)[:160]}")
            return image, 0, 0.0

    def _detect_output_text_density(self, image: Image.Image) -> float:
        """Detect ANY text (English or other) on the OUTPUT image.

        Returns the fraction of the canvas covered by detected text bounding
        boxes (0.0 = no text, 0.05 = 5% coverage, etc.). Used by post-render
        QA to reject infographic / promo / marketing-overlay images that
        slipped through the source-classifier and weren't fully cleaned by
        BiRefNet+AuraSR. Owner audit 2026-04-27 caught these:
          - "360° degree rotation" cartoon overlay
          - "Automatic food replenishment when food is low..." paragraph
        Lazy-loads easyocr (CPU). Returns 0.0 on failure (fail-open).
        """
        try:
            with self._easyocr_lock:
                if self._easyocr_reader is None:
                    import easyocr  # type: ignore

                    self._easyocr_reader = easyocr.Reader(
                        ["en", "ch_sim"],
                        gpu=False,
                        verbose=False,
                    )
                reader = self._easyocr_reader

            import numpy as _np
            from PIL import Image as _PIL

            rgb = image.convert("RGB")
            w, h = rgb.size
            max_side = 1024
            if max(w, h) > max_side:
                scale = max_side / max(w, h)
                rgb = rgb.resize(
                    (int(w * scale), int(h * scale)), _PIL.Resampling.LANCZOS
                )
                w, h = rgb.size
            arr = _np.asarray(rgb)
            results = reader.readtext(arr, detail=1, paragraph=False)
            canvas_area = float(w * h) or 1.0
            text_area = 0.0
            for entry in results or []:
                try:
                    bbox, text, conf = entry
                except (TypeError, ValueError):
                    continue
                if not text or float(conf) < 0.40:
                    continue
                # Skip 1-2 char fragments (often false positives on textured
                # surfaces — e.g. screws, grilles).
                if len(str(text).strip()) < 3:
                    continue
                xs = [p[0] for p in bbox]
                ys = [p[1] for p in bbox]
                bbox_area = max(0.0, (max(xs) - min(xs))) * max(0.0, (max(ys) - min(ys)))
                text_area += bbox_area
            return min(1.0, text_area / canvas_area)
        except Exception as exc:  # noqa: BLE001 — fail-open
            self._log(f"output_text_density_error err={str(exc)[:160]}")
            return 0.0

    def _detect_brand_plaque(self, image: Image.Image) -> tuple[bool, str]:
        """Detect competitor brand plaques on the OUTPUT image.

        Owner audit 2026-04-27 17:00 EDT: text-density-only QA missed a
        small "MIA K. COLLECTION" gold plaque on a handbag because the
        plaque covers <0.5% of canvas (under 5% threshold). Brand plaques
        are independent of size — even a tiny logo damages brand trust.

        Heuristic: OCR the output, then check for ALL-CAPS multi-word
        strings >=2 words AND each word >=2 chars (typical brand pattern:
        "MIA K", "MIAK COLLECTION", "BY GUCCI", "PRADA", etc.). Single
        ALL-CAPS words are common false positives (USB, LED, USA, NEW)
        so we require 2+ words OR a known brand keyword.

        Returns (is_brand_plaque, matched_text). Fail-open on error.
        """
        try:
            with self._easyocr_lock:
                if self._easyocr_reader is None:
                    import easyocr  # type: ignore

                    self._easyocr_reader = easyocr.Reader(
                        ["en", "ch_sim"],
                        gpu=False,
                        verbose=False,
                    )
                reader = self._easyocr_reader

            import numpy as _np
            import re as _re
            from PIL import Image as _PIL

            rgb = image.convert("RGB")
            w, h = rgb.size
            max_side = 1024
            if max(w, h) > max_side:
                scale = max_side / max(w, h)
                rgb = rgb.resize(
                    (int(w * scale), int(h * scale)), _PIL.Resampling.LANCZOS
                )
            arr = _np.asarray(rgb)
            results = reader.readtext(arr, detail=1, paragraph=False)

            # Whitelist tokens that are ALL-CAPS but NOT brand names —
            # common product / spec text the user expects to see.
            SAFE_TOKENS = {
                "USB", "USA", "LED", "OLED", "AC", "DC", "ON", "OFF",
                "NEW", "HOT", "MAX", "MIN", "FREE", "ECO", "USB-C",
                "TYPE-C", "HD", "4K", "UHD", "SOS", "SAR", "FCC",
                "UL", "CE", "RoHS", "ABS", "PVC", "WIFI", "BT",
                "GPS", "IP", "HQ", "TM", "ML", "OZ", "FT", "CM",
                "MM", "KG", "LB", "WIRELESS",
            }
            # Brand-keyword anchors — if any of these appear after an
            # ALL-CAPS word, it's almost certainly a brand plaque.
            BRAND_ANCHOR_KEYWORDS = {
                "COLLECTION", "BRAND", "BY", "DESIGN", "DESIGNS",
                "PARIS", "MILANO", "MILAN", "LONDON", "TOKYO",
                "ORIGINAL", "AUTHENTIC", "OFFICIAL", "GENUINE",
                "LUXURY", "PREMIUM", "EDITION", "STUDIO", "CO",
                "INC", "LTD", "LLC", "BOUTIQUE", "GROUP",
            }

            # Compute canvas area at the inference resolution so we can
            # gate single-word brands by visual prominence.
            inference_w, inference_h = arr.shape[1], arr.shape[0]
            inference_canvas_area = float(inference_w * inference_h) or 1.0

            found_strings: list[str] = []
            for entry in results or []:
                try:
                    bbox, text, conf = entry
                except (TypeError, ValueError):
                    continue
                if not text or float(conf) < 0.50:
                    continue
                txt = str(text).strip()
                if len(txt) < 3:
                    continue
                # Tokenize on whitespace; only keep word-like tokens.
                tokens = [t.strip(".,;:()[]{}\"'") for t in txt.split()]
                tokens = [t for t in tokens if t and len(t) >= 2]
                if not tokens:
                    continue
                # ALL-CAPS check: every token is uppercase AND contains
                # at least one alpha char (skip pure-digit codes).
                all_caps = all(
                    t.isupper() and any(c.isalpha() for c in t) for t in tokens
                )
                if not all_caps:
                    continue
                # Reject: every token is in safe-list (e.g. "USB LED")
                if all(t.upper() in SAFE_TOKENS for t in tokens):
                    continue
                # Trigger: any brand-anchor keyword present
                has_brand_anchor = any(
                    t.upper() in BRAND_ANCHOR_KEYWORDS for t in tokens
                )
                # Trigger: 2+ tokens AND not all in safe-list
                multi_word = len(tokens) >= 2 and not all(
                    t.upper() in SAFE_TOKENS for t in tokens
                )
                # Trigger v2 (Apr 27 17:00): single-word ALL-CAPS that is
                # visually large — covers >=0.4% of canvas. Catches
                # competitor brands like "HYPERGEAR", "TECHPART", "YOUNG"
                # that were missing from earlier audits. Threshold tuned
                # so a typical 6-letter brand at 30-50px height on 1024px
                # canvas (a normal supplier-baked brand mark) triggers
                # while spec text like "USB" / "LED" stays under.
                large_single_word = False
                if len(tokens) == 1 and len(tokens[0]) >= 5:
                    try:
                        xs = [p[0] for p in bbox]
                        ys = [p[1] for p in bbox]
                        bbox_area = max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))
                        large_single_word = (bbox_area / inference_canvas_area) >= 0.004
                    except Exception:
                        large_single_word = False
                if has_brand_anchor or multi_word or large_single_word:
                    found_strings.append(txt)

            if found_strings:
                return True, " | ".join(found_strings[:3])
            return False, ""
        except Exception as exc:  # noqa: BLE001 — fail-open
            self._log(f"brand_plaque_detect_error err={str(exc)[:160]}")
            return False, ""

    def _detect_foreign_text(self, image: Image.Image) -> str | None:
        """Detect Chinese / Japanese / Korean / Cyrillic / Arabic characters
        anywhere in the image. Used as an absolute hard-reject — even if the
        image is otherwise a clean studio shot, foreign text printed on the
        actual product (toilet paper, window film, decorative prints, etc.)
        is unacceptable for a US storefront.

        Returns the script name (e.g. "cjk", "cyrillic") on detection, else None.
        Lazy-loads easyocr (CPU mode) on first call. Disabled via
        LOCAL_VISION_FOREIGN_TEXT_REJECT=false.
        """
        import os as _os

        if _os.environ.get("LOCAL_VISION_FOREIGN_TEXT_REJECT", "true").strip().lower() not in {"1", "true", "yes", "y", "on"}:
            return None
        try:
            with self._easyocr_lock:
                if self._easyocr_reader is None:
                    import easyocr  # type: ignore

                    self._easyocr_reader = easyocr.Reader(
                        ["en", "ch_sim"],
                        gpu=False,
                        verbose=False,
                    )
                    self._log("foreign_text_ocr_loaded reader=easyocr langs=en+ch_sim gpu=cpu")
                reader = self._easyocr_reader

            import numpy as _np
            import re as _re

            arr = _np.asarray(image.convert("RGB"))
            max_side = 1024
            h, w = arr.shape[:2]
            if max(h, w) > max_side:
                from PIL import Image as _PIL

                scale = max_side / max(h, w)
                small = image.convert("RGB").resize(
                    (int(w * scale), int(h * scale)), _PIL.Resampling.LANCZOS
                )
                arr = _np.asarray(small)

            results = reader.readtext(arr, detail=1, paragraph=False)

            cjk_re = _re.compile(r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF]")
            cyrillic_re = _re.compile(r"[\u0400-\u04FF]")
            arabic_re = _re.compile(r"[\u0600-\u06FF]")

            for entry in results or []:
                try:
                    _bbox, text, conf = entry
                except (TypeError, ValueError):
                    continue
                if not text or float(conf) < 0.30:
                    continue
                if cjk_re.search(text):
                    return f"cjk:{text[:24]}"
                if cyrillic_re.search(text):
                    return f"cyrillic:{text[:24]}"
                if arabic_re.search(text):
                    return f"arabic:{text[:24]}"
            return None
        except Exception as exc:  # noqa: BLE001 — fail-open
            self._log(f"foreign_text_detect_error err={str(exc)[:160]}")
            return None

    def _looks_text_heavy_promo_graphic(
        self,
        image: Image.Image,
        structure: dict[str, float | int],
    ) -> bool:
        try:
            import cv2
            import numpy as np

            near_white_ratio = float(structure.get("near_white_ratio") or 0.0)
            foreground_coverage = float(structure.get("foreground_coverage") or 0.0)
            # Apr 26 2026: dropped the early-bail thresholds. Studio shots
            # with high near_white WERE getting through here untested even
            # when they had blatant promo text overlays. The real test is
            # the component-count check below — let it run for any source.

            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            height, width = rgb.shape[:2]
            image_area = max(1, height * width)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            # Large promo text — bright, low-saturation glyphs anywhere in
            # the upper 60% of the frame (caption text often sits in a
            # banner band). Loosened from top-half-only because the ginkgo
            # decor sample had its caption row exactly at the 48% midline.
            mask = ((hsv[:, :, 2] >= 200) & (hsv[:, :, 1] <= 120)).astype("uint8") * 255
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
            num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
            text_like_area = 0
            text_like_count = 0
            top_limit = int(height * 0.60)
            for label_index in range(1, num_labels):
                x, y, w, h, area = [int(value) for value in stats[label_index]]
                if y > top_limit:
                    continue
                if area < max(15, image_area * 0.000010) or area > image_area * 0.04:
                    continue
                if h < max(6, height * 0.007) or w < max(3, width * 0.003):
                    continue
                aspect = w / max(1, h)
                if aspect < 0.08 or aspect > 18.0:
                    continue
                text_like_area += area
                text_like_count += 1

            text_area_ratio = text_like_area / image_area
            # Apr 28 2026 — broader detection after VLM escalation removal.
            # Owner directive: close the gap that Qwen-VL was supposed to
            # cover, in pixels-only logic.
            #
            # Two paths now trigger text_promo:
            #   A) MANY small components — the original 8+ glyph + 0.012
            #      area gate. Catches typical promo callouts ("Oversize
            #      Mirror" labels, dimension annotations, multi-word banners).
            #   B) FEW BIG components — a single banner headline or two-line
            #      hero text where each glyph row collapses into a single
            #      large component during morphological close. Was missed
            #      before because component count fell below 8.
            #
            # Path B uses larger min-area + tighter aspect band (banner-shaped
            # blobs only) and requires the area to be in the upper-third
            # banner zone, which is the dominant placement for headline overlays.
            many_small = text_like_count >= 8 and text_area_ratio >= 0.012
            if many_small:
                return True

            # Path B: scan again with banner-blob heuristic.
            banner_top_limit = int(height * 0.40)
            banner_area = 0
            banner_count = 0
            for label_index in range(1, num_labels):
                x, y, w, h, area = [int(value) for value in stats[label_index]]
                if y > banner_top_limit:
                    continue
                # Banner blobs: ≥0.4% image area, wide aspect (banner-shaped),
                # at least one banner-text-row tall.
                if area < image_area * 0.004 or area > image_area * 0.10:
                    continue
                aspect = w / max(1, h)
                if aspect < 2.0 or aspect > 25.0:
                    continue
                if h < max(10, height * 0.012) or w < max(60, width * 0.15):
                    continue
                banner_area += area
                banner_count += 1
            banner_area_ratio = banner_area / image_area
            return banner_count >= 1 and banner_area_ratio >= 0.006
        except Exception:
            return False

    def _source_structure_metrics(self, image: Image.Image) -> dict[str, float | int]:
        try:
            import cv2
            import numpy as np

            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            height, width = rgb.shape[:2]
            image_area = max(1, height * width)
            near_white = (
                (rgb[:, :, 0] > 230)
                & (rgb[:, :, 1] > 230)
                & (rgb[:, :, 2] > 230)
            )
            mask = np.where(near_white, 0, 255).astype(np.uint8)
            kernel = np.ones((7, 7), np.uint8)
            closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            labels_total, _labels, stats, _centroids = cv2.connectedComponentsWithStats(closed, 8)
            components: list[int] = []
            min_area = int(image_area * 0.002)
            for label_index in range(1, int(labels_total)):
                area = int(stats[label_index, cv2.CC_STAT_AREA])
                if area >= min_area:
                    components.append(area)
            components.sort(reverse=True)
            total_component_area = sum(components)
            largest_share = (
                float(components[0]) / float(total_component_area)
                if total_component_area > 0 and components
                else 0.0
            )
            return {
                "component_count": len(components),
                "largest_component_share": largest_share,
                "foreground_coverage": float(total_component_area) / float(image_area),
                "near_white_ratio": float(np.count_nonzero(near_white)) / float(image_area),
            }
        except Exception:
            return {}

    def _allows_structural_single_product_override(
        self,
        *,
        source_kind: str,
        clean_confidence: float,
        structure: dict[str, float | int],
    ) -> bool:
        if source_kind not in {"lifestyle_scene", "clean_product"}:
            return False
        component_count = int(structure.get("component_count") or 0)
        largest_component_share = float(structure.get("largest_component_share") or 0.0)
        foreground_coverage = float(structure.get("foreground_coverage") or 0.0)
        near_white_ratio = float(structure.get("near_white_ratio") or 0.0)
        is_structural_single_product = (
            component_count <= 2
            and largest_component_share >= 0.90
            and 0.08 <= foreground_coverage <= 0.90
        )
        has_clean_background_signal = near_white_ratio >= 0.12 or clean_confidence >= 0.18
        return is_structural_single_product and has_clean_background_signal

    def _looks_hand_ambiguous_clean_product(
        self,
        *,
        scores: dict[str, float],
        structure: dict[str, float | int],
    ) -> bool:
        clean_confidence = float(scores.get("clean_product") or 0.0)
        held_confidence = float(scores.get("worn_or_held") or 0.0)
        component_count = int(structure.get("component_count") or 0)
        largest_component_share = float(structure.get("largest_component_share") or 0.0)
        near_white_ratio = float(structure.get("near_white_ratio") or 0.0)
        foreground_coverage = float(structure.get("foreground_coverage") or 0.0)

        # Ambiguous held-vs-clean (revised Apr 24 2026 after audit):
        # The earlier rule over-indexed on near-white backgrounds and was
        # false-flagging clean multi-object catalog shots. Keep this only
        # as a fallback when several person-like structural signals stack.
        if clean_confidence < 0.45 or held_confidence < 0.20:
            return False
        signals = 0
        if component_count >= 3:
            signals += 1
        if largest_component_share <= 0.70:
            signals += 1
        if foreground_coverage <= 0.22:
            signals += 1
        if near_white_ratio >= 0.78 and foreground_coverage <= 0.35:
            signals += 1
        return signals >= 2

    def _should_remove_worn_or_held_source(
        self,
        *,
        source_kind: str,
        source_confidence: float,
    ) -> bool:
        return (
            source_kind == "worn_or_held"
            and source_confidence >= self.hand_source_remove_confidence
        )

    def _classify_showcase_gate(
        self,
        clip_drift: float | None,
        sidecar: dict[str, Any],
    ) -> tuple[str, str | None, str | None]:
        if clip_drift is None:
            return "retry_once", "clip_drift_missing", "balanced_rerun"

        fill_ratio = float(sidecar.get("subject_fill_ratio") or 0.0)
        coverage = float(sidecar.get("foreground_coverage") or 0.0)
        background_ratio = float(sidecar.get("background_white_ratio") or 0.0)
        background_clean_ratio = background_ratio / max(0.001, 1.0 - min(0.98, max(0.0, coverage)))
        bottom_margin_ratio = float(sidecar.get("bottom_margin_ratio") or 1.0)
        largest_component_share = (
            float(sidecar.get("largest_component_share"))
            if sidecar.get("largest_component_share") is not None
            else None
        )
        failures: list[str] = []
        severe_failures: list[str] = []
        if clip_drift > self.showcase_clip_drift_max:
            failures.append("clip_drift_high")
        if clip_drift > (self.showcase_clip_drift_max + 4.0):
            severe_failures.append("clip_drift_high")
        if fill_ratio < self.showcase_min_fill_ratio:
            failures.append("subject_too_small")
        if fill_ratio < max(0.12, self.showcase_min_fill_ratio * 0.65):
            severe_failures.append("subject_too_small")
        if fill_ratio > self.showcase_max_fill_ratio:
            failures.append("subject_too_large")
        if fill_ratio > min(0.98, self.showcase_max_fill_ratio + 0.08):
            severe_failures.append("subject_too_large")
        if coverage < self.showcase_min_coverage:
            failures.append("foreground_coverage_low")
        if coverage < max(0.02, self.showcase_min_coverage * 0.45):
            severe_failures.append("foreground_coverage_low")
        if background_clean_ratio < self.showcase_min_background_white_ratio:
            failures.append("background_not_clean")
        if background_clean_ratio < max(0.25, self.showcase_min_background_white_ratio - 0.22):
            severe_failures.append("background_not_clean")
        if bottom_margin_ratio > self.showcase_max_bottom_margin:
            failures.append("subject_not_grounded")
        if bottom_margin_ratio > (self.showcase_max_bottom_margin + 0.12):
            severe_failures.append("subject_not_grounded")
        if largest_component_share is not None and largest_component_share < 0.58:
            failures.append("subject_fragmented")
        if largest_component_share is not None and largest_component_share < 0.4:
            severe_failures.append("subject_fragmented")

        if not failures:
            return "pass", None, None

        extra_rinse_profile = "balanced_rerun"
        if any(code in failures for code in ("background_not_clean", "foreground_coverage_low", "subject_fragmented")):
            extra_rinse_profile = "mask_hq"
        elif any(code in failures for code in ("subject_too_small", "subject_not_grounded", "subject_too_large")):
            extra_rinse_profile = "showcase_reframe"

        if severe_failures:
            return "remove", ",".join(failures), None
        return "retry_once", ",".join(failures), extra_rinse_profile

    def _classify_legacy_gate(
        self,
        clip_drift: float | None,
        brisque_gain: float | None,
    ) -> tuple[str, str | None, str | None]:
        if clip_drift is None or brisque_gain is None:
            return "retry_once", "qa_dependencies_missing", "balanced_rerun"
        if clip_drift <= self.clip_drift_max and brisque_gain >= self.brisque_gain_min:
            return "pass", None, None
        if clip_drift > (self.clip_drift_max + 6.0) or brisque_gain < (self.brisque_gain_min - 20.0):
            return "remove", "legacy_metrics_far_off", None
        return "retry_once", "legacy_metrics_borderline", "balanced_rerun"

    def _apply_identity_override(
        self,
        *,
        qa_decision: str,
        notes: str | None,
        extra_rinse_profile: str | None,
        sidecar: dict[str, Any],
        identity: dict[str, float | int] | None,
    ) -> tuple[str, str | None, str | None]:
        if not identity:
            return qa_decision, notes, extra_rinse_profile

        reference_count = int(identity.get("reference_count") or 0)
        after_best = float(identity.get("after_best_similarity") or 0.0)
        before_best = float(identity.get("before_best_similarity") or 0.0)
        drop = before_best - after_best
        fill_ratio = float(sidecar.get("subject_fill_ratio") or 0.0)
        largest_component_share = (
            float(sidecar.get("largest_component_share"))
            if sidecar.get("largest_component_share") is not None
            else None
        )

        if reference_count < 2:
            return qa_decision, notes, extra_rinse_profile

        if after_best < self.identity_min_similarity and drop >= self.identity_drop_max:
            identity_note = "identity_fail_product_missing"
            if fill_ratio >= 0.72 or (largest_component_share is not None and largest_component_share < 0.62):
                identity_note = "identity_fail_hand_dominant"
            combined_notes = ",".join(part for part in (notes, identity_note) if part)
            return "remove", combined_notes, None

        if (
            qa_decision == "pass"
            and after_best < self.identity_min_similarity
            and (before_best >= self.identity_min_similarity or drop >= self.identity_retry_drop_max)
        ):
            combined_notes = ",".join(part for part in (notes, "identity_borderline") if part)
            return "retry_once", combined_notes, "hq_mask"

        if (
            qa_decision == "pass"
            and drop >= self.identity_retry_drop_max
            and after_best < (self.identity_min_similarity + 0.04)
        ):
            combined_notes = ",".join(part for part in (notes, "identity_drop_retry") if part)
            return "retry_once", combined_notes, "hq_mask"

        return qa_decision, notes, extra_rinse_profile

    def _qa_metrics(
        self,
        before_path: Path,
        after_path: Path,
        label: str,
        *,
        reference_paths: list[Path] | None = None,
    ) -> MetricResult:
        sidecar = self._load_sidecar(after_path)
        clip_drift = self._clip_drift(before_path, after_path, label)
        brisque_gain = self._brisque_gain(before_path, after_path)
        identity = self._reference_identity(before_path, after_path, reference_paths or [])
        qa_mode = "legacy_metrics"
        if sidecar:
            qa_decision, notes, extra_rinse_profile = self._classify_showcase_gate(clip_drift, sidecar)
            qa_mode = str(sidecar.get("render_mode") or "showcase")
        else:
            qa_decision, notes, extra_rinse_profile = self._classify_legacy_gate(clip_drift, brisque_gain)
        qa_decision, notes, extra_rinse_profile = self._apply_identity_override(
            qa_decision=qa_decision,
            notes=notes,
            extra_rinse_profile=extra_rinse_profile,
            sidecar=sidecar,
            identity=identity,
        )
        return MetricResult(
            clip_drift=clip_drift,
            brisque_gain=brisque_gain,
            passed=qa_decision == "pass",
            reference_count=int(identity.get("reference_count")) if identity else None,
            identity_similarity_before=float(identity.get("before_best_similarity")) if identity else None,
            identity_similarity_after=float(identity.get("after_best_similarity")) if identity else None,
            identity_similarity_delta=float(identity.get("after_delta")) if identity else None,
            foreground_coverage=float(sidecar.get("foreground_coverage")) if sidecar.get("foreground_coverage") is not None else None,
            subject_fill_ratio=float(sidecar.get("subject_fill_ratio")) if sidecar.get("subject_fill_ratio") is not None else None,
            background_white_ratio=float(sidecar.get("background_white_ratio")) if sidecar.get("background_white_ratio") is not None else None,
            background_clean_ratio=(
                float(sidecar.get("background_white_ratio"))
                / max(
                    0.001,
                    1.0 - min(0.98, max(0.0, float(sidecar.get("foreground_coverage") or 0.0))),
                )
                if sidecar.get("background_white_ratio") is not None
                else None
            ),
            bottom_margin_ratio=float(sidecar.get("bottom_margin_ratio")) if sidecar.get("bottom_margin_ratio") is not None else None,
            largest_component_share=float(sidecar.get("largest_component_share")) if sidecar.get("largest_component_share") is not None else None,
            qa_mode=qa_mode,
            qa_decision=qa_decision,
            extra_rinse_profile=extra_rinse_profile,
            notes=notes,
        )

    async def process_asset(
        self,
        product_id: str,
        asset: dict[str, Any],
        gpu_semaphore: asyncio.Semaphore,
        download_semaphore: asyncio.Semaphore,
    ) -> dict[str, Any]:
        upload_semaphore = asyncio.Semaphore(self.upload_concurrency)
        with self._temporary_worker_dir(prefix="local-vision-") as tmp_path:
            prepared = await self._prepare_asset_downloads(
                asset,
                job_tmp_path=tmp_path,
                download_semaphore=download_semaphore,
            )
            if isinstance(prepared, dict):
                asset_id = str(asset.get("asset_id") or "").strip()
                self._log(f"download_error product={product_id} asset={asset_id} error={prepared.get('metrics', {}).get('notes', '')}")
                return prepared
            result, upload_task = await self._process_prepared_asset(
                product_id,
                prepared,
                gpu_semaphore=gpu_semaphore,
                upload_semaphore=upload_semaphore,
            )
            if upload_task is not None:
                await upload_task
            return result

    async def process_job_manifest(self, job: dict[str, Any]) -> list[dict[str, Any]]:
        product_id = str(job["product_id"])
        assets = list(job.get("assets", []) or [])
        # Apr 30 2026 — hero-first ordering. Owner directive: enhance hero
        # first so the product can activate ASAP. Background cron handles
        # remaining gallery + variant assets after activation.
        def _hero_priority(asset: dict[str, Any]) -> int:
            aid = str(asset.get("asset_id") or "")
            if aid == "product:0":
                return 0  # hero — process first
            if aid.startswith("product:"):
                return 1  # gallery
            return 2  # variants
        assets.sort(key=_hero_priority)
        await asyncio.to_thread(self._warm_enhancer_models)
        gpu_semaphore = asyncio.Semaphore(self.concurrency)
        download_semaphore = asyncio.Semaphore(self.download_concurrency)
        upload_semaphore = asyncio.Semaphore(self.upload_concurrency)
        with self._temporary_worker_dir(prefix="local-vision-job-") as job_tmp_path:
            prepared_tasks = [
                asyncio.create_task(
                    self._prepare_asset_downloads(
                        asset,
                        job_tmp_path=job_tmp_path,
                        download_semaphore=download_semaphore,
                    )
                )
                for asset in assets
            ]
            upload_tasks: list[asyncio.Task] = []

            async def _handle_prepared(task: asyncio.Task) -> dict[str, Any]:
                prepared = await task
                if isinstance(prepared, dict):
                    asset_id = str(prepared.get("asset_id") or "")
                    self._log(
                        f"download_error product={product_id} asset={asset_id} "
                        f"error={prepared.get('metrics', {}).get('notes', '')}"
                    )
                    return prepared
                result, upload_task = await self._process_prepared_asset(
                    product_id,
                    prepared,
                    gpu_semaphore=gpu_semaphore,
                    upload_semaphore=upload_semaphore,
                )
                if upload_task is not None:
                    upload_tasks.append(upload_task)
                return result

            if self.concurrency <= 1:
                results = []
                for prepared_task in prepared_tasks:
                    results.append(await _handle_prepared(prepared_task))
            else:
                results = await asyncio.gather(
                    *[asyncio.create_task(_handle_prepared(prepared_task)) for prepared_task in prepared_tasks]
                )

            if upload_tasks:
                await asyncio.gather(*upload_tasks)
            return results

    async def _watchdog(self) -> None:
        """Apr 30 2026 — silent-hang watchdog.

        Workers were going zombie (alive, ~9-13GB RAM, but no asset_done
        events for hours). The CUDA-error streak detector only catches
        cases that raise exceptions; pure hangs (claim_next blocked, GPU
        kernel stuck without raising) bypass it. This task ticks every
        60s and self-exits the process if no progress signal
        (`_last_progress_ts`) has fired in WATCHDOG_TIMEOUT_SEC.

        Progress signal is updated in: claim_job (any successful poll),
        process_job_manifest (each asset_ready/done), complete_job.
        """
        timeout_sec = float(os.environ.get("LOCAL_VISION_WATCHDOG_TIMEOUT_SEC", "900"))
        if timeout_sec <= 0:
            return
        self._log(f"watchdog_armed timeout={timeout_sec:.0f}s")
        while True:
            await asyncio.sleep(60)
            try:
                idle = time.time() - float(getattr(self, "_last_progress_ts", time.time()))
                if idle > timeout_sec:
                    self._log(
                        f"watchdog_self_exit idle={idle:.0f}s > {timeout_sec:.0f}s "
                        f"— silent-hang detected, exiting so supervisor respawns"
                    )
                    import os as _os
                    _os._exit(3)
            except Exception as wd_exc:  # noqa: BLE001
                self._log(f"watchdog_check_error err={str(wd_exc)[:160]}")

    async def _async_run_forever(self) -> None:
        # Apr 30 2026 — initialize progress timestamp + start watchdog.
        self._last_progress_ts = time.time()
        watchdog_task = asyncio.create_task(self._watchdog())
        while True:
            job: dict[str, Any] | None = None
            try:
                job = await asyncio.to_thread(self.claim_job)
                # Tick progress on every claim attempt (success or empty).
                # Empty claims are still "alive" — backend reachable, no work.
                self._last_progress_ts = time.time()
                if not job:
                    await asyncio.sleep(self.poll_seconds)
                    continue

                product_id = str(job["product_id"])
                assets = list(job.get("assets", []) or [])
                job_started = time.perf_counter()
                self._log(
                    f"job_claimed product={product_id} assets={len(assets)} "
                    f"gpu_concurrency={self.concurrency} download_concurrency={self.download_concurrency} "
                    f"upload_concurrency={self.upload_concurrency}"
                )
                results = await self.process_job_manifest(job)
                self._last_progress_ts = time.time()
                passed = sum(1 for item in results if item.get("passed"))
                await asyncio.to_thread(
                    self.complete_job,
                    product_id,
                    results,
                    {
                        "worker_name": self.worker_name,
                        "assets_total": len(results),
                        "assets_passed": passed,
                    },
                )
                self._log(
                    f"job_completed product={product_id} assets={len(results)} passed={passed} "
                    f"elapsed={time.perf_counter() - job_started:.1f}s"
                )
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                err_str = str(exc)
                self._log(
                    "job_error "
                    f"product={job.get('product_id') if job else None} "
                    f"error={err_str[:500]}"
                )
                traceback.print_exc()
                if job and job.get("product_id"):
                    try:
                        await asyncio.to_thread(self.fail_job, str(job["product_id"]), err_str)
                    except Exception:
                        pass
                # Apr 27 2026 — CUDA poison detector. Once a process hits
                # "illegal memory access" the GPU context is unrecoverable;
                # every subsequent call fails the same way and the worker
                # spins claim → fail → claim forever (zombie loop). After 5
                # consecutive CUDA errors, hard-exit so the supervisor BAT
                # respawns the python with a fresh CUDA context.
                if "CUDA" in err_str or "illegal memory access" in err_str or "out of memory" in err_str.lower():
                    self._cuda_error_streak = getattr(self, "_cuda_error_streak", 0) + 1
                    if self._cuda_error_streak >= 5:
                        self._log(
                            f"cuda_zombie_self_exit streak={self._cuda_error_streak} "
                            f"— exiting so supervisor respawns with fresh GPU context"
                        )
                        import os as _os
                        _os._exit(2)  # supervisor BAT will respawn in 10s
                else:
                    self._cuda_error_streak = 0
                await asyncio.sleep(self.poll_seconds)

    def run_forever(self) -> None:
        # Apr 27 2026 — dual-worker shared-VLM bootstrap.
        # When LOCAL_VISION_QWEN_SIDECAR=true (set by supervisor on Worker
        # A only), spin up the Qwen-VL classifier as a loopback sidecar
        # so Worker B can route gray-zone classifications to it instead
        # of double-loading the 2.25 GB model.
        if os.environ.get("LOCAL_VISION_QWEN_SIDECAR", "").strip().lower() in {"1", "true", "yes"}:
            try:
                from qwen_vl_sidecar import serve_in_background

                serve_in_background()
                self._log(f"qwen_sidecar_started worker={self.worker_name}")
            except Exception as exc:  # noqa: BLE001
                self._log(f"qwen_sidecar_failed err={str(exc)[:200]}")
        asyncio.run(self._async_run_forever())


if __name__ == "__main__":
    LocalVisionWorker().run_forever()
