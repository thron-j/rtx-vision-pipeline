"""Qwen2.5-VL-3B-Instruct source classifier for the local vision pipeline.

Replaces the stock CLIP zero-shot scorer in local_vision_worker._source_prompt_scores.
The CLIP path stays as a fallback when this model fails to load (low-VRAM box,
network failure during first download, or transformers API drift).

Single classifier call returns:
    {
        "kind": "clean_product" | "infographic_text" | "collage_multi_view" |
                "lifestyle_scene" | "worn_or_held",
        "confidence": float in [0.0, 1.0],
        "has_text_overlay": bool,
        "has_human": bool,
        "is_lifestyle_scene": bool,
        "reasoning": str (short)
    }

Loads ~3GB at 4-bit BnB. Lazy-loaded, thread-safe singleton; eviction supported
so the worker can free VRAM before FLUX needs it.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any

from PIL import Image

logger = logging.getLogger("qwen_vl_classifier")


_MODEL_LOCK = threading.Lock()
_MODEL: Any = None
_PROCESSOR: Any = None
_DEVICE: str | None = None
_MODEL_ID = os.environ.get(
    "LOCAL_VISION_VLM_MODEL_ID",
    "Qwen/Qwen2.5-VL-3B-Instruct",
)
_QUANTIZE = os.environ.get("LOCAL_VISION_VLM_QUANTIZE", "4bit").strip().lower()


_KINDS = (
    "clean_product",
    "infographic_text",
    "collage_multi_view",
    "lifestyle_scene",
    "worn_or_held",
)

_PROMPT = """You are a strict QA reviewer for an ecommerce storefront's product photos.
Classify the source image into exactly one of these kinds:

- clean_product: a single product (or its included accessories) on a clean, plain background. No text, no humans, no scene context.
- infographic_text: any image with caption text, dimension labels, feature callouts, brand banners, or marketing typography. Even a clean product shot with a single text line counts as infographic_text.
- collage_multi_view: two or more separate photos (different angles, different items, or panels) composited together in one image. Same product shown twice from different angles still counts.
- lifestyle_scene: the product placed in a real-world environment (room, kitchen, outdoors, on a desk with other objects, on a bookshelf, etc.). Anything that is not a clean studio shot.
- worn_or_held: a person, hand, finger, arm, body, or pet visibly holding, wearing, or interacting with the product.

Return STRICT JSON with these keys:
{
  "kind": "<one of the kinds above>",
  "confidence": <float 0.0-1.0>,
  "has_text_overlay": <true if ANY caption/label text is visible, even if small>,
  "has_human": <true if any human body part is visible>,
  "is_lifestyle_scene": <true if the product is in a real-world environment>,
  "reasoning": "<one short sentence>"
}

Be aggressive about flagging text_overlay, lifestyle, and collage — false positives are cheap (we fall back to a branded canvas), false negatives ship broken images to customers. Output JSON only, no markdown fences."""


def _load_model() -> tuple[Any, Any, str] | None:
    """Lazy-load the VLM. Returns (model, processor, device) or None if unavailable."""
    global _MODEL, _PROCESSOR, _DEVICE
    if _MODEL is not None and _PROCESSOR is not None:
        return _MODEL, _PROCESSOR, _DEVICE  # type: ignore[return-value]

    with _MODEL_LOCK:
        if _MODEL is not None and _PROCESSOR is not None:
            return _MODEL, _PROCESSOR, _DEVICE  # type: ignore[return-value]

        try:
            import torch  # noqa: F401
            from transformers import (
                AutoProcessor,
                BitsAndBytesConfig,
                Qwen2_5_VLForConditionalGeneration,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Qwen2.5-VL import failed: %s", exc)
            return None

        # Apr 27 2026 v3 — explicit single-GPU pinning. Default device_map="auto"
        # plus 4-bit quant + BiRefNet/AuraSR resident pushed some Qwen modules
        # to CPU/disk, which BnB rejects ("Some modules dispatched on the CPU
        # or the disk"). Pin every module to cuda:0 with a hard memory cap so
        # accelerate never attempts a spill. nf4 + double_quant + fp16 compute
        # weighs in at ~1.6 GB (vs int8 2.25 GB) — fits cleanly alongside
        # BiRefNet (~1.5 GB) + AuraSR (~1.5 GB) on a 16 GB card with FLUX
        # evicted.
        kwargs: dict[str, Any] = {
            "low_cpu_mem_usage": True,
        }
        if _QUANTIZE in {"4bit", "nf4"}:
            try:
                import torch as _torch  # noqa: PLC0415

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=_torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("BnB 4bit config failed: %s — loading FP16", exc)
                kwargs["torch_dtype"] = "auto"
        elif _QUANTIZE == "8bit":
            try:
                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning("BnB 8bit config failed: %s — loading FP16", exc)
                kwargs["torch_dtype"] = "auto"
        else:
            kwargs["torch_dtype"] = "auto"

        # Force single-device placement. With 4-bit quant the whole 3 B-param
        # model is ~1.6 GB; explicit max_memory keeps accelerate from spilling
        # if any layer probe momentarily allocates more than expected.
        kwargs["device_map"] = {"": 0}
        max_gpu_alloc = os.environ.get("LOCAL_VISION_VLM_MAX_GPU_GIB", "6")
        try:
            kwargs["max_memory"] = {0: f"{int(max_gpu_alloc)}GiB"}
        except Exception:
            kwargs["max_memory"] = {0: "6GiB"}

        try:
            print(
                f"[qwen_classifier] Loading {_MODEL_ID} quantize={_QUANTIZE} "
                f"device_map={{'':0}} max_gpu={max_gpu_alloc}GiB",
                flush=True,
            )
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                _MODEL_ID,
                **kwargs,
            )
            processor = AutoProcessor.from_pretrained(_MODEL_ID)
            print("[qwen_classifier] Loaded successfully", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[qwen_classifier] LOAD FAILED: {exc!r}", flush=True)
            logger.warning("Qwen2.5-VL load failed: %s", exc)
            _MODEL = None
            _PROCESSOR = None
            _DEVICE = None
            return None

        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

        model.eval()
        _MODEL = model
        _PROCESSOR = processor
        _DEVICE = device
        logger.info("Qwen2.5-VL classifier ready device=%s", device)
        return _MODEL, _PROCESSOR, _DEVICE


def evict_model() -> None:
    """Free VRAM. Worker calls this when FLUX needs the GPU."""
    global _MODEL, _PROCESSOR, _DEVICE
    with _MODEL_LOCK:
        if _MODEL is None:
            return
        try:
            del _MODEL
        except Exception:
            pass
        _MODEL = None
        _PROCESSOR = None
        _DEVICE = None
        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        logger.info("Qwen2.5-VL classifier evicted")


def _parse_response(text: str) -> dict[str, Any]:
    """Tolerant JSON parse — schema mode usually wins, fall back if commentary leaks."""
    stripped = (text or "").strip()
    if not stripped:
        return {}
    try:
        return json.loads(stripped)
    except Exception:
        pass
    if stripped.startswith("```"):
        inner = stripped.split("```", 2)
        if len(inner) >= 2:
            body = inner[1]
            if body.lstrip().lower().startswith("json"):
                body = body.split("\n", 1)[1] if "\n" in body else ""
            try:
                return json.loads(body.strip())
            except Exception:
                pass
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first != -1 and last > first:
        try:
            return json.loads(stripped[first : last + 1])
        except Exception:
            return {}
    return {}


def classify(image: Image.Image) -> dict[str, Any] | None:
    """Run one image through the VLM. Returns parsed dict, or None if VLM unavailable.

    The worker should fall back to CLIP zero-shot when this returns None.
    """
    loaded = _load_model()
    if loaded is None:
        return None
    model, processor, device = loaded

    try:
        # Resize for speed — VLM tokens scale with pixel count. 768px keeps
        # caption text readable without exploding the input grid.
        rgb = image.convert("RGB")
        max_side = int(os.environ.get("LOCAL_VISION_VLM_MAX_SIDE", "768"))
        if max(rgb.size) > max_side:
            scale = max_side / max(rgb.size)
            new_size = (int(rgb.size[0] * scale), int(rgb.size[1] * scale))
            rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rgb},
                    {"type": "text", "text": _PROMPT},
                ],
            }
        ]
        prompt_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[prompt_text],
            images=[rgb],
            padding=True,
            return_tensors="pt",
        )
        if device == "cuda":
            inputs = {
                k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in inputs.items()
            }

        import torch

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                temperature=0.0,
            )
        # Trim the input prompt prefix
        trimmed = output_ids[:, inputs["input_ids"].shape[1] :]
        text = processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        parsed = _parse_response(text)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Qwen2.5-VL classify failed: %s", exc)
        return None

    # Validate + coerce
    kind = str(parsed.get("kind", "")).strip().lower()
    if kind not in _KINDS:
        # Map common synonyms the model might emit
        synonyms = {
            "clean": "clean_product",
            "product": "clean_product",
            "studio": "clean_product",
            "text": "infographic_text",
            "infographic": "infographic_text",
            "graphic": "infographic_text",
            "promo": "infographic_text",
            "collage": "collage_multi_view",
            "multi_view": "collage_multi_view",
            "multiview": "collage_multi_view",
            "lifestyle": "lifestyle_scene",
            "scene": "lifestyle_scene",
            "in_use": "lifestyle_scene",
            "held": "worn_or_held",
            "worn": "worn_or_held",
            "wearing": "worn_or_held",
        }
        kind = synonyms.get(kind, "")
        if kind not in _KINDS:
            return None  # unparseable, let CLIP fallback take over

    def _bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"true", "yes", "1"}
        if isinstance(value, (int, float)):
            return bool(value)
        return False

    confidence = parsed.get("confidence", 0.5)
    try:
        confidence = float(confidence)
        confidence = max(0.0, min(1.0, confidence))
    except (TypeError, ValueError):
        confidence = 0.5

    return {
        "kind": kind,
        "confidence": confidence,
        "has_text_overlay": _bool(parsed.get("has_text_overlay")),
        "has_human": _bool(parsed.get("has_human")),
        "is_lifestyle_scene": _bool(parsed.get("is_lifestyle_scene")),
        "reasoning": str(parsed.get("reasoning", ""))[:280],
        "model": _MODEL_ID,
    }
