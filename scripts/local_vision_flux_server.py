"""Persistent FLUX-Fill HTTP server — Apr 26 2026.

Holds FLUX-Fill-dev resident in VRAM and accepts repaint jobs over HTTP.
Eliminates the ~30s cold-load tax per inference that we were paying when
each worker call re-loaded weights.

Pairs with `local_video_http_server.py` (which serves LTX/Wan2.2). Run both
on the 5070Ti rig under different ports. The vision worker probes the
servers' /health; if reachable, it POSTs the job; if not, falls back to
in-process load.

Run on the rig:
    "E:/auton dropshipper/local-vision/.venv/Scripts/python.exe" \\
        backend/scripts/local_vision_flux_server.py --host 0.0.0.0 --port 8770

Worker uses LOCAL_FLUX_RUNNER_URL=http://<rig>:8770 to call this.

Endpoints:
    POST /repaint
        body: { "source_b64": "...", "mask_b64": "...", "prompt": "...",
                "negative_prompt": "...", "steps": 28, "guidance": 30.0,
                "seed": 42 }
        returns: { "image_b64": "...", "elapsed_s": 12.3 }

    GET /health
        returns: { "ok": true, "loaded": true, "vram_used_mb": 13128 }

    POST /unload
        evicts FLUX from VRAM (so video runner can borrow it). Idempotent.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import logging
import os as _os
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))

logger = logging.getLogger("flux_server")
app = FastAPI(title="JEH FLUX-Fill Server", version="1.0")

# Lazy-loaded singletons
_pipe = None


def _get_pipe():
    global _pipe
    if _pipe is None:
        import local_vision_generative_runner as runner
        _pipe = runner._load_inpaint_pipe()
        logger.info("FLUX-Fill loaded into VRAM")
    return _pipe


def _evict():
    global _pipe
    if _pipe is None:
        return
    import gc
    _pipe = None
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    except Exception:
        pass
    logger.info("FLUX-Fill evicted from VRAM")


def _b64_to_image(s: str) -> Image.Image:
    raw = base64.b64decode(s)
    img = Image.open(BytesIO(raw))
    img.load()
    return img


def _image_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = BytesIO()
    img.save(buf, format=fmt, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class RepaintRequest(BaseModel):
    source_b64: str = Field(..., description="PNG/JPG bytes, base64-encoded")
    mask_b64: str = Field(..., description="L-mode mask, fg=white")
    prompt: str
    negative_prompt: str = ""
    steps: int = 28
    guidance: float = 30.0
    seed: Optional[int] = 42


class RepaintResponse(BaseModel):
    image_b64: str
    elapsed_s: float
    width: int
    height: int


@app.get("/health")
async def health():
    info = {"ok": True, "loaded": _pipe is not None}
    try:
        import torch
        info["cuda"] = torch.cuda.is_available()
        if info["cuda"]:
            info["device"] = torch.cuda.get_device_name(0)
            info["vram_used_mb"] = int(
                (torch.cuda.get_device_properties(0).total_memory
                 - torch.cuda.mem_get_info()[0]) / 1024 / 1024
            )
            info["vram_free_mb"] = int(torch.cuda.mem_get_info()[0] / 1024 / 1024)
    except Exception as exc:
        info["ok"] = False
        info["error"] = str(exc)[:200]
    return info


@app.post("/repaint", response_model=RepaintResponse)
async def repaint(req: RepaintRequest):
    started = time.time()
    pipe = await asyncio.to_thread(_get_pipe)

    try:
        src = _b64_to_image(req.source_b64).convert("RGB")
        mask = _b64_to_image(req.mask_b64).convert("L")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"bad image inputs: {exc}")

    # Polarity: BiRefNet ships white=foreground; FLUX-Fill repaints WHITE
    # pixels. We want to repaint background, so always invert.
    # Skippable via FLUX_MASK_ALREADY_INVERTED env (server-level override).
    if not _os.environ.get("FLUX_MASK_ALREADY_INVERTED"):
        mask = ImageOps.invert(mask)

    # Mask dilation — paint into the edge so composite hides any halo.
    dilation_px = int(_os.environ.get("FLUX_MASK_DILATION_PX", "4"))
    if dilation_px > 0:
        from PIL import ImageFilter
        kernel = max(3, (dilation_px * 2) + 1)
        mask = mask.filter(ImageFilter.MaxFilter(size=kernel))

    if mask.size != src.size:
        mask = mask.resize(src.size, Image.LANCZOS)

    # Apr 26 2026 — cap FLUX input at FLUX_INPUT_MAX_SIDE (default 1024).
    # Source images can be 2000x2000; FLUX scales quadratically, so capping
    # gives ~4x speedup with no visible quality loss after upscale +
    # AuraSR finishing.
    pre_flux_size = src.size
    max_side = int(_os.environ.get("FLUX_INPUT_MAX_SIDE", "1024"))
    long_side = max(src.width, src.height)
    if max_side > 0 and long_side > max_side:
        scale = float(max_side) / float(long_side)
        new_w = max(64, int(round(src.width * scale)))
        new_h = max(64, int(round(src.height * scale)))
        src = src.resize((new_w, new_h), Image.LANCZOS)
        mask = mask.resize((new_w, new_h), Image.LANCZOS)

    # FLUX needs multiple of 16
    w16 = max(16, (src.width // 16) * 16)
    h16 = max(16, (src.height // 16) * 16)
    if (w16, h16) != src.size:
        src = src.resize((w16, h16), Image.LANCZOS)
        mask = mask.resize((w16, h16), Image.LANCZOS)

    import torch
    generator = (
        torch.Generator(device="cuda").manual_seed(int(req.seed))
        if req.seed is not None
        else None
    )

    def _infer():
        return pipe(
            prompt=req.prompt,
            image=src,
            mask_image=mask,
            height=h16,
            width=w16,
            num_inference_steps=int(req.steps),
            guidance_scale=float(req.guidance),
            max_sequence_length=512,
            generator=generator,
        ).images[0]

    out = await asyncio.to_thread(_infer)

    # Restore native resolution if we capped FLUX input. Composite the
    # FLUX-painted background (LANCZOS upscaled) under the ORIGINAL-resolution
    # product pixels for byte-identical product preservation at full res.
    if pre_flux_size != src.size:
        original_full = _b64_to_image(req.source_b64).convert("RGB").resize(pre_flux_size, Image.LANCZOS)
        full_mask = _b64_to_image(req.mask_b64).convert("L").resize(pre_flux_size, Image.LANCZOS)
        if not _os.environ.get("FLUX_MASK_ALREADY_INVERTED"):
            full_mask = ImageOps.invert(full_mask)
        out_full = out.resize(pre_flux_size, Image.LANCZOS)
        product_mask_full = ImageOps.invert(full_mask)
        final = Image.composite(original_full, out_full, product_mask_full)
    else:
        # Anti-hallucination composite at native (un-capped) res.
        product_mask = ImageOps.invert(mask)
        final = Image.composite(src, out, product_mask)

    return RepaintResponse(
        image_b64=_image_to_b64(final, fmt="PNG"),
        elapsed_s=time.time() - started,
        width=final.width,
        height=final.height,
    )


@app.post("/unload")
async def unload():
    _evict()
    return {"ok": True, "loaded": False}


@app.on_event("startup")
async def warmup():
    """Pre-load FLUX so the first request doesn't pay the cold-load tax."""
    if "--no-preload" in sys.argv:
        logger.info("Skipping FLUX preload (--no-preload)")
        return
    try:
        await asyncio.to_thread(_get_pipe)
    except Exception as exc:
        logger.exception("FLUX preload failed: %s", exc)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--log-level", default="info")
    parser.add_argument("--no-preload", action="store_true",
                        help="Don't pre-load FLUX at startup (load on first request)")
    args, _ = parser.parse_known_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    uvicorn.run(
        "local_vision_flux_server:app",
        host=args.host,
        port=args.port,
        reload=False,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
