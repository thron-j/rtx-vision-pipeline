# RTX Vision Pipeline

An unattended image-enhancement pipeline tuned for **RTX 5070 Ti / 5080 / 5090** (also runs on 4090). Background removal + super-resolution + generative repainting + automated quality gating, with a watchdog/supervisor stack so it survives crashes and reboots.

**Community:** [Join the JE Horizon Discord][je-horizon-discord] for questions, benchmarks, and early access.

## What it does

Takes raw product/portrait/asset photos and produces clean, white-background, watermarked, 2000×2000 enhanced versions — at scale, unattended, on consumer hardware. Designed to drain a backlog of thousands of images without human supervision.

## Pipeline

```
   Raw image
       │
       ▼
   ┌─────────────────────┐
   │ CLIP zero-shot      │  ← classify source kind
   │ + pixel detectors   │     (clean / lifestyle / collage / infographic)
   └─────────┬───────────┘
             │
   ┌─────────┴───────────┐
   │ Route by kind       │
   └─────────┬───────────┘
             │
       ┌─────┴───────────────────────────────────────┐
       ▼                                             ▼
   clean_product                           lifestyle / infographic / collage
       │                                             │
       ▼                                             ▼
   BiRefNet (background removal)            skip-original branded fallback
       │
       ▼
   AuraSR-v2 (4× super-resolution)
       │
       ▼
   FLUX.1-Fill-dev (generative repaint, optional)
       │
       ▼
   White canvas + watermark + 2000×2000
       │
       ▼
   Quality gate (text-density, OCR, structure)
       │
       ▼
   Done → upload + report
```

## Models used

| Model | Role | VRAM |
|---|---|---|
| **BiRefNet RMBG-2.0** | Background removal | ~3 GB |
| **AuraSR-v2** | 4× super-resolution | ~2 GB |
| **FLUX.1-Fill-dev (4-bit)** | Generative inpainting (on demand) | ~8 GB |
| **CLIP ViT-Large** | Zero-shot source classification | ~1.5 GB |
| **EasyOCR** | Text region detection (for inpaint mask) | ~1 GB |

Total resident: ~6 GB (BiRefNet + AuraSR + CLIP). FLUX loads on demand. Comfortable on a 16 GB card; ideal on 5070 Ti's 16 GB.

## Why this is interesting

Single-model enhancement scripts tend to fail silently and need supervision. This pipeline:

- **Routes by source kind** — a clean catalog photo gets BiRefNet+AuraSR; a collage gets a hard reject and branded fallback. No FLUX hallucinating wrong products.
- **Cleans text overlays** with OpenCV Telea inpaint over OCR-detected regions before reject.
- **Survives crashes** — the worker is supervised by Windows Scheduled Tasks; an external watchdog kills wedged workers and respawns them every 2 minutes.
- **Runs in parallel** — dual workers (A + B) under a singleton lock, processing independent jobs.
- **Quality-gates output** — automated checks for text density, structural integrity, watermark presence, before release.

It is built to work through a backlog in batches overnight without supervision.

## Module map

### Core enhancers
- `local_vision_birefnet_aurasr_runner.py` — primary path: BiRefNet → AuraSR
- `local_vision_rmbg_realesrgan_runner.py` — alternative path: RMBG → RealESRGAN
- `local_vision_realesrgan_runner.py` — RealESRGAN-only
- `local_vision_flux_server.py` — FLUX inpainting server
- `qwen_vl_classifier.py` — Qwen2.5-VL gray-zone classifier (optional)

### Worker + queue
- `local_vision_worker.py` — main job poller; HTTP-pulls jobs from a backend
- `local_vision_quality_gate.py` — automated quality gating

### Supervisor stack
- `local_vision_supervisor.bat` — auto-respawn loop (Windows)
- `vision_watchdog.ps1` — external watchdog (kills wedged workers)
- `local_vision_supervisor_detach.bat` / `_stop.bat` — start/stop helpers
- `kill_vision_chain.ps1` — full chain teardown
- `unwedge_vision.py` — manual unwedge for stuck queues

### Diagnostics
- `vision_classifier_benchmark.py` — accuracy benchmarks for the classifier
- `vision_worker_health.py` — health probe
- `prune_local_vision_temp.py` — scratch cleanup

## Backend contract

The worker is **agnostic to the backend**. It speaks a tiny HTTP API:

```
POST {base}/admin/local-vision/claim-next
  → { job_id, source_url, prompt, source_kind_hint }

POST {base}/admin/local-vision/products/{id}/complete
  body: { enhanced_url, source_kind, metrics, asset_results: [...] }
```

Build whatever queue you want — the runners are pure functions. A reference FastAPI implementation is straightforward; check `local_vision_worker.py` for the exact request/response shape.

## Getting started

```bash
git clone https://github.com/thron-j/rtx-vision-pipeline.git
cd rtx-vision-pipeline
pip install -r requirements.txt   # see scripts/ headers for exact pins

# Set env vars
$env:LOCAL_VISION_BASE_URL = "https://your-backend.example.com"
$env:LOCAL_VISION_ADMIN_API_KEY = "<your-admin-api-key>"
$env:LOCAL_VISION_RUNNER_COMMAND = "python local_vision_birefnet_aurasr_runner.py --input {input} --output {output} --prompt {prompt}"

# Start
.\local_vision_supervisor_detach.bat
```

For full unattended operation, install the supervisor as a Windows Scheduled Task — the XML templates are easy to adapt.

## Hardware notes

- **5070 Ti / 5080 / 5090 (16 GB+)** — recommended. Dual-worker mode runs comfortably.
- **4090 (24 GB)** — works, slightly lower throughput per watt.
- **3090 / 4080 (16 GB)** — works in single-worker mode; FLUX may need offload.
- **Anything <12 GB VRAM** — run with FLUX disabled.

Watch out for:
- `BiRefNet` and `AuraSR` need to stay resident or you eat 30 s per job in load time.
- `Qwen-VL` is optional — it adds gray-zone classification accuracy at the cost of ~7× slower throughput. Most users should leave it disabled.
- The watchdog is non-negotiable on long unattended runs. Wedged workers will silently kill throughput.

## Status

Used to process product-image backlogs on a single RTX 5070 Ti workstation. Maintained as a reference implementation.

## License

Personal and research use. Commercial deployment requires contact.

## Attribution

Credit for the original repository material.

> Thomas D. Jarvis, JE Horizon LLC (https://jehorizon.com)

```bibtex
@misc{jarvis2026rtxvisionpipeline,
  author = {Jarvis, Thomas D.},
  title = {RTX Vision Pipeline},
  year = {2026},
  url = {https://github.com/thron-j/rtx-vision-pipeline},
  note = {Thomas D. Jarvis, JE Horizon LLC (https://jehorizon.com)}
}
```

Questions or feedback? [Join the JE Horizon Discord][je-horizon-discord].

[je-horizon-discord]: https://discord.gg/PtuHZDv5ju
