# Local Vision Pipeline Orchestration — Apr 26 2026

## Problem
Current worker loads BiRefNet + AuraSR per-asset. FLUX would compete for the
same VRAM. Loading + unloading models per asset wastes 20-30s of cold-load
time; on a 38-asset product that's 12-18 min of pure model swap.

## Cache state (D:\DevCache\huggingface\hub)
- BiRefNet (RMBG): 844MB
- AuraSR-v2: 4.7GB
- FLUX.1-Fill-dev: 32GB
- BiRefNet matting: 424MB
- CLIP/SigLIP: 4.1GB
- Grounding DINO: 659MB
**Total: 47GB persisted on D: drive — no per-run downloads.**

## VRAM Budget (16GB RTX 5070 Ti)
| Model            | VRAM  | Notes |
|------------------|-------|-------|
| BiRefNet (mask)  | ~2GB  | persistent in worker today |
| AuraSR-v2        | ~6GB  | persistent in worker today |
| Real-ESRGAN      | ~1GB  | optional finishing pass    |
| **Worker total** |~9GB | leaves 7GB headroom         |
| FLUX-Fill-dev (bf16 + 4-bit T5 + cpu_offload) | ~13-14GB | needs full GPU |
| LTX-Video (FP8)  | ~7-9GB | competes with worker |
| Wan2.2 TI2V-5B Q4 | ~8-10GB | competes with worker |

**Conclusion: FLUX and worker cannot co-exist. Must orchestrate phase-batching.**

## Current state (this session)
1. Worker loads BiRefNet+AuraSR (~9GB VRAM)
2. For each asset:
   a. Download source
   b. BiRefNet mask
   c. AuraSR enhance
   d. Save → upload S3
3. Result: 12-15s per asset at 1024px. Good.

## Proposed architecture: chunked phase-batched

### Architecture A — single-process phase batching (within ONE worker)
The worker decides per-batch which models it needs and loads ONLY those.

```
PHASE A — clean enhance (no FLUX needed)
  load: BiRefNet, AuraSR (~9GB)
  process: all assets where quality_gate.decide() == "pass"
  unload: nothing (these stay resident)

PHASE B — FLUX repaint
  unload: BiRefNet, AuraSR (free 9GB)
  load: FLUX-Fill (~13GB)
  process: all assets where decide() == "repaint"
    (use BiRefNet via flux_server's RPC if separated; or stash a CPU copy)
  unload: FLUX
  reload: BiRefNet, AuraSR

PHASE C — back to normal stream
```

**Cost:** model swap between phases (~20s each direction).
**Benefit:** all repaint jobs in one batch share the FLUX load.

### Architecture B — persistent FLUX server (PREFERRED)
Run FLUX as a separate process on its own port. Worker doesn't fight for VRAM
because FLUX is loaded once at server startup.

```
PROCESS 1: vision worker (BiRefNet + AuraSR, ~9GB VRAM)
PROCESS 2: flux_server.py (FLUX-Fill, ~13GB VRAM)
PROCESS 3: video_server.py (LTX-Video, ~7-9GB VRAM)
```

**Total VRAM at peak: 31GB — DOES NOT FIT 16GB box.**

So we must SERIALIZE which server holds VRAM. Strategy:
- Worker has top priority (always loaded — it's the throughput baseline).
- FLUX server has /unload endpoint. Worker calls it when worker is idle and
  a repaint job needs to fire.
- Video server has the same.
- Coordinator (the worker) makes the calls:
  ```
  if need_flux:
    POST flux_server/load (loads FLUX, evicts video if needed)
    POST flux_server/repaint
    (FLUX stays resident until video needed)
  if need_video:
    POST flux_server/unload
    POST video_server/load
    POST video_server/generate
  ```

### Architecture C — single coordinator + lazy server loaders (RECOMMENDED)
Best of both. Three FastAPI servers — each loads on first request, evicts on
explicit /unload, stays warm between calls. The worker has:
- BiRefNet+AuraSR loaded in-process (always — these are the bottleneck path
  for the bulk catalog).
- Coordinator that:
  1. Checks asset's `quality_gate.decide()` verdict.
  2. If "pass": process in-worker (fastest path).
  3. If "repaint": worker temporarily releases AuraSR (~6GB freed),
     POSTs to flux_server, gets back PNG, runs final BiRefNet+AuraSR over
     the FLUX output, uploads.
  4. If "video": same dance with video_server.
  5. After repaint/video done, worker reloads AuraSR for next normal asset.

This gives:
- Bulk path (most assets): no model swap, no HTTP, just BiRefNet+AuraSR.
- FLUX path: ~3s HTTP roundtrip + ~10s FLUX inference + 5s AuraSR finishing.
  Better than the 30s+ cold-load tax we'd pay loading FLUX inside the worker.

## Implementation plan
1. ✅ FLUX server: `local_vision_flux_server.py` (built this session)
2. ✅ Video server: `local_video_http_server.py` (built earlier)
3. TODO: worker integration — when `quality_gate.decide() == "repaint"` AND
   LOCAL_FLUX_SERVER_URL is set, route via HTTP instead of in-process load.
4. TODO: AuraSR temporary unload between FLUX call + final pass (saves
   competition window).
5. TODO: a tiny supervisor that ensures only ONE of (FLUX server, video
   server) holds VRAM at any time (the worker is always loaded).

## Throughput projections
Current: ~13s/asset average across 38 assets = 8m20s per product.
After Architecture C:
- Pure-pass assets (~70% per memory): no change, 13s.
- FLUX-repaint assets (~20%): ~25s each (3s HTTP + 12s FLUX + 6s AuraSR + 4s upload).
- LTX video (one per product): ~95s.
Estimate: 8min product avg + 95s video = ~9.5 min/product all-in.

## VRAM safety
- Worker watchdog polls `nvidia-smi`. If free < 1GB, evict AuraSR before
  any HTTP-server call to give it room.
- Servers' /health returns vram_free_mb. Coordinator checks before issuing.
