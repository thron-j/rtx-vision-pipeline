"""Apr 26 2026 — quality gate inspector.

Owner directive: "FLUX is a tool in our chest that should be used appropriately."

Decides per-asset whether to:
  PASS    — current BiRefNet+RealESRGAN+AuraSR pipeline is sufficient
  REPAINT — route through FLUX-Fill (clean product foreground, ugly bg)
  REJECT  — skip; supplier-noise too dominant for honest enhancement

Inputs are the existing SourceAssessment fields the worker's preflight
already produces (source_kind, clean_confidence, clean_product_confidence,
scores, structure). No new ML calls — this is a deterministic decision.

Public API:
    decide(assessment_dict: dict) -> {"action": "pass"|"repaint"|"reject",
                                       "reason": str}
"""

from __future__ import annotations

from typing import Any, Dict


_FLUX_REPAINT_KINDS = {
    # Source has a clean product but background is supplier-noisy or
    # lifestyle. FLUX repainting the background would produce a catalog-
    # uniform white-studio shot.
    "lifestyle_scene",
    "lifestyle_scene_clean_product",
    "shelf_or_table",
    "outdoor_clean_product",
    "context_shot",
    "white_with_supplier_text",
}

_HARD_REJECT_KINDS = {
    # Multi-view collage / panel — never recoverable without confusion.
    "collage_multi_view",
}

_HUMAN_KINDS = {
    # Routed to Worker B (SAM2 dehumanize) — NOT FLUX. Anti-hallucination.
    "worn_or_held",
    "worn_or_held_absolute",
    "worn_or_held_ambiguous",
    "worn_or_held_detected",
}


def decide(assessment: Dict[str, Any]) -> Dict[str, str]:
    """Map an assessment into an action verdict."""
    source_kind = str(assessment.get("source_kind") or "").strip().lower()
    clean_conf = float(
        assessment.get("clean_product_confidence")
        or assessment.get("clean_confidence")
        or 0.0
    )
    source_conf = float(assessment.get("source_confidence") or 0.0)
    should_enhance = bool(assessment.get("should_enhance", True))

    # Apr 26 2026 — transparent / mesh / glass detection. FLUX background
    # repaint can't fix lifestyle content visible THROUGH the product
    # (gazebo mesh, glass shelves, transparent packaging). The mask is
    # correctly identifying the product as foreground, but background-only
    # repaint leaves through-mask content untouched. For these, skip FLUX
    # — current pipeline (BiRefNet+AuraSR) gives an honest result.
    is_transparent = bool(assessment.get("is_transparent_product"))
    if is_transparent:
        return {"action": "pass", "reason": "transparent_product_skip_flux"}

    # 1. Hard rejects (collage). Never FLUX these.
    if source_kind in _HARD_REJECT_KINDS:
        return {"action": "reject", "reason": f"hard_reject:{source_kind}"}

    # 2. Human-in-frame → Worker B handles dehumanize. Don't FLUX.
    if source_kind in _HUMAN_KINDS or source_kind.startswith("worn_or_held_"):
        return {"action": "pass", "reason": "needs_dehumanize_worker_b"}

    # 3. The standard pipeline can handle it (clean product + good signal).
    if should_enhance and source_kind in {"clean_product", "clean_product_structure"}:
        if clean_conf >= 0.55:
            return {"action": "pass", "reason": "clean_product_high_confidence"}
        # Marginal clean product — let FLUX background-clean it for catalog
        # uniformity since clean_conf is borderline.
        return {"action": "repaint", "reason": "marginal_clean_product"}

    # 4. Specifically called out as a FLUX-worthy kind.
    if source_kind in _FLUX_REPAINT_KINDS and clean_conf >= 0.30:
        return {"action": "repaint", "reason": f"repaint:{source_kind}"}

    # 5. Lifestyle / context with reasonable product visibility — FLUX it.
    if "lifestyle" in source_kind or "scene" in source_kind:
        if clean_conf >= 0.30 or source_conf >= 0.5:
            return {"action": "repaint", "reason": "lifestyle_with_visible_product"}
        return {"action": "reject", "reason": "lifestyle_no_clear_product"}

    # 6. Default: enhance via the regular pipeline. Don't burn FLUX VRAM
    # on something the existing chain can handle.
    return {"action": "pass", "reason": "default_pass_to_enhancer"}


def should_use_flux(assessment: Dict[str, Any]) -> bool:
    """Convenience wrapper: True iff decide() == 'repaint'."""
    return decide(assessment).get("action") == "repaint"


def detect_transparent_product(mask_image) -> bool:
    """Detect transparent / mesh / glass products from a BiRefNet mask.

    Args:
        mask_image: PIL Image (L mode) — BiRefNet output, white=foreground.

    Heuristic: a clean opaque product produces a binary-ish mask (most
    pixels are near 0 or near 255). Transparent products have a meaningful
    share of intermediate alpha values (40-220) — those are pixels where
    BiRefNet thinks something is "kinda product, kinda background." The
    gazebo mesh case had ~22% intermediate-alpha pixels.

    Returns True if intermediate-alpha share exceeds INTERMEDIATE_THRESHOLD
    (default 12%). Threshold is conservative — false positives just mean
    we skip FLUX (acceptable), false negatives waste GPU on a product
    FLUX can't fix.
    """
    try:
        if mask_image.mode != "L":
            mask_image = mask_image.convert("L")
        hist = mask_image.histogram()
        total = sum(hist) or 1
        # Intermediate band: pixels whose alpha is neither clearly background
        # (0-39) nor clearly foreground (221-255).
        intermediate = sum(hist[40:221])
        share = intermediate / float(total)
        return share > 0.12
    except Exception:
        return False


__all__ = ["decide", "should_use_flux", "detect_transparent_product"]
