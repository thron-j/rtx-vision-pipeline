"""Side-by-side benchmark: CLIP zero-shot vs Qwen2.5-VL classifier.

Runs both classifiers against a labeled set of source images, measures
accuracy + per-kind precision/recall + latency. Outputs a markdown report
with the verdicts for each sample.

Usage:
    cd "E:/auton dropshipper"
    "/e/auton dropshipper/local-vision/.venv/Scripts/python.exe" backend/scripts/vision_classifier_benchmark.py

Test images live under tmp_vision_review/ — labels are inline in TEST_CASES below.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

# Ensure backend scripts dir on path
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

# Six labeled samples we already verified by eye in this session.
# Plus three more grabbed from the same product family for variety.
ROOT = Path(r"E:/auton dropshipper/tmp_vision_review")
TEST_CASES: list[dict[str, Any]] = [
    {
        "label": "kocaso_headphones_clean",
        "path": ROOT / "sample6.png",
        "expected": "clean_product",
        "expected_text": False,
        "expected_human": False,
        "expected_lifestyle": False,
    },
    {
        "label": "pet_harness_dog_worn",
        "path": ROOT / "sample1.png",
        "expected": "worn_or_held",
        "expected_text": False,
        "expected_human": True,  # dog body counts as 'human/body part' per our rule
        "expected_lifestyle": False,
    },
    {
        "label": "vanity_mirror_infographic",
        "path": ROOT / "sample2.png",
        "expected": "infographic_text",
        "expected_text": True,
        "expected_human": False,
        "expected_lifestyle": True,
    },
    {
        "label": "ginkgo_decor_infographic",
        "path": ROOT / "sample3.png",
        "expected": "infographic_text",
        "expected_text": True,
        "expected_human": False,
        "expected_lifestyle": False,
    },
    {
        "label": "lazy_susan_clean",
        "path": ROOT / "sample4.png",
        "expected": "clean_product",
        "expected_text": False,
        "expected_human": False,
        "expected_lifestyle": False,
    },
    {
        "label": "bath_rug_lifestyle",
        "path": ROOT / "sample5.png",
        "expected": "lifestyle_scene",
        "expected_text": False,
        "expected_human": False,
        "expected_lifestyle": True,
    },
    {
        "label": "vacuum_collage",
        "path": ROOT / "new1.png",
        "expected": "collage_multi_view",
        "expected_text": True,
        "expected_human": False,
        "expected_lifestyle": False,
    },
    {
        "label": "vacuum_clean",
        "path": ROOT / "new2.png",
        "expected": "clean_product",
        "expected_text": False,
        "expected_human": False,
        "expected_lifestyle": False,
    },
    {
        "label": "moon_lamp_lifestyle",
        "path": ROOT / "new3.png",
        "expected": "lifestyle_scene",
        "expected_text": False,
        "expected_human": False,
        "expected_lifestyle": True,
    },
]


def _run_clip(image: Image.Image) -> tuple[dict[str, float], str, float]:
    """Stock CLIP zero-shot — mirrors the worker's _source_prompt_scores."""
    from transformers import AutoProcessor, CLIPModel
    import torch

    if not hasattr(_run_clip, "_model"):
        model_id = "openai/clip-vit-large-patch14"
        processor = AutoProcessor.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id)
        if torch.cuda.is_available():
            model = model.to("cuda")
        model.eval()
        _run_clip._model = model  # type: ignore[attr-defined]
        _run_clip._processor = processor  # type: ignore[attr-defined]

    model = _run_clip._model  # type: ignore[attr-defined]
    processor = _run_clip._processor  # type: ignore[attr-defined]

    prompts = {
        "clean_product": "a clean studio ecommerce product photo of a product or included accessories on a white background with no human, no skin, and no person visible",
        "infographic_text": "an ecommerce infographic or marketing graphic with text labels, callouts, measurements, or design overlays",
        "collage_multi_view": "a product collage or multi-panel image showing several views or several separate product cutouts in one frame",
        "lifestyle_scene": "a lifestyle or in-use scene showing a product in a room, bathroom, kitchen, car, or outdoor environment",
        "worn_or_held": "a photo with visible human skin, a hand, fingers, an arm, a face, or a body holding, wearing, or using a product",
    }
    t0 = time.perf_counter()
    inputs = processor(
        text=list(prompts.values()),
        images=image,
        return_tensors="pt",
        padding="max_length",
    )
    device = next(model.parameters()).device
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
    logits = outputs.logits_per_image[0]
    probs = logits.softmax(dim=-1).cpu().tolist()
    elapsed = time.perf_counter() - t0
    scores = {k: float(p) for k, p in zip(prompts.keys(), probs)}
    top_kind = max(scores, key=scores.get)
    return scores, top_kind, elapsed


def _run_qwen(image: Image.Image) -> tuple[dict[str, Any] | None, float]:
    import qwen_vl_classifier as qvc

    t0 = time.perf_counter()
    result = qvc.classify(image)
    elapsed = time.perf_counter() - t0
    return result, elapsed


def main() -> int:
    cases = [c for c in TEST_CASES if c["path"].exists()]
    skipped = [c["label"] for c in TEST_CASES if not c["path"].exists()]
    if skipped:
        print(f"[warn] missing samples: {skipped}", file=sys.stderr)
    if not cases:
        print("No test cases — populate tmp_vision_review/ first", file=sys.stderr)
        return 1

    print(f"Running {len(cases)} test cases through CLIP + Qwen2.5-VL...")
    print()

    rows: list[dict[str, Any]] = []
    clip_correct = 0
    qwen_correct = 0
    qwen_text_correct = 0
    qwen_text_total = 0
    qwen_human_correct = 0
    qwen_human_total = 0
    qwen_lifestyle_correct = 0
    qwen_lifestyle_total = 0
    clip_time_total = 0.0
    qwen_time_total = 0.0

    for case in cases:
        img = Image.open(case["path"]).convert("RGB")
        clip_scores, clip_top, clip_t = _run_clip(img)
        qwen, qwen_t = _run_qwen(img)
        clip_time_total += clip_t
        qwen_time_total += qwen_t

        clip_hit = clip_top == case["expected"]
        qwen_hit = bool(qwen) and qwen["kind"] == case["expected"]
        if clip_hit:
            clip_correct += 1
        if qwen_hit:
            qwen_correct += 1

        if qwen:
            qwen_text_total += 1
            if qwen["has_text_overlay"] == case["expected_text"]:
                qwen_text_correct += 1
            qwen_human_total += 1
            if qwen["has_human"] == case["expected_human"]:
                qwen_human_correct += 1
            qwen_lifestyle_total += 1
            if qwen["is_lifestyle_scene"] == case["expected_lifestyle"]:
                qwen_lifestyle_correct += 1

        rows.append(
            {
                "label": case["label"],
                "expected": case["expected"],
                "clip_top": clip_top,
                "clip_hit": clip_hit,
                "clip_top_score": round(clip_scores[clip_top], 3),
                "clip_t": round(clip_t * 1000, 0),
                "qwen": qwen,
                "qwen_hit": qwen_hit,
                "qwen_t": round(qwen_t * 1000, 0),
            }
        )

    n = len(cases)
    report = ROOT / "benchmark_report.md"
    lines: list[str] = []
    lines.append("# Vision Classifier Benchmark — CLIP vs Qwen2.5-VL")
    lines.append("")
    lines.append(f"- Test cases: **{n}**")
    lines.append(f"- CLIP kind accuracy: **{clip_correct}/{n} ({100 * clip_correct / n:.0f}%)**")
    lines.append(f"- Qwen kind accuracy: **{qwen_correct}/{n} ({100 * qwen_correct / n:.0f}%)**")
    if qwen_text_total:
        lines.append(
            f"- Qwen text-overlay flag accuracy: **{qwen_text_correct}/{qwen_text_total} "
            f"({100 * qwen_text_correct / qwen_text_total:.0f}%)**"
        )
    if qwen_human_total:
        lines.append(
            f"- Qwen has-human flag accuracy: **{qwen_human_correct}/{qwen_human_total} "
            f"({100 * qwen_human_correct / qwen_human_total:.0f}%)**"
        )
    if qwen_lifestyle_total:
        lines.append(
            f"- Qwen lifestyle-scene flag accuracy: **{qwen_lifestyle_correct}/{qwen_lifestyle_total} "
            f"({100 * qwen_lifestyle_correct / qwen_lifestyle_total:.0f}%)**"
        )
    lines.append(f"- Mean latency CLIP: **{clip_time_total / n * 1000:.0f}ms**")
    lines.append(f"- Mean latency Qwen: **{qwen_time_total / n * 1000:.0f}ms**")
    lines.append("")
    lines.append("## Per-sample verdicts")
    lines.append("")
    lines.append("| Label | Expected | CLIP top | CLIP hit? | Qwen kind | Qwen hit? | Qwen text? | Qwen human? | Qwen lifestyle? |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        q = row["qwen"]
        q_kind = q["kind"] if q else "—"
        q_text = q["has_text_overlay"] if q else "—"
        q_human = q["has_human"] if q else "—"
        q_life = q["is_lifestyle_scene"] if q else "—"
        lines.append(
            f"| {row['label']} | {row['expected']} | {row['clip_top']} ({row['clip_top_score']}) | "
            f"{'✅' if row['clip_hit'] else '❌'} | {q_kind} | "
            f"{'✅' if row['qwen_hit'] else '❌'} | {q_text} | {q_human} | {q_life} |"
        )
    lines.append("")
    lines.append("## Qwen reasoning samples")
    lines.append("")
    for row in rows:
        q = row["qwen"]
        if q:
            lines.append(f"- **{row['label']}** → `{q['kind']}` (conf={q['confidence']:.2f}): {q['reasoning']}")
        else:
            lines.append(f"- **{row['label']}** → Qwen returned None (fallback to CLIP)")

    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {report}\n")
    print("\n".join(lines))

    # Also dump raw rows JSON for downstream
    (ROOT / "benchmark_rows.json").write_text(
        json.dumps(rows, indent=2, default=str), encoding="utf-8"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
