"""Stages 5-7: FLUX 3 anchors, Gemini Flash Image Edit continuity, and Dual-Frame Vision QA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import ANCHORS_DIR, Settings
from src.fal_queue import FalQueueClient, download_file, file_to_data_uri
from src.gemini_client import GeminiFlashClient


def _find_anchor_sheet(scene_id: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        candidate = ANCHORS_DIR / f"{scene_id}{ext}"
        if candidate.exists():
            return candidate
    default_char = ANCHORS_DIR / "default_character.png"
    return default_char if default_char.exists() else None


def generate_and_qa_keyframes(
    *,
    plan: dict[str, Any],
    settings: Settings,
    fal: FalQueueClient,
    gemini: GeminiFlashClient,
    run_dir: Path,
) -> dict[str, Any]:
    """Generate start/end keyframes per beat and run Dual-Frame QA before any video spend."""
    kf_dir = run_dir / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)

    anchor_cache: dict[tuple[str, str], Path] = {}

    for beat in plan["beats"]:
        bid = beat["id"]
        scene_id = beat.get("scene_id", f"scene_{bid}")
        identity = beat.get("continuity_id")
        anchor_key = ("identity", identity) if identity else ("scene", scene_id)
        start_path = kf_dir / f"beat_{bid}_start.png"
        end_path = kf_dir / f"beat_{bid}_end.png"

        # 1. Start frame: reuse local anchor sheet or prior scene anchor via Gemini Edit, else FLUX 3
        cached_anchor = anchor_cache.get(anchor_key) or _find_anchor_sheet(scene_id)
        if not start_path.exists():
            if cached_anchor is not None:
                res = fal.run_job(
                    step_key=f"beat_{bid}_start_edit",
                    stage="Stage 6: Continuity Start Frame (Gemini Edit)",
                    model_id=settings.gemini_image_edit_model,
                    payload={
                        "prompt": (
                            "Preserve the reference subject's identity, proportions, clothing "
                            "and recurring props while applying the requested shot and setting. "
                            + beat["start_prompt"]
                        ),
                        "image_urls": [file_to_data_uri(cached_anchor)],
                        "aspect_ratio": "9:16",
                        "num_images": 1,
                    },
                    estimated_usd=settings.cost_gemini_edit,
                    billed_units="1 image",
                )
                download_file(res["images"][0]["url"], start_path)
            else:
                res = fal.run_job(
                    step_key=f"beat_{bid}_start_flux",
                    stage="Stage 5: Anchor Keyframe (FLUX 3)",
                    model_id=settings.flux_image_model,
                    payload={
                        "prompt": beat["start_prompt"],
                        "aspect_ratio": "9:16",
                        "resolution": "1k",
                    },
                    estimated_usd=settings.cost_flux_1k,
                    billed_units="1 image (1k)",
                )
                download_file(res["images"][0]["url"], start_path)
        anchor_cache.setdefault(anchor_key, cached_anchor or start_path)

        beat["start_frame_path"] = str(start_path)

        # 2. End frame (only needed for CAMERA_CUTAWAY FLF2V on Wan 2.7)
        if beat["movement_class"] == "CAMERA_CUTAWAY" and beat.get("end_prompt"):
            passed = False
            for attempt in range(settings.max_image_retries + 1):
                if attempt > 0 or not end_path.exists():
                    edit_res = fal.run_job(
                        step_key=f"beat_{bid}_end_edit_try{attempt}",
                        stage="Stage 6: End Frame (Gemini Edit <=30% delta)",
                        model_id=settings.gemini_image_edit_model,
                        payload={
                            "prompt": (
                                f"Keep exact same 3D scene, character, colors, and lighting. "
                                f"Apply only this small <=30% change: {beat['end_prompt']}"
                            ),
                            "image_urls": [file_to_data_uri(start_path)],
                            "aspect_ratio": "9:16",
                            "num_images": 1,
                        },
                        estimated_usd=settings.cost_gemini_edit,
                        billed_units="1 image",
                    )
                    download_file(edit_res["images"][0]["url"], end_path)

                qa = gemini.generate_json(
                    step_key=f"beat_{bid}_dual_qa_try{attempt}",
                    stage="Stage 7: Dual-Frame Vision QA",
                    prompt=(
                        "Compare Image 1 (start_frame) and Image 2 (end_frame) for a 3D explainer clip. "
                        "Check: (1) consistent character/object identity and colors, (2) consistent background/lighting, "
                        "(3) no extra limbs, melted geometry, or unintended text. "
                        'Return JSON ONLY: {"pass": true|false, "reason": "..."}'
                    ),
                    image_paths=[start_path, end_path],
                    temperature=0.1,
                )
                beat["dual_frame_qa"] = qa
                if qa.get("pass", False):
                    passed = True
                    break

            if passed:
                beat["end_frame_path"] = str(end_path)
            else:
                # Exhausted MAX_IMAGE_RETRIES: prevent wasting video spend on broken geometry
                beat["end_frame_path"] = None
                beat["movement_class"] = "STATIC_25D"
                beat["fallback_note"] = (
                    "Dual-Frame QA failed after MAX_IMAGE_RETRIES; beat switched to STATIC_25D."
                )

    return plan
