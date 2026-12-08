"""Stages 5-7: FLUX 3 anchors, Gemini Flash Image Edit continuity, and Dual-Frame Vision QA."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from src.config import ANCHORS_DIR, Settings
from src.fal_queue import FalQueueClient, download_file, file_to_data_uri
from src.gemini_client import GeminiFlashClient
from src.ledger import hash_payload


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
    """Generate start keyframes per beat and run Continuity Vision QA before any video spend."""
    kf_dir = run_dir / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)

    anchor_cache: dict[tuple[str, str], Path] = {}

    for beat in plan["beats"]:
        bid = beat["id"]
        scene_id = beat.get("scene_id", f"scene_{bid}")
        identity = beat.get("continuity_id")
        anchor_key = ("identity", identity) if identity else ("scene", scene_id)
        cached_anchor = anchor_cache.get(anchor_key) or _find_anchor_sheet(scene_id)
        anchor_digest = (
            hashlib.sha256(cached_anchor.read_bytes()).hexdigest()[:12]
            if cached_anchor is not None and cached_anchor.exists()
            else ""
        )
        img_model = settings.gemini_image_edit_model if cached_anchor is not None else settings.flux_image_model
        kf_hash = hash_payload(
            {"prompt": beat.get("start_prompt", ""), "model": img_model, "anchor_sha": anchor_digest}
        )[:8]
        start_path = kf_dir / f"beat_{bid}_{kf_hash}_start.png"

        # 1. Start frame: reuse local anchor sheet or prior scene anchor via Gemini Edit, else FLUX 3
        if not start_path.exists():
            if cached_anchor is not None:
                res = fal.run_job(
                    step_key=f"beat_{bid}_{kf_hash}_start_edit",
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
                    step_key=f"beat_{bid}_{kf_hash}_start_flux",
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

        # 2. Continuity & Quality QA against approved anchor (when available) before video spend
        if cached_anchor is not None and cached_anchor != start_path:
            qa = gemini.generate_json(
                step_key=f"beat_{bid}_{kf_hash}_continuity_qa",
                stage="Stage 7: Anchor Continuity Vision QA",
                prompt=(
                    "Compare Image 1 (approved reference anchor) and Image 2 (new shot frame) for a 3D explainer. "
                    "Check: (1) consistent character/prop identity and colors, (2) clean 3D geometry without extra limbs or unintended text. "
                    'Return JSON ONLY: {"pass": true|false, "reason": "..."}'
                ),
                image_paths=[cached_anchor, start_path],
                temperature=0.1,
            )
            beat["continuity_qa"] = qa
            if not qa.get("pass", True):
                beat["fallback_note"] = f"Continuity QA warning: {qa.get('reason', '')}"

        anchor_cache.setdefault(anchor_key, cached_anchor or start_path)
        beat["start_frame_path"] = str(start_path)
        beat["end_frame_path"] = None

    return plan
