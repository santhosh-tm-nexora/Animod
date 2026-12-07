"""Temporary visual backend: imported motion clips and Workers AI stills."""

from __future__ import annotations

import base64
import os
from io import BytesIO
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import NamedTemporaryFile

import requests
from PIL import Image

from src.video_router import probe_video
from src.wan_preview import WanPreview


def _generate_still(prompt: str, destination: Path, import_path: Path) -> None:
    account = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    token = os.getenv("CLOUDFLARE_API_TOKEN")
    if not account or not token:
        raise ValueError(
            "Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN, "
            f"or supply {import_path}."
        )

    response = requests.post(
        f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/"
        "@cf/black-forest-labs/flux-1-schnell",
        headers={"Authorization": f"Bearer {token}"},
        json={"prompt": prompt[:2048], "steps": 4},
        timeout=(10, 120),
    )
    response.raise_for_status()
    result = response.json()
    if not result.get("success") or not result.get("result", {}).get("image"):
        raise ValueError("Workers AI returned no image.")

    with Image.open(BytesIO(base64.b64decode(result["result"]["image"], validate=True))) as image:
        with NamedTemporaryFile(dir=destination.parent, suffix=".png", delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            image.convert("RGB").save(temp_path)
            temp_path.replace(destination)
        finally:
            temp_path.unlink(missing_ok=True)


def prepare_free_visuals(plan: dict, run_dir: Path) -> dict:
    frame_dir = run_dir / "keyframes"
    frame_dir.mkdir(parents=True, exist_ok=True)
    token = os.getenv("HF_TOKEN")
    wan = None
    for beat in plan["beats"]:
        stem = f"beat_{beat['id']}"
        import_path = frame_dir / f"{stem}.png"
        candidates = (import_path.with_suffix(ext) for ext in (".png", ".jpg", ".jpeg", ".webp"))
        imported = next((path for path in candidates if path.is_file()), None)
        generated_still = frame_dir / f"{stem}_schnell.png"
        motion = beat["movement_class"] != "STATIC_25D"
        clip = run_dir / "videos" / f"{stem}.mp4"
        generated = clip.with_name(f"{stem}_wan22.mp4")
        if not clip.is_file():
            clip = generated
        if clip.is_file() and motion:
            try:
                probe = probe_video(clip)
            except (CalledProcessError, ValueError, KeyError, IndexError) as exc:
                raise ValueError(f"Could not read video metadata from {clip}.") from exc
            if probe["duration_sec"] < float(beat["duration_sec"]) - 0.04:
                raise ValueError(
                    f"{clip} is too short for the {beat['duration_sec']}s beat. "
                    "Supply a longer clip or move it aside to use a keyframe."
                )
            status = "WAN_22_VIDEO" if clip == generated else "IMPORTED_VIDEO"
            beat.update(raw_video_path=str(clip), video_status=status, probed_video=probe)
            continue

        still = imported
        if still is not None:
            beat.update(start_frame_path=str(still), video_status="IMPORTED_IMAGE_25D")
        else:
            # Give every camera setup its own frame. Reusing one identity anchor
            # here repeated the same viewpoint through the entire free-mode film.
            still = generated_still
            if not still.is_file():
                framing = (
                    "Vertical CGI explainer shot. Keep essential action and subjects "
                    "inside the middle third horizontally for a 9:16 center crop. "
                    "Show foreground and background depth, clear silhouettes and readable materials. "
                    f"No text or labels. Opening camera angle: {beat.get('camera_setup', '')}. "
                )
                _generate_still(framing + beat["start_prompt"], still, import_path)
            beat.update(start_frame_path=str(still), video_status="FLUX_SCHNELL_25D")

        if motion and token:
            try:
                if wan is None:
                    wan = WanPreview(token)
                probe = wan.animate(still=still, beat=beat, destination=generated)
            except Exception as exc:
                # A provider failure should still leave a renderable keyframe.
                beat["fallback_note"] = f"Wan 2.2 preview unavailable ({type(exc).__name__})"
                print(f"Beat {beat['id']}: {beat['fallback_note']}")
            else:
                beat.update(raw_video_path=str(generated), video_status="WAN_22_VIDEO", probed_video=probe)
        elif motion:
            beat["fallback_note"] = "Set HF_TOKEN or import a clip to animate this shot."

    return plan
