"""Animate preview keyframes using the public Wan 2.2 Space."""

import math
import shutil
from pathlib import Path

from src.video_router import probe_video


SPACE = "zerogpu-aoti/wan2-2-fp8da-aoti-faster"


class WanPreview:
    def __init__(self, token: str):
        from gradio_client import Client

        self.client = Client(SPACE, token=token, verbose=False)

    def animate(self, *, still: Path, beat: dict, destination: Path) -> dict:
        from gradio_client import handle_file

        subject = beat.get("subject", "")
        action = beat.get("action_prompt") or beat.get("verb", "")
        camera = beat.get("camera_state") or "locked camera"
        opening_angle = beat.get("camera_setup", "")
        identity = beat.get("visual_identity", "")
        prompt = (
            f"One continuous stylized 3D shot. Preserve the input subject's shape, "
            f"materials and lighting throughout. Subject: {subject}. Action: {action}. "
            f"Keep these identity details fixed: {identity}. "
            f"Camera framing: {opening_angle}. Camera movement: {camera}. "
            "Show coherent subject motion and spatial depth."
        )
        duration = float(beat["duration_sec"])
        if duration > 5:
            raise ValueError("Wan preview clips are limited to five seconds.")
        result = self.client.submit(
            input_image=handle_file(str(still)),
            prompt=prompt,
            duration_seconds=min(5.0, max(0.5, math.ceil(duration * 2) / 2 + 0.25)),
            api_name="/generate_video",
        ).result(timeout=240)
        if isinstance(result, tuple):
            result = result[0]
        if isinstance(result, dict):
            result = result.get("video") or result.get("path")
        if not result:
            raise ValueError("Wan returned no clip.")
        clip = Path(result)
        probe = probe_video(clip)
        if probe["duration_sec"] < duration - 0.04:
            raise ValueError("Wan returned a clip shorter than the beat.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        pending = destination.with_suffix(".partial")
        try:
            shutil.copyfile(clip, pending)
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)
        return probe
