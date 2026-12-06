"""Stages 8-9: Cost-aware movement router (Wan 2.7 / Kling 2.6 Pro), ffprobe check, and 5-frame QA."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

from src.config import Settings
from src.fal_queue import FalQueueClient, download_file, file_to_data_uri
from src.gemini_client import GeminiFlashClient


def probe_video(video_path: Path) -> dict[str, Any]:
    """Verify actual downloaded clip dimensions and duration via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height:format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True)
    data = json.loads(out)
    stream = data["streams"][0]
    dur = float(data["format"]["duration"])
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "duration_sec": round(dur, 3),
    }


def extract_5_frame_filmstrip(video_path: Path, strip_path: Path, duration_sec: float) -> Path:
    """Extract 5 evenly spaced frames via FFmpeg and stitch into one horizontal QA strip."""
    frames_dir = strip_path.parent / f"{video_path.stem}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    timestamps = [round(duration_sec * frac, 3) for frac in (0.05, 0.27, 0.50, 0.73, 0.94)]
    frame_paths: list[Path] = []
    for idx, ts in enumerate(timestamps):
        out_img = frames_dir / f"f{idx}.jpg"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                str(ts),
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(out_img),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        frame_paths.append(out_img)

    imgs = [Image.open(p) for p in frame_paths]
    w, h = imgs[0].size
    strip = Image.new("RGB", (w * len(imgs), h))
    for i, im in enumerate(imgs):
        strip.paste(im, (i * w, 0))
    strip.save(strip_path, quality=88)
    return strip_path


def _build_kling_prompt(beat: dict[str, Any], style_wrapper: str) -> str:
    if beat.get("sub_beats") and len(beat["sub_beats"]) == 2:
        a1 = beat["sub_beats"][0]["action"]
        a2 = beat["sub_beats"][1]["action"]
        split_t = beat.get("sub_beat_windows", [{}])[0].get("relative_split_sec", 2.5)
        return (
            f"Continuous 5-second shot in the same room and camera angle. "
            f"From 0s to {split_t:.1f}s: {a1}. "
            f"From {split_t:.1f}s to 5s: {a2}. "
            f"{beat.get('camera_state', 'static medium shot')}. {style_wrapper}"
        )
    if beat.get("action_prompt"):
        return f"{beat['action_prompt']} {beat.get('camera_state', '')}. {style_wrapper}"
    return f"{beat.get('subject', '')} {beat.get('verb', '')}. {beat.get('camera_state', '')}. {style_wrapper}"


def route_and_generate_videos(
    *,
    plan: dict[str, Any],
    settings: Settings,
    fal: FalQueueClient,
    gemini: GeminiFlashClient,
    run_dir: Path,
) -> dict[str, Any]:
    """Generate Wan 2.7 / Kling 2.6 Pro clips, probe dimensions, and run 5-frame initial QA."""
    clips_dir = run_dir / "clips"
    qa_dir = run_dir / "qa_strips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    for beat in plan["beats"]:
        bid = beat["id"]
        mclass = beat["movement_class"]
        if mclass == "STATIC_25D":
            beat["video_status"] = "LOCAL_25D_PLANNED"
            beat["billed_video_sec"] = 0.0
            continue

        start_path = Path(beat["start_frame_path"])
        end_path = Path(beat["end_frame_path"]) if beat.get("end_frame_path") else None

        passed = False
        for attempt in range(settings.max_video_retries + 1):
            clip_path = clips_dir / f"beat_{bid}_try{attempt}.mp4"
            if mclass == "CAMERA_CUTAWAY":
                req_dur = max(2, min(15, math.ceil(beat["duration_sec"])))
                est_usd = req_dur * settings.cost_wan_720p_per_sec
                payload: dict[str, Any] = {
                    "prompt": f"{beat.get('verb', '')}, {beat.get('camera_state', '')}. {settings.style_wrapper}",
                    "image_url": file_to_data_uri(start_path),
                    "duration": req_dur,
                    "resolution": "720P",
                }
                if end_path and end_path.exists():
                    payload["end_image_url"] = file_to_data_uri(end_path)

                if not clip_path.exists():
                    res = fal.run_job(
                        step_key=f"beat_{bid}_wan_try{attempt}",
                        stage="Stage 8: Wan 2.7 720p FLF2V",
                        model_id=settings.wan_video_model,
                        payload=payload,
                        estimated_usd=est_usd,
                        billed_seconds=float(req_dur),
                        billed_units=f"{req_dur}s @ 720P",
                    )
                    download_file(res["video"]["url"], clip_path)
                beat["billed_video_sec"] = beat.get("billed_video_sec", 0.0) + req_dur

            elif mclass == "CHARACTER_ACTION":
                # Kling 2.6 Pro only accepts "5" or "10" and exposes no seed parameter.
                req_dur_str = "10" if beat["duration_sec"] > 5.5 else "5"
                req_dur = int(req_dur_str)
                est_usd = req_dur * settings.cost_kling_silent_per_sec
                payload = {
                    "prompt": _build_kling_prompt(beat, settings.style_wrapper),
                    "image_url": file_to_data_uri(start_path),
                    "duration": req_dur_str,
                    "generate_audio": False,
                }
                if not clip_path.exists():
                    res = fal.run_job(
                        step_key=f"beat_{bid}_kling_try{attempt}",
                        stage="Stage 8: Kling 2.6 Pro (generate_audio=false)",
                        model_id=settings.kling_video_model,
                        payload=payload,
                        estimated_usd=est_usd,
                        billed_seconds=float(req_dur),
                        billed_units=f"{req_dur}s silent",
                    )
                    download_file(res["video"]["url"], clip_path)
                beat["billed_video_sec"] = beat.get("billed_video_sec", 0.0) + req_dur

            # Verify actual downloaded dimensions via ffprobe
            probe = probe_video(clip_path)
            beat["probed_video"] = probe

            # Stage 9: 5-frame initial filmstrip visual screen
            strip_path = extract_5_frame_filmstrip(
                clip_path, qa_dir / f"beat_{bid}_try{attempt}_5strip.jpg", probe["duration_sec"]
            )
            qa = gemini.generate_json(
                step_key=f"beat_{bid}_5frame_qa_try{attempt}",
                stage="Stage 9: 5-Frame Filmstrip Initial Screen",
                prompt=(
                    f"This 5-frame strip shows a generated 3D clip for: '{beat.get('narration', '')}'. "
                    "Screen for obvious broken limbs, severe object morphing, or style collapse. "
                    'Return JSON ONLY: {"pass": true|false, "reason": "..."}'
                ),
                image_paths=[strip_path],
                temperature=0.1,
            )
            beat["clip_qa"] = qa
            if qa.get("pass", False):
                beat["raw_video_path"] = str(clip_path)
                beat["video_status"] = "PASSED_REGEN" if attempt > 0 else "PASSED_FIRST_GEN"
                passed = True
                break

        if not passed:
            beat["movement_class"] = "STATIC_25D"
            beat["raw_video_path"] = None
            beat["video_status"] = "FALLBACK_25D_AFTER_REGEN"

    return plan
