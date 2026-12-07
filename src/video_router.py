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
from src.ledger import hash_payload


_H3_PRESETS: dict[str, list[dict[str, float]]] = {
    "orbit_right": [
        {"time": 0.0, "azimuth": 0.0, "elevation": 5.0, "distance": 1.0},
        {"time": 1.0, "azimuth": 90.0, "elevation": 10.0, "distance": 0.95},
    ],
    "orbit_left": [
        {"time": 0.0, "azimuth": 0.0, "elevation": 5.0, "distance": 1.0},
        {"time": 1.0, "azimuth": -90.0, "elevation": 10.0, "distance": 0.95},
    ],
    "rise_reveal": [
        {"time": 0.0, "azimuth": 0.0, "elevation": -10.0, "distance": 1.1},
        {"time": 1.0, "azimuth": 25.0, "elevation": 25.0, "distance": 0.85},
    ],
    "slide_right": [
        {"time": 0.0, "azimuth": -25.0, "elevation": 0.0, "distance": 1.0},
        {"time": 1.0, "azimuth": 25.0, "elevation": 0.0, "distance": 1.0},
    ],
    "dolly_in": [
        {"time": 0.0, "azimuth": 0.0, "elevation": 5.0, "distance": 1.15},
        {"time": 1.0, "azimuth": 0.0, "elevation": 5.0, "distance": 0.75},
    ],
}


def _h3_camera_trajectory(beat: dict[str, Any]) -> list[dict[str, float]]:
    preset = (beat.get("camera_preset") or "").strip().lower()
    if preset in _H3_PRESETS:
        return _H3_PRESETS[preset]
    state = (beat.get("camera_state") or "").lower()
    if "left" in state:
        return _H3_PRESETS["orbit_left"]
    if "rise" in state or "reveal" in state or "tilt" in state:
        return _H3_PRESETS["rise_reveal"]
    if "slide" in state or "pan" in state:
        return _H3_PRESETS["slide_right"]
    if "dolly" in state or "zoom" in state or "push" in state:
        return _H3_PRESETS["dolly_in"]
    return _H3_PRESETS["orbit_right"]


def dry_run_video_routes(plan: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Print each shot's route, billed settings, and estimated cost (with retries) without API calls."""
    base_total = 0.0
    max_total = 0.0
    rows: list[dict[str, Any]] = []
    print("\n=== DRY-RUN ROUTE & COST PREVIEW ===")
    for beat in plan.get("beats", []):
        bid = beat["id"]
        mclass = beat.get("movement_class", "STATIC_25D")
        if mclass == "STATIC_25D":
            route, billed, cost = "local_25d", "0s (local FFmpeg)", 0.0
        elif mclass == "CAMERA_CUTAWAY":
            route, billed, cost = settings.h3_max_video_model, "5s @ 768P", settings.cost_h3_max_5s
        elif mclass == "CHARACTER_ACTION":
            dur = 10 if float(beat.get("duration_sec", 4.0)) > 5.5 else 5
            route, billed, cost = settings.kling_video_model, f"{dur}s silent", dur * settings.cost_kling_silent_per_sec
        else:
            route, billed, cost = settings.ltx_video_model, "5s @ LTX", settings.cost_ltx_5s
        worst = cost * (1 + settings.max_video_retries)
        base_total += cost
        max_total += worst
        rows.append({"id": bid, "class": mclass, "route": route, "billed": billed, "est_usd": cost, "max_usd": worst})
        print(f"Beat {bid:2d} | {mclass:16s} | {route:42s} | {billed:15s} | est=${cost:.2f} (max=${worst:.2f})")
    print(f"VIDEO TOTAL: est=${base_total:.2f} | worst-case w/ retries=${max_total:.2f}\n")
    return {"base_total_usd": round(base_total, 2), "max_total_usd": round(max_total, 2), "rows": rows}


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
    """Generate H3 Max / Kling 2.6 Pro / LTX-2.3 clips, probe dimensions, and run 5-frame initial QA."""
    clips_dir = run_dir / "clips"
    qa_dir = run_dir / "qa_strips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    for beat in plan["beats"]:
        bid = beat["id"]
        mclass = beat["movement_class"]
        if beat.get("raw_video_path") and Path(beat["raw_video_path"]).exists():
            beat["video_status"] = "LOCAL_VIDEO_OVERRIDE"
            beat["billed_video_sec"] = 0.0
            continue
        if mclass == "STATIC_25D":
            beat["video_status"] = "LOCAL_25D_PLANNED"
            beat["billed_video_sec"] = 0.0
            continue

        start_path = Path(beat["start_frame_path"])

        passed = False
        for attempt in range(settings.max_video_retries + 1):
            if mclass == "CAMERA_CUTAWAY":
                req_dur = 5
                est_usd = settings.cost_h3_max_5s
                model_id = settings.h3_max_video_model
                payload: dict[str, Any] = {
                    "prompt": f"{beat.get('verb', '')}, {beat.get('camera_state', '')}. {settings.style_wrapper}",
                    "image_url": file_to_data_uri(start_path),
                    "duration": req_dur,
                    "resolution": "768P",
                    "camera_trajectory": _h3_camera_trajectory(beat),
                    "prompt_expansion_mode": "disabled",
                }
                req_hash = hash_payload({"model": model_id, "payload": payload})[:8]
                clip_path = clips_dir / f"beat_{bid}_h3max_{req_hash}_try{attempt}.mp4"
                if not clip_path.exists():
                    res = fal.run_job(
                        step_key=f"beat_{bid}_h3max_{req_hash}_try{attempt}",
                        stage="Stage 8: H3 Max Camera Controls (768P)",
                        model_id=model_id,
                        payload=payload,
                        estimated_usd=est_usd,
                        billed_seconds=float(req_dur),
                        billed_units=f"{req_dur}s @ 768P",
                    )
                    download_file(res["video"]["url"], clip_path)
                beat["billed_video_sec"] = beat.get("billed_video_sec", 0.0) + req_dur

            elif mclass == "CHARACTER_ACTION":
                # Kling 2.6 Pro only accepts "5" or "10" and exposes no seed parameter.
                req_dur_str = "10" if beat["duration_sec"] > 5.5 else "5"
                req_dur = int(req_dur_str)
                est_usd = req_dur * settings.cost_kling_silent_per_sec
                model_id = settings.kling_video_model
                payload = {
                    "prompt": _build_kling_prompt(beat, settings.style_wrapper),
                    "start_image_url": file_to_data_uri(start_path),
                    "duration": req_dur_str,
                    "generate_audio": False,
                }
                req_hash = hash_payload({"model": model_id, "payload": payload})[:8]
                clip_path = clips_dir / f"beat_{bid}_kling_{req_hash}_try{attempt}.mp4"
                if not clip_path.exists():
                    res = fal.run_job(
                        step_key=f"beat_{bid}_kling_{req_hash}_try{attempt}",
                        stage="Stage 8: Kling 2.6 Pro (generate_audio=false)",
                        model_id=model_id,
                        payload=payload,
                        estimated_usd=est_usd,
                        billed_seconds=float(req_dur),
                        billed_units=f"{req_dur}s silent",
                    )
                    download_file(res["video"]["url"], clip_path)
                beat["billed_video_sec"] = beat.get("billed_video_sec", 0.0) + req_dur

            else:
                # SECONDARY_MOTION -> LTX-2.3 22B for real motion in every frame.
                req_dur = 5
                est_usd = settings.cost_ltx_5s
                model_id = settings.ltx_video_model
                payload = {
                    "prompt": f"Smooth subtle 3D camera motion: {beat.get('camera_state', '')}. {settings.style_wrapper}",
                    "image_url": file_to_data_uri(start_path),
                }
                req_hash = hash_payload({"model": model_id, "payload": payload})[:8]
                clip_path = clips_dir / f"beat_{bid}_ltx_{req_hash}_try{attempt}.mp4"
                if not clip_path.exists():
                    res = fal.run_job(
                        step_key=f"beat_{bid}_ltx_{req_hash}_try{attempt}",
                        stage="Stage 8: LTX-2.3 22B Secondary Motion",
                        model_id=model_id,
                        payload=payload,
                        estimated_usd=est_usd,
                        billed_seconds=float(req_dur),
                        billed_units=f"{req_dur}s @ LTX",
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
