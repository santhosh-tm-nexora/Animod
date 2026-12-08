"""Stages 8-9: Cost-aware movement router (Wan 2.7 / Kling 2.6 Pro), ffprobe check, and 5-frame QA."""

from __future__ import annotations

import hashlib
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


LTX_VIDEO_CONFIG = {
    "width": 720,
    "height": 1280,
    "num_frames": 121,
    "fps": 25,
    "usd_per_megapixel": 0.0018,
}


def estimate_ltx_cost_usd(cfg: dict[str, Any] | None = None) -> float:
    """Compute LTX-2.3 cost from the exact dimensions and frame count sent in the request."""
    c = cfg or LTX_VIDEO_CONFIG
    megapixels = (c["width"] * c["height"] * c["num_frames"]) / 1_000_000.0
    return round(megapixels * c["usd_per_megapixel"], 4)


_H3_FREE_PRESETS: dict[str, str] = {
    "slide_right": "truck_right",
    "truck_right": "truck_right",
    "slide_left": "truck_left",
    "truck_left": "truck_left",
    "pan_right": "pan_right",
    "pan_left": "pan_left",
    "dolly_in": "dolly_in",
    "dolly_out": "dolly_out",
    "pedestal_up": "pedestal_up",
    "pedestal_down": "pedestal_down",
    "tilt_up": "tilt_up",
    "tilt_down": "tilt_down",
}

_H3_TRAJECTORIES: dict[str, list[dict[str, float]]] = {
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
}


def build_h3_camera_params(beat: dict[str, Any]) -> dict[str, Any]:
    """Map explicit planner camera_preset to H3 Max free_camera_preset or camera_trajectory; fail on ambiguous moves."""
    bid = beat.get("id", "?")
    raw = (beat.get("camera_preset") or "").strip().lower()
    if raw in _H3_FREE_PRESETS:
        return {"free_camera_preset": _H3_FREE_PRESETS[raw]}
    if raw in _H3_TRAJECTORIES:
        return {"camera_trajectory": _H3_TRAJECTORIES[raw]}
    raise ValueError(
        f"Beat {bid}: unsupported or missing camera_preset '{beat.get('camera_preset', '')}'. "
        f"Allowed: {sorted(list(_H3_FREE_PRESETS.keys()) + list(_H3_TRAJECTORIES.keys()))}"
    )


VALID_ROUTES = {"CAMERA_CUTAWAY", "CHARACTER_ACTION", "SECONDARY_MOTION", "STATIC_25D"}


def dry_run_video_routes(
    plan: dict[str, Any], settings: Settings, committed_usd: float = 0.0
) -> dict[str, Any]:
    """Validate routes/durations and print keyframes + video subtotal + full run estimate without API calls."""
    beats = plan.get("beats", [])
    if not beats:
        raise ValueError("Plan has no beats to route (empty plan rejected).")

    video_base = 0.0
    video_max = 0.0
    kf_base = 0.0
    rows: list[dict[str, Any]] = []
    ltx_cost = estimate_ltx_cost_usd()
    ltx_max_sec = round(LTX_VIDEO_CONFIG["num_frames"] / LTX_VIDEO_CONFIG["fps"], 2)
    ltx_billed = (
        f"{LTX_VIDEO_CONFIG['width']}x{LTX_VIDEO_CONFIG['height']} "
        f"{LTX_VIDEO_CONFIG['num_frames']}f@{LTX_VIDEO_CONFIG['fps']}fps"
    )
    print("\n=== DRY-RUN FAL COST ESTIMATE ===")
    for i, beat in enumerate(beats):
        bid = beat.get("id", i + 1)
        mclass = beat.get("movement_class")
        if mclass not in VALID_ROUTES:
            raise ValueError(
                f"Beat {bid}: unknown movement_class '{mclass}'. Allowed: {sorted(VALID_ROUTES)}"
            )
        shot_dur = float(beat.get("duration_sec") or beat.get("intended_duration_sec") or 0.0)
        kf_exists = bool(beat.get("start_frame_path") and Path(beat["start_frame_path"]).exists())
        kf_cost = 0.0 if kf_exists else (settings.cost_flux_1k if i == 0 else settings.cost_gemini_edit)
        kf_base += kf_cost

        vid_exists = bool(beat.get("raw_video_path") and Path(beat["raw_video_path"]).exists())
        if mclass == "STATIC_25D":
            route, billed, cost = "local_25d", "0s (local FFmpeg)", 0.0
        elif mclass == "CAMERA_CUTAWAY":
            if shot_dur > 15.0:
                raise ValueError(f"Beat {bid}: CAMERA_CUTAWAY duration {shot_dur:.2f}s exceeds H3 Max 15.0s clip.")
            req_dur = max(5, math.ceil(shot_dur))
            cam_params = build_h3_camera_params(beat)
            cam_desc = cam_params.get("free_camera_preset") or f"traj({beat.get('camera_preset')})"
            cost = 0.0 if vid_exists else round(req_dur * (settings.cost_h3_max_5s / 5.0), 4)
            route, billed = settings.h3_max_video_model, f"{req_dur}s @ 768P ({cam_desc})"
        elif mclass == "CHARACTER_ACTION":
            if shot_dur > 10.0:
                raise ValueError(f"Beat {bid}: CHARACTER_ACTION duration {shot_dur:.2f}s exceeds Kling 10.0s clip.")
            dur = 10 if shot_dur > 5.0 else 5
            cost = 0.0 if vid_exists else dur * settings.cost_kling_silent_per_sec
            route, billed = settings.kling_video_model, f"{dur}s silent"
        else:  # SECONDARY_MOTION
            if shot_dur > ltx_max_sec:
                raise ValueError(f"Beat {bid}: SECONDARY_MOTION duration {shot_dur:.2f}s exceeds LTX {ltx_max_sec:.2f}s clip.")
            cost = 0.0 if vid_exists else ltx_cost
            route, billed = settings.ltx_video_model, ltx_billed

        worst = cost * (1 + settings.max_video_retries)
        video_base += cost
        video_max += worst
        rows.append({"id": bid, "class": mclass, "route": route, "billed": billed, "est_usd": cost, "max_usd": worst})
        print(f"Beat {bid:2d} | {mclass:16s} | {route:38s} | {billed:26s} | est=${cost:.4f} (max=${worst:.4f})")

    kf_max = kf_base * (1 + settings.max_image_retries)
    full_base = committed_usd + kf_base + video_base
    full_max = committed_usd + kf_max + video_max
    print(f"KEYFRAME SUBTOTAL       : est=${kf_base:.4f} | max w/ retries=${kf_max:.4f}")
    print(f"FAL VIDEO SUBTOTAL      : est=${video_base:.4f} | max w/ retries=${video_max:.4f}")
    print(f"ALREADY COMMITTED       : ${committed_usd:.4f}")
    print(f"FULL RUN ESTIMATE       : est=${full_base:.4f} | worst-case=${full_max:.4f} (cap=${settings.max_run_cost_usd:.2f})\n")
    return {
        "keyframe_base_usd": round(kf_base, 4),
        "keyframe_max_usd": round(kf_max, 4),
        "video_base_usd": round(video_base, 4),
        "video_max_usd": round(video_max, 4),
        "committed_usd": round(committed_usd, 4),
        "base_total_usd": round(full_base, 4),
        "max_total_usd": round(full_max, 4),
        "rows": rows,
    }


def validate_and_price_plan(
    plan: dict[str, Any], settings: Settings, ledger: Any = None
) -> dict[str, Any]:
    """Validate all routes/durations/camera moves and check full worst-case cost against max_run_cost_usd."""
    committed = ledger.committed_usd() if ledger is not None else 0.0
    summary = dry_run_video_routes(plan, settings, committed_usd=committed)
    if summary["max_total_usd"] > settings.max_run_cost_usd:
        raise ValueError(
            f"Full run worst-case cost ${summary['max_total_usd']:.2f} exceeds "
            f"MAX_RUN_COST_USD=${settings.max_run_cost_usd:.2f}. Revise the plan before generating visuals."
        )
    return summary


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
    validate_and_price_plan(plan, settings)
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
                req_dur = max(5, math.ceil(float(beat.get("duration_sec", 5.0))))
                est_usd = round(req_dur * (settings.cost_h3_max_5s / 5.0), 4)
                model_id = settings.h3_max_video_model
                cam_params = build_h3_camera_params(beat)
                payload: dict[str, Any] = {
                    "prompt": f"{beat.get('verb', '')}, {beat.get('camera_state', '')}. {settings.style_wrapper}",
                    "image_url": file_to_data_uri(start_path),
                    "duration": req_dur,
                    "resolution": "768P",
                    "prompt_expansion_mode": "disabled",
                    **cam_params,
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
                req_dur_str = "10" if float(beat["duration_sec"]) > 5.0 else "5"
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
                # SECONDARY_MOTION -> LTX-2.3 22B using single LTX_VIDEO_CONFIG source of truth.
                req_dur = round(LTX_VIDEO_CONFIG["num_frames"] / LTX_VIDEO_CONFIG["fps"], 2)
                est_usd = estimate_ltx_cost_usd()
                model_id = settings.ltx_video_model
                payload = {
                    "prompt": f"Smooth subtle 3D camera motion: {beat.get('camera_state', '')}. {settings.style_wrapper}",
                    "image_url": file_to_data_uri(start_path),
                    "video_size": {"width": LTX_VIDEO_CONFIG["width"], "height": LTX_VIDEO_CONFIG["height"]},
                    "num_frames": LTX_VIDEO_CONFIG["num_frames"],
                    "fps": LTX_VIDEO_CONFIG["fps"],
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
                        billed_units=f"{LTX_VIDEO_CONFIG['width']}x{LTX_VIDEO_CONFIG['height']} {LTX_VIDEO_CONFIG['num_frames']}f@{LTX_VIDEO_CONFIG['fps']}fps",
                    )
                    download_file(res["video"]["url"], clip_path)
                beat["billed_video_sec"] = beat.get("billed_video_sec", 0.0) + req_dur

            # Verify actual downloaded dimensions via ffprobe
            probe = probe_video(clip_path)
            beat["probed_video"] = probe

            # Stage 9: 5-frame initial filmstrip visual screen keyed by actual clip content hash
            clip_hash = hashlib.sha256(clip_path.read_bytes()).hexdigest()[:12]
            strip_path = extract_5_frame_filmstrip(
                clip_path, qa_dir / f"beat_{bid}_{clip_hash}_5strip.jpg", probe["duration_sec"]
            )
            qa = gemini.generate_json(
                step_key=f"beat_{bid}_{clip_hash}_5frame_qa",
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
