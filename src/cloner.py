"""Video Cloning Pipeline: Scene Segmentation -> Vertex AI Analysis -> Nano Banana 3 -> Veo 3.1 Fast -> Assembly."""

from __future__ import annotations

import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from PIL import Image

from src.config import STYLE_WRAPPERS, Settings
from src.gemini_client import GeminiFlashClient
from src.ledger import CostLedger
from src.veo_client import VeoClient, snap_veo_duration
from src.video_router import extract_5_frame_filmstrip, probe_video

_SCENE_PTS_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
_FORBIDDEN_REF_NAMES = ("manuoutput18mb.mp4",)

VALID_TRANSITION_TYPES = ("hard_cut", "dissolve", "wipe", "continuous_move")
RETIME_CAP_MIN = 0.90
RETIME_CAP_MAX = 1.10
VEO_COST_PER_SEC_USD = 0.08
NANO_BANANA_3_1K_COST_USD = 0.034
CLONE_MAX_COST_CAP_USD = 6.00

PILOT_SHOT_SPECS: list[dict[str, Any]] = [
    {
        "test_id": "T3",
        "label": "tilt-up",
        "start_sec": 8.45,
        "end_sec": 10.40,
        "veo_duration_sec": 4,
        "transition_in": "hard_cut",
        "transition_out": "hard_cut",
        "use_end_frame": False,
        "camera_motion": "Smooth upward tilt revealing the full height of the tornado funnel and storm cloud base",
        "action_prompt": (
            "Continuous upward camera tilt from ground-level foreground toward a towering rotating tornado funnel "
            "under dark storm clouds, with swirling dust and debris rising around the vortex."
        ),
        "start_frame_edit_prompt": (
            "Re-render Image 1 in photorealistic live-action cinema style. "
            "Remove all burned-in captions, subtitles, emojis, and text overlays cleanly, reconstructing the underlying scene. "
            "Preserve exact camera angle, framing, horizon, and object positions."
        ),
    },
    {
        "test_id": "T5",
        "label": "bottle",
        "start_sec": 15.62,
        "end_sec": 17.73,
        "veo_duration_sec": 4,
        "transition_in": "hard_cut",
        "transition_out": "hard_cut",
        "use_end_frame": False,
        "camera_motion": "Steady medium close-up tracking the bottle vortex demonstration",
        "action_prompt": (
            "Medium close-up of a clear bottle vortex demonstration with swirling liquid/air funnel inside, "
            "realistic glass/plastic reflections, and natural hand/prop motion."
        ),
        "start_frame_edit_prompt": (
            "Re-render Image 1 in photorealistic live-action cinema style. "
            "Remove all burned-in captions, subtitles, emojis, and text overlays cleanly, reconstructing the underlying scene. "
            "Preserve exact bottle placement, hand/prop pose, camera angle, and spatial layout."
        ),
    },
    {
        "test_id": "T8",
        "label": "exterior-to-interior",
        "start_sec": 24.20,
        "end_sec": 25.90,
        "veo_duration_sec": 6,
        "transition_in": "continuous_move",
        "transition_out": "hard_cut",
        "use_end_frame": False,
        "camera_motion": "Continuous push-in transition from stormy exterior into sheltered interior space",
        "action_prompt": (
            "Continuous camera push-in transitioning from a stormy exterior into a sheltered interior room, "
            "with realistic lighting shift from dark overcast storm light to warm interior ambient light."
        ),
        "start_frame_edit_prompt": (
            "Re-render Image 1 in photorealistic live-action cinema style. "
            "Remove all burned-in captions, subtitles, emojis, and text overlays cleanly, reconstructing the underlying scene. "
            "Preserve exact doorway/window framing, camera angle, and exterior-to-interior spatial layout."
        ),
    },
]


def _validate_source_video_path(video_path: Path) -> None:
    lower_str = str(video_path).lower()
    for forbidden in _FORBIDDEN_REF_NAMES:
        if forbidden in lower_str:
            raise ValueError(
                f"Forbidden reference video '{video_path}': {forbidden} must NEVER be read or used as a generation reference."
            )


def _detect_aspect_ratio(width: int, height: int) -> str:
    if abs(width - height) <= 16:
        return "1:1"
    return "9:16" if height > width else "16:9"


def _has_audio_stream(video_path: Path) -> bool:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return bool(res.stdout.strip())


def _extract_frame(video_path: Path, timestamp_sec: float, out_path: Path) -> Path:
    _validate_source_video_path(video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-ss", f"{max(0.0, timestamp_sec):.3f}",
            "-i", str(video_path), "-frames:v", "1", "-q:v", "2", str(out_path),
        ],
        capture_output=True,
        check=True,
    )
    return out_path


def _extract_frame_by_index(video_path: Path, frame_idx: int, out_path: Path) -> Path:
    """Extract an exact zero-based frame index as a lossless PNG."""
    _validate_source_video_path(video_path)
    if frame_idx < 0:
        raise ValueError(f"frame_idx must be >= 0, got {frame_idx}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vf", f"select=eq(n\\,{frame_idx})",
            "-vsync", "0", "-frames:v", "1", str(out_path),
        ],
        capture_output=True,
        check=True,
    )
    if not out_path.exists():
        raise RuntimeError(f"Failed to extract frame {frame_idx} from {video_path} to {out_path}")
    return out_path


def probe_video_exact(video_path: Path) -> dict[str, Any]:
    """Probe video dimensions, exact rational timebase/fps, and total frame count via ffprobe."""
    _validate_source_video_path(video_path)
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,time_base,nb_frames:format=duration",
        "-of", "json", str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True)
    data = json.loads(out)
    stream = data["streams"][0]
    dur = float(data["format"]["duration"])
    rate_str = stream.get("r_frame_rate") or stream.get("avg_frame_rate") or "30/1"
    rate_frac = Fraction(rate_str)
    fps_float = float(rate_frac)
    nb_frames_raw = stream.get("nb_frames")
    total_frames = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else int(round(dur * fps_float))
    width, height = int(stream["width"]), int(stream["height"])
    return {
        "width": width,
        "height": height,
        "aspect_ratio": _detect_aspect_ratio(width, height),
        "r_frame_rate": f"{rate_frac.numerator}/{rate_frac.denominator}",
        "avg_frame_rate": stream.get("avg_frame_rate", ""),
        "stream_time_base": stream.get("time_base", ""),
        "fps_num": rate_frac.numerator,
        "fps_den": rate_frac.denominator,
        "fps": round(fps_float, 6),
        "total_frames": total_frames,
        "duration_sec": round(dur, 6),
    }


def _sec_to_frame(sec: float, fps_num: int, fps_den: int, total_frames: int | None = None) -> int:
    idx = int(round(sec * fps_num / fps_den))
    if total_frames is not None:
        return max(0, min(total_frames, idx))
    return max(0, idx)


def _frame_to_sec(frame_idx: int, fps_num: int, fps_den: int) -> float:
    return round(frame_idx * fps_den / fps_num, 6)


def validate_source_edit(segments: list[dict[str, Any]], total_frames: int) -> dict[str, Any]:
    """Validate zero-based half-open [start, end) frame ranges for gaps, overlaps, and transition types."""
    if not segments:
        raise ValueError("source_edit must contain at least one segment")
    if total_frames <= 0:
        raise ValueError(f"total_frames must be > 0, got {total_frames}")

    ordered = sorted(segments, key=lambda s: (int(s["start_frame"]), int(s["end_frame"])))
    gaps: list[dict[str, int]] = []
    overlaps: list[dict[str, int]] = []

    if int(ordered[0]["start_frame"]) > 0:
        gaps.append({"start_frame": 0, "end_frame": int(ordered[0]["start_frame"])})

    prev_end = 0
    for seg in ordered:
        start_f = int(seg["start_frame"])
        end_f = int(seg["end_frame"])
        if start_f < 0 or end_f <= start_f or end_f > total_frames:
            raise ValueError(
                f"Invalid half-open frame range [{start_f}, {end_f}) for total_frames={total_frames} "
                f"in segment {seg.get('segment_id', '?')}"
            )
        for t_field in ("transition_in", "transition_out"):
            t_val = seg.get(t_field)
            if t_val not in VALID_TRANSITION_TYPES:
                raise ValueError(
                    f"Segment {seg.get('segment_id', '?')}: invalid {t_field}='{t_val}'. "
                    f"Allowed: {VALID_TRANSITION_TYPES}"
                )
        if start_f < prev_end:
            overlaps.append({"start_frame": start_f, "end_frame": prev_end})
        elif start_f > prev_end:
            gaps.append({"start_frame": prev_end, "end_frame": start_f})
        prev_end = end_f

    if prev_end < total_frames:
        gaps.append({"start_frame": prev_end, "end_frame": total_frames})

    if gaps or overlaps:
        raise ValueError(f"source_edit validation failed: gaps={gaps}, overlaps={overlaps}")

    return {
        "valid": True,
        "half_open_convention": "[start_frame, end_frame)",
        "zero_based": True,
        "segment_count": len(ordered),
        "total_frames": total_frames,
        "gaps": [],
        "overlaps": [],
    }


def plan_pilot_clone(
    *,
    source_video: Path,
    run_dir: Path,
    style_key: str = "clone_photoreal",
) -> dict[str, Any]:
    """Zero-spend `--plan-only` pilot planner: probe source, extract exact reference PNGs, build pilot manifest."""
    _validate_source_video_path(source_video)
    if not source_video.exists():
        raise FileNotFoundError(f"Source video not found: {source_video}")

    run_dir.mkdir(parents=True, exist_ok=True)
    probe = probe_video_exact(source_video)
    fps_num = probe["fps_num"]
    fps_den = probe["fps_den"]
    total_frames = probe["total_frames"]
    timebase = probe["r_frame_rate"]
    style_desc = STYLE_WRAPPERS.get(style_key, STYLE_WRAPPERS["clone_photoreal"])

    # Build contiguous zero-based half-open [start_frame, end_frame) source_edit partitioning [0, total_frames)
    pilot_windows: list[tuple[int, int, dict[str, Any]]] = []
    for spec in PILOT_SHOT_SPECS:
        sf = _sec_to_frame(spec["start_sec"], fps_num, fps_den, total_frames)
        ef = _sec_to_frame(spec["end_sec"], fps_num, fps_den, total_frames)
        if ef <= sf:
            raise ValueError(f"Pilot {spec['test_id']} produced empty frame range [{sf}, {ef})")
        pilot_windows.append((sf, ef, spec))

    segments: list[dict[str, Any]] = []
    cursor = 0
    seg_idx = 1
    pilot_segment_map: dict[str, dict[str, Any]] = {}

    for sf, ef, spec in pilot_windows:
        if sf > cursor:
            segments.append(
                {
                    "segment_id": f"seg_{seg_idx:03d}",
                    "role": "non_pilot_context",
                    "pilot_test_id": None,
                    "start_frame": cursor,
                    "end_frame": sf,
                    "frame_count": sf - cursor,
                    "start_sec": _frame_to_sec(cursor, fps_num, fps_den),
                    "end_sec": _frame_to_sec(sf, fps_num, fps_den),
                    "transition_in": "hard_cut",
                    "transition_out": spec["transition_in"],
                }
            )
            seg_idx += 1

        pilot_seg = {
            "segment_id": f"seg_{seg_idx:03d}",
            "role": "pilot_target",
            "pilot_test_id": spec["test_id"],
            "label": spec["label"],
            "start_frame": sf,
            "end_frame": ef,
            "frame_count": ef - sf,
            "start_sec": _frame_to_sec(sf, fps_num, fps_den),
            "end_sec": _frame_to_sec(ef, fps_num, fps_den),
            "transition_in": spec["transition_in"],
            "transition_out": spec["transition_out"],
        }
        segments.append(pilot_seg)
        pilot_segment_map[spec["test_id"]] = pilot_seg
        seg_idx += 1
        cursor = ef

    if cursor < total_frames:
        segments.append(
            {
                "segment_id": f"seg_{seg_idx:03d}",
                "role": "non_pilot_context",
                "pilot_test_id": None,
                "start_frame": cursor,
                "end_frame": total_frames,
                "frame_count": total_frames - cursor,
                "start_sec": _frame_to_sec(cursor, fps_num, fps_den),
                "end_sec": _frame_to_sec(total_frames, fps_num, fps_den),
                "transition_in": "hard_cut",
                "transition_out": "hard_cut",
            }
        )

    source_edit_validation = validate_source_edit(segments, total_frames)

    # Extract exact reference PNGs and build generation_plan
    refs_dir = run_dir / "pilot_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    takes: list[dict[str, Any]] = []
    total_veo_sec = 0
    total_veo_cost = 0.0
    total_still_cost = 0.0

    for spec in PILOT_SHOT_SPECS:
        tid = spec["test_id"]
        pseg = pilot_segment_map[tid]
        sf = pseg["start_frame"]
        ef = pseg["end_frame"]  # half-open: last included frame is ef - 1
        last_included = ef - 1
        mid_frame = sf + (ef - sf) // 2

        t_dir = refs_dir / tid
        t_dir.mkdir(parents=True, exist_ok=True)

        start_png = t_dir / f"{tid}_start_f{sf:06d}.png"
        mid_png = t_dir / f"{tid}_mid_f{mid_frame:06d}.png"
        end_png = t_dir / f"{tid}_end_f{last_included:06d}.png"
        strip_png = t_dir / f"{tid}_strip.png"

        if not start_png.exists():
            _extract_frame_by_index(source_video, sf, start_png)
        if not mid_png.exists():
            _extract_frame_by_index(source_video, mid_frame, mid_png)
        if not end_png.exists():
            _extract_frame_by_index(source_video, last_included, end_png)

        # Build 5-frame chronological strip from exact frame indices
        strip_indices = [
            min(last_included, sf + int(round((ef - 1 - sf) * frac)))
            for frac in (0.0, 0.25, 0.50, 0.75, 1.0)
        ]
        if not strip_png.exists():
            strip_imgs: list[Image.Image] = []
            for s_idx, f_idx in enumerate(strip_indices):
                tmp_fp = t_dir / f"_strip_{s_idx}_f{f_idx:06d}.png"
                _extract_frame_by_index(source_video, f_idx, tmp_fp)
                with Image.open(tmp_fp) as im:
                    strip_imgs.append(im.convert("RGB"))
            w0, h0 = strip_imgs[0].size
            strip_canvas = Image.new("RGB", (w0 * len(strip_imgs), h0))
            for i_im, im in enumerate(strip_imgs):
                strip_canvas.paste(im, (i_im * w0, 0))
            strip_canvas.save(strip_png)

        retained_dur = round(pseg["end_sec"] - pseg["start_sec"], 3)
        target_edit_dur = retained_dur
        retime_ratio = round(retained_dur / max(target_edit_dur, 0.001), 4)
        if not (RETIME_CAP_MIN <= retime_ratio <= RETIME_CAP_MAX):
            raise ValueError(
                f"Take {tid}: retime_ratio {retime_ratio} outside cap [{RETIME_CAP_MIN}, {RETIME_CAP_MAX}]"
            )

        veo_dur = int(spec["veo_duration_sec"])
        if veo_dur not in (4, 6, 8):
            raise ValueError(f"Take {tid}: veo_duration_sec must be 4, 6, or 8, got {veo_dur}")
        veo_cost = round(veo_dur * VEO_COST_PER_SEC_USD, 4)
        still_count = 2 if spec["use_end_frame"] else 1
        still_cost = round(still_count * NANO_BANANA_3_1K_COST_USD, 4)

        total_veo_sec += veo_dur
        total_veo_cost = round(total_veo_cost + veo_cost, 4)
        total_still_cost = round(total_still_cost + still_cost, 4)

        ref_frames = [
            {
                "role": "start_ref",
                "path": str(start_png),
                "source_frame_index": sf,
                "timestamp_sec": _frame_to_sec(sf, fps_num, fps_den),
                "remove_burned_in_captions": True,
            },
            {
                "role": "mid_ref",
                "path": str(mid_png),
                "source_frame_index": mid_frame,
                "timestamp_sec": _frame_to_sec(mid_frame, fps_num, fps_den),
                "remove_burned_in_captions": True,
            },
            {
                "role": "end_ref",
                "path": str(end_png),
                "source_frame_index": last_included,
                "timestamp_sec": _frame_to_sec(last_included, fps_num, fps_den),
                "remove_burned_in_captions": True,
            },
            {
                "role": "5frame_strip",
                "path": str(strip_png),
                "source_frame_indices": strip_indices,
                "remove_burned_in_captions": True,
            },
        ]

        takes.append(
            {
                "test_id": tid,
                "label": spec["label"],
                "source_segment_id": pseg["segment_id"],
                "ref_window_sec": [spec["start_sec"], spec["end_sec"]],
                "retained_frame_range": [sf, ef],
                "retained_source_dur_sec": retained_dur,
                "target_edit_dur_sec": target_edit_dur,
                "retime_ratio": retime_ratio,
                "retime_cap": [RETIME_CAP_MIN, RETIME_CAP_MAX],
                "retime_within_cap": True,
                "use_end_frame": bool(spec["use_end_frame"]),
                "trim_policy": "trim_tail_to_target_edit_dur",
                "reference_frames": ref_frames,
                "editable_prompts": {
                    "style_wrapper": style_desc,
                    "start_frame_edit_prompt": spec["start_frame_edit_prompt"],
                    "end_frame_edit_prompt": "" if not spec["use_end_frame"] else spec.get("end_frame_edit_prompt", ""),
                    "camera_motion": spec["camera_motion"],
                    "action_prompt": spec["action_prompt"],
                    "negative_constraints": "no burned-in captions, no subtitles, no text overlays, no watermarks",
                },
                "nano_banana_payload": {
                    "provider": "vertex_ai",
                    "endpoint": "global",
                    "model": "gemini-nano-banana-3",
                    "output_resolution": "1K",
                    "remove_burned_in_captions": True,
                },
                "veo_payload": {
                    "provider": "vertex_ai",
                    "endpoint": "us-central1",
                    "model": "veo-3.1-fast-generate-001",
                    "parameters": {
                        "resolution": "720p",
                        "aspectRatio": "9:16",
                        "durationSeconds": veo_dur,
                        "generateAudio": False,
                    },
                },
                "qa_criteria": {
                    "five_frame_strip_check": True,
                    "dense_action_check": True,
                    "action_cue_tolerance_sec": 0.3,
                },
                "cost_estimate_usd": {
                    "nano_banana_stills_count": still_count,
                    "nano_banana_1k_output_usd": still_cost,
                    "nano_banana_input_note": "plus image input token charges at execution time",
                    "veo_duration_sec": veo_dur,
                    "veo_usd": veo_cost,
                    "take_total_est_usd": round(still_cost + veo_cost, 4),
                },
            }
        )

    total_est_usd = round(total_veo_cost + total_still_cost, 4)
    if total_est_usd > CLONE_MAX_COST_CAP_USD:
        raise ValueError(f"Pilot estimated cost ${total_est_usd:.4f} exceeds ${CLONE_MAX_COST_CAP_USD:.2f} cap")

    manifest: dict[str, Any] = {
        "manifest_version": "pilot_v1",
        "plan_only": True,
        "paid_calls_executed": 0,
        "routing_policy": {
            "clone_provider": "vertex_ai_only",
            "disallowed_providers": ["fal", "kling", "h3_max", "ltx"],
            "image_model": "gemini-nano-banana-3",
            "image_endpoint": "global",
            "video_model": "veo-3.1-fast-generate-001",
            "video_endpoint": "us-central1",
        },
        "source_video": {
            "path": str(source_video),
            "width": probe["width"],
            "height": probe["height"],
            "aspect_ratio": probe["aspect_ratio"],
            "timebase": timebase,
            "fps_num": fps_num,
            "fps_den": fps_den,
            "fps": probe["fps"],
            "total_frames": total_frames,
            "duration_sec": probe["duration_sec"],
        },
        "source_edit": {
            "timebase": timebase,
            "validation": source_edit_validation,
            "segments": segments,
        },
        "generation_plan": {
            "pilot_scope": ["T3", "T5", "T8"],
            "retime_cap": [RETIME_CAP_MIN, RETIME_CAP_MAX],
            "qa_criteria": {
                "five_frame_strip_check": True,
                "dense_action_check": True,
                "action_cue_tolerance_sec": 0.3,
            },
            "takes": takes,
            "cost_summary_usd": {
                "total_veo_duration_sec": total_veo_sec,
                "veo_rate_per_sec_usd": VEO_COST_PER_SEC_USD,
                "veo_subtotal_usd": total_veo_cost,
                "nano_banana_3_1k_per_still_usd": NANO_BANANA_3_1K_COST_USD,
                "nano_banana_stills_subtotal_usd": total_still_cost,
                "nano_banana_input_note": "plus image input charges",
                "total_est_usd": total_est_usd,
                "cap_usd": CLONE_MAX_COST_CAP_USD,
            },
        },
    }

    manifest_path = run_dir / "pilot_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def pilot_manifest_to_run_manifest(
    pilot_manifest: dict[str, Any],
    *,
    run_dir: Path,
    style_key: str = "clone_photoreal",
) -> dict[str, Any]:
    """Convert a reviewed pilot_manifest.json into a 3-shot execution manifest (T3, T5, T8 only)."""
    src_info = pilot_manifest["source_video"]
    source_video = Path(src_info["path"])
    _validate_source_video_path(source_video)

    takes = pilot_manifest.get("generation_plan", {}).get("takes", [])
    if not takes:
        raise ValueError("pilot_manifest has no generation_plan.takes to execute")

    audio_path: Path | None = None
    if source_video.exists() and _has_audio_stream(source_video):
        audio_path = run_dir / "source_audio.wav"
        if not audio_path.exists():
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(source_video), "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(audio_path)],
                capture_output=True,
                check=True,
            )

    shots: list[dict[str, Any]] = []
    for idx, take in enumerate(takes, start=1):
        refs = {r["role"]: r for r in take.get("reference_frames", [])}
        prompts = take.get("editable_prompts", {})
        veo_params = take.get("veo_payload", {}).get("parameters", {})
        shots.append(
            {
                "id": idx,
                "test_id": take["test_id"],
                "label": take["label"],
                "start_sec": float(take["ref_window_sec"][0]),
                "end_sec": float(take["ref_window_sec"][1]),
                "start_frame": int(take["retained_frame_range"][0]),
                "end_frame": int(take["retained_frame_range"][1]),
                "duration_sec": float(take["target_edit_dur_sec"]),
                "veo_duration_sec": int(veo_params.get("durationSeconds", 4)),
                "veo_aspect_ratio": str(veo_params.get("aspectRatio", "9:16")),
                "orig_start": refs["start_ref"]["path"],
                "orig_mid": refs["mid_ref"]["path"],
                "orig_end": refs["end_ref"]["path"],
                "orig_strip": refs["5frame_strip"]["path"],
                "analysis": {
                    "has_main_character": False,
                    "use_end_frame": bool(take.get("use_end_frame", False)),
                    "camera_motion": prompts.get("camera_motion", ""),
                    "action_prompt": prompts.get("action_prompt", ""),
                    "start_frame_edit_prompt": prompts.get("start_frame_edit_prompt", ""),
                    "end_frame_edit_prompt": prompts.get("end_frame_edit_prompt", ""),
                },
            }
        )

    style_desc = STYLE_WRAPPERS.get(style_key, STYLE_WRAPPERS["clone_photoreal"])
    run_manifest: dict[str, Any] = {
        "is_pilot": True,
        "source_video": str(source_video),
        "width": int(src_info["width"]),
        "height": int(src_info["height"]),
        "fps": float(src_info["fps"]),
        "timebase": src_info["timebase"],
        "total_frames": int(src_info["total_frames"]),
        "duration_sec": float(src_info["duration_sec"]),
        "aspect_ratio": str(src_info.get("aspect_ratio", "9:16")),
        "audio_path": str(audio_path) if audio_path else None,
        "style_desc": style_desc,
        "world_bible": {
            "main_subject": "Storm chasers, plastic bottle vortex prop, and severe tornado weather environments",
            "environment": "Great Plains storm exterior, indoor demonstration set, and storm shelter transition",
            "best_anchor_shot_id": 1,
        },
        "source_edit": pilot_manifest.get("source_edit"),
        "shots": shots,
    }
    (run_dir / "clone_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    return run_manifest


def detect_shot_boundaries(
    video_path: Path,
    duration_sec: float,
    scene_threshold: float = 0.30,
    min_shot_sec: float = 4.0,
    max_shot_sec: float = 8.0,
) -> list[tuple[float, float]]:
    """Detect scene cuts via FFmpeg and normalize shot durations to [min_shot_sec, max_shot_sec]."""
    _validate_source_video_path(video_path)
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"select='gt(scene,{scene_threshold:.2f})',showinfo",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    cuts = [0.0]
    for match in _SCENE_PTS_RE.finditer(proc.stderr):
        t = float(match.group(1))
        if 0.3 < t < duration_sec - 0.3:
            cuts.append(t)
    cuts.append(duration_sec)
    cuts = sorted(set(round(c, 3) for c in cuts))

    # Merge tiny shots below min_shot_sec
    merged: list[float] = [cuts[0]]
    for t in cuts[1:-1]:
        if t - merged[-1] >= min_shot_sec:
            merged.append(t)
    if duration_sec - merged[-1] < min_shot_sec and len(merged) > 1:
        merged[-1] = duration_sec
    else:
        merged.append(duration_sec)

    # Split shots longer than max_shot_sec so Veo's 8s ceiling is respected
    shots: list[tuple[float, float]] = []
    for a, b in zip(merged[:-1], merged[1:]):
        span = b - a
        if span <= max_shot_sec:
            shots.append((round(a, 3), round(b, 3)))
        else:
            n_parts = int(span // max_shot_sec) + 1
            step = span / n_parts
            for i in range(n_parts):
                s_a = round(a + i * step, 3)
                s_b = round(b if i == n_parts - 1 else a + (i + 1) * step, 3)
                shots.append((s_a, s_b))
    return shots


def ingest_and_segment_video(
    *,
    source_video: Path,
    run_dir: Path,
    scene_threshold: float = 0.30,
) -> dict[str, Any]:
    """Probe source video, extract audio, detect shots, and extract start/mid/end/5-frame strips."""
    _validate_source_video_path(source_video)
    info = probe_video_exact(source_video)
    width, height = info["width"], info["height"]
    fps = float(info["fps"])
    fps_num, fps_den = info["fps_num"], info["fps_den"]
    total_frames = info["total_frames"]
    duration_sec = info["duration_sec"]
    aspect_ratio = info["aspect_ratio"]

    shots_dir = run_dir / "source_shots"
    shots_dir.mkdir(parents=True, exist_ok=True)

    audio_path: Path | None = None
    if _has_audio_stream(source_video):
        audio_path = run_dir / "source_audio.wav"
        if not audio_path.exists():
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(source_video), "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(audio_path)],
                capture_output=True,
                check=True,
            )

    boundaries = detect_shot_boundaries(source_video, duration_sec, scene_threshold=scene_threshold)
    shots: list[dict[str, Any]] = []
    source_edit_segments: list[dict[str, Any]] = []
    prev_end_frame = 0
    for idx, (start_sec, end_sec) in enumerate(boundaries, start=1):
        sf = prev_end_frame
        remaining = len(boundaries) - idx
        ef = total_frames if idx == len(boundaries) else min(total_frames - remaining, max(sf + 1, _sec_to_frame(end_sec, fps_num, fps_den, total_frames)))
        prev_end_frame = ef
        dur = round(max(0.2, end_sec - start_sec), 3)
        s_dir = shots_dir / f"shot_{idx:03d}"
        s_dir.mkdir(parents=True, exist_ok=True)

        orig_start = s_dir / "orig_start.png"
        orig_mid = s_dir / "orig_mid.png"
        orig_end = s_dir / "orig_end.png"
        orig_strip = s_dir / "orig_strip.png"

        if not orig_start.exists():
            _extract_frame_by_index(source_video, sf, orig_start)
        if not orig_mid.exists():
            _extract_frame_by_index(source_video, sf + (ef - sf) // 2, orig_mid)
        if not orig_end.exists():
            _extract_frame_by_index(source_video, max(sf, ef - 1), orig_end)
        if not orig_strip.exists():
            _extract_shot_strip(source_video, start_sec, end_sec, orig_strip)

        shots.append(
            {
                "id": idx,
                "start_sec": _frame_to_sec(sf, fps_num, fps_den),
                "end_sec": _frame_to_sec(ef, fps_num, fps_den),
                "start_frame": sf,
                "end_frame": ef,
                "duration_sec": dur,
                "orig_start": str(orig_start),
                "orig_mid": str(orig_mid),
                "orig_end": str(orig_end),
                "orig_strip": str(orig_strip),
            }
        )
        source_edit_segments.append(
            {
                "segment_id": f"seg_{idx:03d}",
                "shot_id": idx,
                "start_frame": sf,
                "end_frame": ef,
                "frame_count": ef - sf,
                "start_sec": _frame_to_sec(sf, fps_num, fps_den),
                "end_sec": _frame_to_sec(ef, fps_num, fps_den),
                "transition_in": "hard_cut",
                "transition_out": "hard_cut",
            }
        )

    source_edit_validation = validate_source_edit(source_edit_segments, total_frames)
    manifest = {
        "source_video": str(source_video),
        "width": width,
        "height": height,
        "fps": fps,
        "timebase": info["r_frame_rate"],
        "total_frames": total_frames,
        "duration_sec": duration_sec,
        "aspect_ratio": aspect_ratio,
        "audio_path": str(audio_path) if audio_path else None,
        "source_edit": {
            "timebase": info["r_frame_rate"],
            "validation": source_edit_validation,
            "segments": source_edit_segments,
        },
        "shots": shots,
    }
    (run_dir / "clone_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _extract_shot_strip(video_path: Path, start_sec: float, end_sec: float, out_strip: Path) -> Path:
    dur = max(0.2, end_sec - start_sec)
    frames: list[Image.Image] = []
    tmp_dir = out_strip.parent / "_tmp_strip"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for i in range(5):
        t = start_sec + dur * (0.05 + 0.22 * i)
        fp = tmp_dir / f"f{i}.png"
        _extract_frame(video_path, min(t, end_sec), fp)
        with Image.open(fp) as im:
            frames.append(im.convert("RGB"))
    w, h = frames[0].size
    strip = Image.new("RGB", (w * 5, h))
    for i, im in enumerate(frames):
        strip.paste(im, (i * w, 0))
    strip.save(out_strip)
    return out_strip


def analyze_shots_with_gemini(
    *,
    manifest: dict[str, Any],
    style_key: str,
    gemini: GeminiFlashClient,
    run_dir: Path,
) -> dict[str, Any]:
    """Extract canonical World Bible and per-shot Nano Banana + Veo prompts using Gemini Vision."""
    shots = manifest["shots"]
    style_desc = STYLE_WRAPPERS.get(style_key, STYLE_WRAPPERS["clone_photoreal"])

    # 1. Global World Bible from up to 6 representative mid-frames
    step = max(1, len(shots) // 6)
    sample_shots = shots[::step][:6]
    sample_imgs = [Path(s["orig_mid"]) for s in sample_shots]
    sample_ids = [s["id"] for s in sample_shots]

    world_bible = gemini.generate_json(
        step_key="clone_world_bible",
        stage="Clone Stage 2a: Global World & Identity Bible",
        prompt=(
            f"You are analyzing {len(sample_imgs)} key frames (from shots {sample_ids}) of a source video "
            "to clone it into a higher-fidelity visual style.\n"
            f"Target visual style: {style_desc}\n\n"
            "Identify the recurring main character(s), their exact clothing/hair/colors, recurring props, "
            "environment/architecture, and which shot ID from the list has the clearest front/3-quarter view "
            "of the main character to use as a canonical identity anchor.\n"
            "Return JSON ONLY:\n"
            "{\n"
            '  "main_subject": "detailed physical & outfit description",\n'
            '  "recurring_props": "comma-separated key props & colors",\n'
            '  "environment": "setting, buildings, sky, weather",\n'
            f'  "best_anchor_shot_id": {sample_ids[0]}\n'
            "}"
        ),
        image_paths=sample_imgs,
        temperature=0.1,
    )
    manifest["world_bible"] = world_bible
    manifest["style_desc"] = style_desc

    # 2. Per-shot strip analysis
    for shot in shots:
        sid = shot["id"]
        analysis = gemini.generate_json(
            step_key=f"clone_shot_{sid:03d}_analysis",
            stage="Clone Stage 2b: Shot Motion & Keyframe Analysis",
            prompt=(
                f"Analyze this 5-frame chronological storyboard strip of Shot {sid} ({shot['duration_sec']}s).\n"
                f"World Bible: {json.dumps(world_bible)}\n"
                f"Target Visual Style: {style_desc}\n\n"
                "We will re-render the start frame (and optionally end frame) with Nano Banana, then animate with Veo.\n"
                "Rules:\n"
                "- Set use_end_frame=true ONLY if the shot is a continuous camera/object motion from frame 1 to frame 5 "
                "without an abrupt cut or teleportation.\n"
                "- start_frame_edit_prompt and end_frame_edit_prompt must instruct Nano Banana to preserve the EXACT "
                "composition, camera angle, pose, and object placement of the source frame while upgrading to the Target Visual Style.\n"
                "- action_prompt must describe exact physics, subject motion, debris/effects, and camera motion for Veo.\n\n"
                "Return JSON ONLY:\n"
                "{\n"
                '  "has_main_character": true,\n'
                '  "use_end_frame": true,\n'
                '  "camera_motion": "...",\n'
                '  "action_prompt": "...",\n'
                '  "start_frame_edit_prompt": "...",\n'
                '  "end_frame_edit_prompt": "..."\n'
                "}"
            ),
            image_paths=[Path(shot["orig_strip"])],
            temperature=0.2,
        )
        shot["analysis"] = analysis

    (run_dir / "clone_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _render_nano_banana_frame(
    *,
    step_key: str,
    stage: str,
    prompt: str,
    image_paths: list[Path],
    out_path: Path,
    aspect_ratio: str,
    backend: str,
    settings: Settings,
    gemini: GeminiFlashClient,
    vertex_client: Any = None,
) -> Path:
    if backend != "vertex":
        raise ValueError(
            f"Clone Mode routes ONLY through Vertex AI (got backend='{backend}'). "
            "fal, Kling, H3 Max, and LTX are disabled for Clone Mode."
        )
    if vertex_client is None:
        raise RuntimeError("vertex backend selected but VertexClient is not initialized")
    return vertex_client.generate_image(
        step_key=step_key,
        stage=stage,
        prompt=prompt,
        out_path=out_path,
        image_paths=image_paths,
        aspect_ratio=aspect_ratio,
    )


def generate_clone_keyframes(
    *,
    manifest: dict[str, Any],
    backend: str,
    settings: Settings,
    gemini: GeminiFlashClient,
    run_dir: Path,
    vertex_client: Any = None,
) -> dict[str, Any]:
    """Generate canonical character anchor + Nano Banana start/end frames with layout QA."""
    kf_dir = run_dir / "clone_keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    aspect_ratio = manifest["aspect_ratio"]
    style_desc = manifest["style_desc"]
    world_bible = manifest["world_bible"]
    shots = manifest["shots"]

    # 1. Canonical Character Anchor (only when at least one shot needs character identity consistency)
    needs_anchor = any(bool(s.get("analysis", {}).get("has_main_character", True)) for s in shots)
    char_anchor_path = kf_dir / "character_anchor.png"
    if needs_anchor:
        anchor_sid = int(world_bible.get("best_anchor_shot_id", 1))
        anchor_src = next((Path(s["orig_start"]) for s in shots if s["id"] == anchor_sid), Path(shots[0]["orig_start"]))
        if not char_anchor_path.exists():
            _render_nano_banana_frame(
                step_key="clone_character_anchor",
                stage="Clone Stage 3a: Canonical Character Anchor (Nano Banana 3)",
                prompt=(
                    f"Re-render Image 1 in {style_desc}. "
                    f"Preserve the exact character identity, face, hair, and outfit ({world_bible.get('main_subject', '')}), "
                    "and exact pose/framing. High detail, consistent lighting, no text."
                ),
                image_paths=[anchor_src],
                out_path=char_anchor_path,
                aspect_ratio=aspect_ratio,
                backend=backend,
                settings=settings,
                gemini=gemini,
                vertex_client=vertex_client,
            )
        manifest["character_anchor_path"] = str(char_anchor_path)
    else:
        manifest["character_anchor_path"] = None

    # 2. Per-shot Start & Optional End Frames
    for shot in shots:
        sid = shot["id"]
        ana = shot["analysis"]
        has_char = bool(ana.get("has_main_character", True))
        use_end = bool(ana.get("use_end_frame", False))
        if use_end:
            dur = float(shot["duration_sec"])
            veo_dur = min((4, 6, 8), key=lambda d: abs(d - dur))
            ratio = veo_dur / max(dur, 0.1)
            if not (0.90 <= ratio <= 1.10):
                use_end = False
                ana["use_end_frame"] = False

        refs_start = [Path(shot["orig_start"])] + ([char_anchor_path] if has_char else [])
        identity_clause = (
            "Image 2 is the canonical character identity anchor: preserve that exact person's face, hair, and outfit. "
            if has_char else ""
        )
        start_prompt = (
            f"Re-render Image 1 in {style_desc}. {identity_clause}"
            "Strictly preserve Image 1's exact camera angle, spatial layout, character pose, and object positions. "
            + str(ana.get("start_frame_edit_prompt", ""))
        )

        clone_start = kf_dir / f"shot_{sid:03d}_start.png"
        if not clone_start.exists():
            _render_nano_banana_frame(
                step_key=f"clone_shot_{sid:03d}_start",
                stage="Clone Stage 3b: Start Keyframe (Nano Banana)",
                prompt=start_prompt,
                image_paths=refs_start,
                out_path=clone_start,
                aspect_ratio=aspect_ratio,
                backend=backend,
                settings=settings,
                gemini=gemini,
                vertex_client=vertex_client,
            )

        # Layout & Identity QA
        qa = gemini.generate_json(
            step_key=f"clone_shot_{sid:03d}_kf_qa",
            stage="Clone Stage 3c: Keyframe Layout & Identity QA",
            prompt=(
                "Compare Image 1 (original 3D frame) and Image 2 (cloned re-rendered frame). "
                "Verify: (1) camera angle, character pose, and major object positions match Image 1, "
                "(2) clean rendering with no distorted limbs or unintended text. "
                'Return JSON ONLY: {"pass": true|false, "reason": "..."}'
            ),
            image_paths=[Path(shot["orig_start"]), clone_start],
            temperature=0.1,
        )
        if not qa.get("pass", True):
            retry_start = kf_dir / f"shot_{sid:03d}_start_retry.png"
            _render_nano_banana_frame(
                step_key=f"clone_shot_{sid:03d}_start_retry",
                stage="Clone Stage 3b: Start Keyframe Retry (Nano Banana)",
                prompt=start_prompt + f" FIX PREVIOUS ISSUE: {qa.get('reason', '')}",
                image_paths=refs_start,
                out_path=retry_start,
                aspect_ratio=aspect_ratio,
                backend=backend,
                settings=settings,
                gemini=gemini,
                vertex_client=vertex_client,
            )
            clone_start = retry_start
        shot["clone_start"] = str(clone_start)

        if use_end:
            refs_end = [Path(shot["orig_end"])] + ([char_anchor_path] if has_char else [])
            end_prompt = (
                f"Re-render Image 1 in {style_desc}. {identity_clause}"
                "Strictly preserve Image 1's exact camera angle, spatial layout, and object positions. "
                + str(ana.get("end_frame_edit_prompt", ""))
            )
            clone_end = kf_dir / f"shot_{sid:03d}_end.png"
            if not clone_end.exists():
                _render_nano_banana_frame(
                    step_key=f"clone_shot_{sid:03d}_end",
                    stage="Clone Stage 3d: End Keyframe (Nano Banana)",
                    prompt=end_prompt,
                    image_paths=refs_end,
                    out_path=clone_end,
                    aspect_ratio=aspect_ratio,
                    backend=backend,
                    settings=settings,
                    gemini=gemini,
                    vertex_client=vertex_client,
                )
            shot["clone_end"] = str(clone_end)
        else:
            shot["clone_end"] = None

    (run_dir / "clone_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def generate_clone_videos(
    *,
    manifest: dict[str, Any],
    backend: str,
    settings: Settings,
    gemini: GeminiFlashClient,
    veo: VeoClient | None,
    run_dir: Path,
) -> dict[str, Any]:
    """Generate per-shot video clips via Vertex AI Veo (First+Last Frame or I2V) + 5-frame comparison QA."""
    if backend != "vertex":
        raise ValueError(
            f"Clone Mode routes ONLY through Vertex AI (got backend='{backend}'). "
            "fal, Kling, H3 Max, and LTX are disabled for Clone Mode."
        )
    vid_dir = run_dir / "clone_videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    aspect_ratio = manifest["aspect_ratio"]

    for shot in manifest["shots"]:
        sid = shot["id"]
        dur = float(shot["duration_sec"])
        veo_req_dur = float(shot.get("veo_duration_sec") or dur)
        shot_aspect = str(shot.get("veo_aspect_ratio") or aspect_ratio)
        ana = shot["analysis"]
        start_img = Path(shot["clone_start"])
        end_img = Path(shot["clone_end"]) if shot.get("clone_end") else None
        prompt = (
            f"{ana.get('action_prompt', '')} "
            f"Camera: {ana.get('camera_motion', 'match reference')}. "
            f"Style: {manifest['style_desc']}."
        ).strip()

        raw_mp4 = vid_dir / f"shot_{sid:03d}_raw.mp4"
        if not raw_mp4.exists():
            if veo is None:
                raise RuntimeError("vertex backend selected but VeoClient is not initialized")
            veo.generate_video(
                step_key=f"clone_shot_{sid:03d}_veo",
                stage="Clone Stage 4: Veo 3.1 Fast (Vertex AI us-central1)",
                prompt=prompt,
                start_image_path=start_img,
                end_image_path=end_img,
                out_path=raw_mp4,
                aspect_ratio=shot_aspect,
                duration_sec=veo_req_dur,
            )

        shot["raw_video_path"] = str(raw_mp4)
        probed = probe_video(raw_mp4)
        shot["probed_video"] = probed

        clone_strip = vid_dir / f"shot_{sid:03d}_strip.png"
        extract_5_frame_filmstrip(raw_mp4, clone_strip, float(probed["duration_sec"]))
        qa = gemini.generate_json(
            step_key=f"clone_shot_{sid:03d}_vid_qa",
            stage="Clone Stage 4b: 5-Frame Clone Comparison QA",
            prompt=(
                "Image 1 is the 5-frame strip of the ORIGINAL video shot. "
                "Image 2 is the 5-frame strip of the AI CLONED Veo shot. "
                "Check if Image 2 follows the same action trajectory, framing, and has clean motion without severe glitches. "
                'Return JSON ONLY: {"pass": true|false, "reason": "..."}'
            ),
            image_paths=[Path(shot["orig_strip"]), clone_strip],
            temperature=0.1,
        )
        shot["video_qa"] = qa

    (run_dir / "clone_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def assemble_cloned_video(
    *,
    manifest: dict[str, Any],
    run_dir: Path,
    side_by_side: bool = False,
    keep_audio: bool = True,
) -> dict[str, Any]:
    """Retime/normalize each Veo shot to exact original shot duration, concat, and mux audio."""
    w, h = manifest["width"], manifest["height"]
    fps = int(round(manifest["fps"])) or 30
    norm_dir = run_dir / "clone_normalized"
    norm_dir.mkdir(parents=True, exist_ok=True)

    concat_list = norm_dir / "concat.txt"
    lines: list[str] = []

    for shot in manifest["shots"]:
        sid = shot["id"]
        target_dur = float(shot["duration_sec"])
        raw_mp4 = Path(shot["raw_video_path"])
        raw_dur = float(shot["probed_video"]["duration_sec"]) or target_dur
        use_end = bool(shot.get("clone_end"))

        norm_mp4 = norm_dir / f"shot_{sid:03d}.mp4"
        if use_end:
            pts_factor = max(0.90, min(1.10, target_dur / max(raw_dur, 0.1)))
            vf = (
                f"setpts={pts_factor:.6f}*PTS,"
                f"scale={w}:{h}:force_original_aspect_ratio=increase,"
                f"crop={w}:{h},fps={fps},format=yuv420p"
            )
        else:
            vf = (
                f"scale={w}:{h}:force_original_aspect_ratio=increase,"
                f"crop={w}:{h},fps={fps},format=yuv420p"
            )
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_mp4),
                "-vf", vf, "-an",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-t", f"{target_dur:.3f}",
                str(norm_mp4),
            ],
            capture_output=True,
            check=True,
        )
        lines.append(f"file '{norm_mp4.as_posix()}'")

    concat_list.write_text("\n".join(lines), encoding="utf-8")
    silent_mp4 = run_dir / "_cloned_silent.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(silent_mp4)],
        capture_output=True,
        check=True,
    )

    final_mp4 = run_dir / "cloned_output.mp4"
    audio_path = manifest.get("audio_path")
    if keep_audio and audio_path and Path(audio_path).exists():
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(silent_mp4), "-i", str(audio_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(final_mp4),
            ],
            capture_output=True,
            check=True,
        )
    else:
        silent_mp4.replace(final_mp4)

    out: dict[str, Any] = {"cloned_mp4": str(final_mp4)}

    if side_by_side:
        comp_mp4 = run_dir / "comparison_side_by_side.mp4"
        src = Path(manifest["source_video"])
        vf_comp = (
            f"[0:v]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
            "drawtext=text='ORIGINAL':x=(w-text_w)/2:y=28:fontsize=42:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=10[left];"
            f"[1:v]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
            "drawtext=text='AI CLONE':x=(w-text_w)/2:y=28:fontsize=42:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=10[right];"
            "[left][right]hstack=inputs=2[v]"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(src), "-i", str(final_mp4),
                "-filter_complex", vf_comp,
                "-map", "[v]", "-map", "1:a?",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-c:a", "aac", "-shortest",
                str(comp_mp4),
            ],
            capture_output=True,
            check=True,
        )
        out["comparison_mp4"] = str(comp_mp4)

    return out


def dry_run_clone_cost(manifest: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Print per-shot Vertex Nano Banana 3 + Veo 3.1 Fast cost estimate without spending on generation."""
    shots = manifest["shots"]
    needs_anchor = any(bool(s.get("analysis", {}).get("has_main_character", True)) for s in shots)
    still_unit = settings.cost_nano_banana_3_output + settings.cost_nano_banana_image_input
    kf_est = still_unit if needs_anchor else 0.0
    vid_est = 0.0
    print("\n=== DRY-RUN CLONE COST ESTIMATE (VERTEX AI ONLY) ===")
    for s in shots:
        sid = s.get("test_id") or f"{s['id']:2d}"
        dur = float(s["duration_sec"])
        use_end = bool(s.get("analysis", {}).get("use_end_frame", False))
        explicit_veo = s.get("veo_duration_sec")
        if explicit_veo is not None:
            veo_dur = int(explicit_veo)
        elif use_end:
            veo_dur = min((4, 6, 8), key=lambda d: abs(d - dur))
            ratio = veo_dur / max(dur, 0.1)
            if not (0.90 <= ratio <= 1.10):
                use_end = False
                veo_dur = snap_veo_duration(dur, settings.vertex_veo_model)
        else:
            veo_dur = snap_veo_duration(dur, settings.vertex_veo_model)
        n_kf = 2 if use_end else 1
        n_inputs = 2 if bool(s.get("analysis", {}).get("has_main_character", True)) else 1
        s_kf = round(n_kf * (settings.cost_nano_banana_3_output + n_inputs * settings.cost_nano_banana_image_input), 4)
        s_vid = round(veo_dur * settings.cost_veo_per_sec, 4)
        kf_est += s_kf
        vid_est += s_vid
        mode = "First+Last" if use_end else "Start-Only"
        print(f"Shot {str(sid):>3s} | {dur:4.2f}s -> Veo {veo_dur}s | {mode:10s} | kf=${s_kf:.4f} | veo=${s_vid:.4f}")

    total = round(kf_est + vid_est, 4)
    cap = settings.max_google_run_cost_usd
    print(f"NANO BANANA 3 SUBTOTAL : ${kf_est:.4f}")
    print(f"VEO 3.1 FAST SUBTOTAL  : ${vid_est:.4f}")
    print(f"ESTIMATED TOTAL        : ${total:.4f} (Google cap=${cap:.2f})\n")
    return {"kf_est_usd": round(kf_est, 4), "vid_est_usd": round(vid_est, 4), "total_est_usd": total}
