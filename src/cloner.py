"""Video Cloning Pipeline: Real Transition Analysis -> Pilot/Journey Planning -> Vertex Nano Banana 3 -> Veo 3.1 Fast -> QA & Assembly."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.config import STYLE_WRAPPERS, Settings
from src.ledger import CostLedger
from src.veo_client import VeoClient, choose_veo_duration_bucket, snap_veo_duration, validate_retime_ratio
from src.vertex_client import google_exposure_usd
from src.video_router import probe_video

_SCENE_PTS_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
_FRAME_HDR_RE = re.compile(r"frame:\s*(\d+)\s+pts:\s*\d+\s+pts_time:\s*([0-9]+(?:\.[0-9]+)?)")
_SCENE_SCORE_RE = re.compile(r"lavfi\.scene_score=([0-9]+(?:\.[0-9]+)?)")
_FORBIDDEN_REF_NAMES = ("manuoutput18mb.mp4",)

VALID_TRANSITION_TYPES = ("hard_cut", "dissolve", "wipe", "continuous_move")
RETIME_CAP_MIN = 0.90
RETIME_CAP_MAX = 1.10
VEO_COST_PER_SEC_USD = 0.08
NANO_BANANA_3_1K_COST_USD = 0.034
NANO_BANANA_IMAGE_INPUT_USD = 0.002
CLONE_MAX_COST_CAP_USD = 6.00
ACTION_CUE_TOLERANCE_SEC = 0.3
_RESTYLE_LOCK_CLAUSE = (
    "Restyle only — do NOT crop, zoom, pan, reframe, or alter camera perspective, focal length, or subject scale."
)
DEFAULT_CLONE_STYLE_KEY = "zackd_clone"
STYLE_TEST_KEYS = ("zackd_clone", "semi_realistic_cgi", "clone_photoreal")
_DEFAULT_ZACKD_STYLE_DESC = (
    "polished high-end 3D CGI render in the same visual family as the source frame: stylized rendered characters "
    "with smooth skin and fabric shading, clean game-engine-quality materials, dramatic overcast storm lighting, "
    "volumetric dust and cloud detail in the funnel; keep the source's character design, colors and layout; "
    "NO film grain, NO text, NO watermarks"
)
_VEO_3D_STYLE_SENTENCE = "Keep the same polished 3D CGI look as the start frame; do not turn photoreal."


def _resolve_style_desc(style_key: str) -> str:
    """Resolve style wrapper, always defaulting/falling back to zackd_clone (never clone_photoreal)."""
    if style_key in STYLE_WRAPPERS:
        return STYLE_WRAPPERS[style_key]
    return STYLE_WRAPPERS.get(DEFAULT_CLONE_STYLE_KEY, _DEFAULT_ZACKD_STYLE_DESC)


def _qa_passed(qa: Any) -> bool:
    """Fail-closed QA check: requires pass is True and style_pass is not False."""
    return isinstance(qa, dict) and (qa.get("pass") is True) and (qa.get("style_pass") is not False)


def _style_qa_clause(style_key: str) -> str:
    if style_key == "clone_photoreal":
        return "the frame matches the target visual style cleanly without artifacts"
    return "does the frame keep the source's 3D CGI look and avoid live-action photography?"


PILOT_WORLD_BIBLE: dict[str, Any] = {
    "main_subject": (
        "Man with a beard wearing a short-sleeve polo-style shirt with a small V-notch collar and horizontal "
        "tone-on-tone blue stripes (two shades of blue, no white stripes), blue jeans, and red-and-white sneakers"
    ),
    "recurring_props": "One small glass contour bottle with a plain red label and red cap (no brand text); red-covered dining table and wooden chairs",
    "environment": (
        "Green suburban lawn, orange wooden house, and white-and-black suburban houses under a dark tornado funnel sky "
        "with heavy swirling flying debris; wide asphalt street with crosswalk and funnel behind one bare tree; "
        "white house siding and wall edge opening into an open-topped blue dining room with a red-covered table and chairs"
    ),
    "anchor_source_test_id": "T3",
    "anchor_role": "original_derived_character_anchor",
}

PILOT_SHOT_SPECS: list[dict[str, Any]] = [
    {
        "test_id": "T3",
        "label": "tilt-up",
        "start_sec": 8.45,
        "end_sec": 10.40,
        "veo_duration_sec": 4,
        "has_main_character": True,
        "attach_character_anchor": False,
        "character_anchor_reason": (
            "Start frame already frames the lying man near-overhead before he exits upward; "
            "attaching a standing anchor is unnecessary and could conflict with the lying overhead pose."
        ),
        "new_subject_partway": False,
        "use_end_frame": False,
        "cinematography": {
            "camera_height": "elevated near-overhead (~3-4m above lawn)",
            "camera_angle": "steep downward (~70 deg) tilting smoothly upward to ~10 deg above horizon",
            "lens_feel": "wide-normal perspective (~28-35mm feel)",
            "framing": "starts tight-medium near-overhead on lying man on lawn, opens to wide suburban houses and tornado funnel with heavy flying debris",
            "subject_screen_position": "man lies face up with arms spread wide center-to-lower-center at 0.0s, slides down and exits bottom frame by ~1.2s",
            "body_pose": "man lying face up on the green lawn with arms spread wide",
            "facial_expression": "startled/tense, glancing upward",
            "motion_timeline": [
                "0.00-0.45s: near-overhead hold on bearded man lying face up with arms spread wide on green suburban lawn",
                "0.45-1.35s: camera rises and tilts up smoothly; man slides down and exits bottom edge of frame",
                "1.35-1.95s: suburban houses and massive dark rotating tornado funnel with heavy swirling flying debris fill the view",
            ],
        },
        "camera_motion": (
            "One continuous shot, no cuts: starts near overhead at steep downward angle (~70 deg) framing the lying man, "
            "immediately rises and tilts upward smoothly so he exits the bottom edge and houses + dark tornado funnel with heavy flying debris fill the frame."
        ),
        "action_prompt": (
            "One continuous shot, no cuts. Starts near overhead looking steeply down at the bearded man lying face up "
            "with arms spread wide on the green lawn (short-sleeve polo-style shirt with a small V-notch collar and horizontal "
            "tone-on-tone blue stripes [two shades of blue, no white stripes], blue jeans, red-and-white sneakers, startled "
            "upward glance, center-lower frame); immediately over 0.0-1.4s the camera rises and tilts upward smoothly so he "
            "slides down and leaves the bottom of frame, and suburban houses plus a dark rotating tornado funnel with heavy "
            "swirling flying debris fill the view."
        ),
        "start_frame_edit_prompt": (
            "Remove all burned-in captions, subtitles, emojis, and text overlays cleanly, reconstructing the underlying "
            "green lawn and scene. Preserve exact near-overhead camera angle, the bearded man lying face up with arms "
            "spread wide in his short-sleeve polo-style shirt with a small V-notch collar and horizontal tone-on-tone "
            "blue stripes (two shades of blue, no white stripes), and spatial composition. No brand text."
        ),
    },
    {
        "test_id": "T5",
        "label": "bottle",
        "start_sec": 15.62,
        "end_sec": 17.73,
        "veo_duration_sec": 4,
        "has_main_character": True,
        "attach_character_anchor": True,
        "character_anchor_reason": (
            "Man is to the right of the upright bottle mid-stride with arms out in front of an orange wooden house; "
            "attaching the original-derived character anchor solves face/tone-on-tone blue striped polo continuity with T3."
        ),
        "new_subject_partway": False,
        "use_end_frame": False,
        "cinematography": {
            "camera_height": "low ground-level (~0.3-0.5m) rising to follow the bottle across the lawn onto the street",
            "camera_angle": "low grass-level look rising across the lawn toward suburban houses and street (~0 to +10 deg)",
            "lens_feel": "medium-normal perspective (~40-50mm feel)",
            "framing": "low-angle medium close-up on small glass contour bottle in foreground center with man to the right in front of an orange wooden house and funnel + heavy debris at upper left",
            "subject_screen_position": (
                "small glass contour bottle with plain red label and red cap upright near center foreground; "
                "bearded man to the right of the bottle mid-stride with arms out in front of an orange wooden house; "
                "dark brown tornado funnel and heavy swirling flying debris at upper left"
            ),
            "body_pose": "man to the right of the bottle mid-stride with arms out",
            "facial_expression": "alarmed/urgent expression amid swirling storm wind",
            "motion_timeline": [
                "0.00-0.40s: one small glass contour bottle with plain red label and red cap (no brand text) stands upright near center on green lawn; man to the right mid-stride with arms out before an orange wooden house; funnel and heavy flying debris at upper left",
                "0.40-1.15s: starting low, camera rises and follows as the bottle tips top-right (neck/cap pointing upper-right) and tumbles clockwise off the lawn through heavy flying debris",
                "1.15-2.11s: camera tracks over the lawn onto the asphalt street by ~f530 as the bottle rotates clockwise through inverted cap-down to cap pointing bottom-left",
            ],
        },
        "camera_motion": (
            "One continuous shot, no cuts: starting low at grass level, camera rises and follows the small glass contour "
            "bottle as it tips top-right, tumbles clockwise through heavy flying debris across the lawn, and reaches the asphalt street by ~f530."
        ),
        "action_prompt": (
            "One continuous shot, no cuts. Low grass-level start: one small glass contour bottle with a plain red label "
            "and red cap (no brand text) stands upright near center foreground; to the right of the bottle, the bearded man "
            "in a short-sleeve polo-style shirt with a small V-notch collar and horizontal tone-on-tone blue stripes "
            "(two shades of blue, no white stripes), blue jeans, and red-and-white sneakers is mid-stride with arms out in "
            "front of an orange wooden house, with a dark tornado funnel and heavy flying debris at upper left. From ~0.4s "
            "the bottle tips top-right, lifts off the lawn, and tumbles clockwise (passing inverted cap-down to neck/cap "
            "pointing bottom-left) as the rising camera follows it over the lawn through heavy debris and reaches the asphalt "
            "street by ~f530. No brand text."
        ),
        "start_frame_edit_prompt": (
            "Preserve the one small glass contour bottle with a plain red label and red cap (no brand text) upright near "
            "center foreground, the bearded man to the right of the bottle mid-stride with arms out in his short-sleeve "
            "polo-style shirt with a small V-notch collar and horizontal tone-on-tone blue stripes (two shades of blue, "
            "no white stripes) in front of the orange wooden house, and the dark tornado funnel with heavy flying debris "
            "at upper left. Remove all burned-in captions, subtitles, emojis, and text overlays cleanly, reconstructing "
            "the underlying lawn and scene. Preserve exact low camera angle and spatial layout."
        ),
    },
    {
        "test_id": "T8",
        "label": "exterior-to-interior",
        "start_sec": 24.20,
        "end_sec": 25.90,
        "veo_duration_sec": 6,
        "has_main_character": True,
        "attach_character_anchor": False,
        "character_anchor_reason": (
            "Exterior start frame shows the wide street, bare tree, tornado funnel and heavy debris without the man "
            "(new_subject_partway=True, man runs toward camera inside the open-topped blue dining room from ~f741); "
            "do NOT attach character anchor to the exterior start frame—attach it only on the split View B / end-frame option."
        ),
        "new_subject_partway": True,
        "subject_entry_frame": 741,
        "subject_entry_note": (
            "Man runs toward the camera inside the open-topped blue dining room from about frame ~741; not visible in the exterior start frame."
        ),
        "use_end_frame": False,
        "cinematography": {
            "camera_height": "street/eye-level (~1.5m) rising high above the white house siding and wall edge",
            "camera_angle": "level exterior street view rising and tilting downward over the siding and wall edge into an open-topped blue dining room",
            "lens_feel": "wide perspective (~24-28mm feel)",
            "framing": "wide street with bare tree, tornado funnel and heavy flying debris sweeping above white siding and wall edge into an open-topped blue dining room with red-covered table and chairs",
            "subject_screen_position": (
                "0.0s: tornado funnel and heavy flying debris center-back behind one bare tree on wide street (no man); "
                "~f741: elevated view looks down into open-topped blue dining room as bearded man runs toward the camera past the red-covered table, chairs, and flying debris"
            ),
            "body_pose": "0.0s: no person in exterior frame; ~f741: man running toward the camera inside the open-topped dining room",
            "facial_expression": "urgent/alarmed expression as man runs toward the camera (~f741)",
            "motion_timeline": [
                "0.00-0.55s: wide street view with crosswalk, bare tree, tornado funnel and heavy flying debris",
                "0.55-1.05s: camera rises and sweeps past white house siding and over the wall edge through swirling debris",
                "1.05-1.70s: camera elevated above the siding and wall edge looks down into an open-topped blue dining room with a red table, chairs, and flying debris as the bearded man runs toward the camera from ~f741",
            ],
        },
        "camera_motion": (
            "One continuous shot, no cuts: wide street view with tornado funnel behind one bare tree and heavy flying debris "
            "rises and sweeps past white house siding and over the wall edge, ending elevated above the wall looking down "
            "into an open-topped blue dining room."
        ),
        "action_prompt": (
            "One continuous shot, no cuts. Wide street view with crosswalk, bare tree, and a dark tornado funnel with heavy "
            "flying debris rises and sweeps fast along white house siding and over the wall edge; elevated above the siding "
            "and wall edge, the camera looks down into an open-topped blue dining room with a red table, wooden chairs, and "
            "heavy flying debris as the bearded man in a short-sleeve polo-style shirt with a small V-notch collar and "
            "horizontal tone-on-tone blue stripes (two shades of blue, no white stripes), blue jeans, and red-and-white "
            "sneakers runs toward the camera from ~f741 with an urgent expression. No brand text."
        ),
        "start_frame_edit_prompt": (
            "Preserve the wide street, crosswalk, bare tree, white house siding edge, and tornado funnel with heavy flying "
            "debris. Remove all burned-in captions, subtitles, emojis, and text overlays cleanly, reconstructing the underlying "
            "street/house geometry. No brand text."
        ),
        "t8_split_and_end_frame_options": {
            "flag": "new_subject_partway",
            "subject_entry_frame": 741,
            "proposed_split": {
                "description": (
                    "Split T8 into two matched views joined in assembly if a single take fails continuity: "
                    "View A covers the exterior sweep (wide street, bare tree + funnel + heavy debris, rising over white siding and wall edge); "
                    "View B looks down from above the siding and wall edge into the open-topped blue dining room (red table, chairs, flying debris) "
                    "with the man running toward the camera from ~f741 (attaching character_anchor on View B)."
                ),
                "view_a_prompt": (
                    "One continuous shot, no cuts. Wide street with tornado funnel behind one bare tree and heavy flying debris "
                    "rises along white house siding toward the top of the wall edge. No brand text."
                ),
                "view_b_prompt": (
                    "One continuous shot, no cuts. Elevated camera above the siding and wall edge looking down into an open-topped "
                    "blue dining room with a red table, chairs, and heavy flying debris as the bearded man in a short-sleeve "
                    "polo-style shirt with a small V-notch collar and horizontal tone-on-tone blue stripes (two shades of blue, "
                    "no white stripes), blue jeans, and red-and-white sneakers runs toward the camera. No brand text."
                ),
                "view_b_attach_character_anchor": True,
                "assembly_transition": "wipe",
            },
            "end_frame_option": {
                "description": (
                    "Alternative single-take end-frame guidance using an original-derived elevated view into the open-topped "
                    "blue dining room with red table, chairs, flying debris, and man running toward the camera (only if 0.90-1.10x retime holds)."
                ),
                "use_end_frame": True,
                "end_frame_attach_character_anchor": True,
            },
        },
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
    res = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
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
    """Extract an exact zero-based decoded frame index as a lossless PNG."""
    _validate_source_video_path(video_path)
    if frame_idx < 0:
        raise ValueError(f"frame_idx must be >= 0, got {frame_idx}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vf", f"select=eq(n\\,{frame_idx})",
            "-fps_mode", "passthrough", "-frames:v", "1", str(out_path),
        ],
        capture_output=True,
        check=True,
    )
    if not out_path.exists():
        raise RuntimeError(f"Failed to extract frame {frame_idx} from {video_path} to {out_path}")
    return out_path


def _cleanup_temp_files(work_dir: Path) -> None:
    """Remove temporary _tmp_* directories and _strip_* files inside work_dir."""
    if not work_dir.exists():
        return
    for p in list(work_dir.glob("_tmp_*")):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
    for p in list(work_dir.glob("_strip_*")):
        if p.is_file():
            p.unlink(missing_ok=True)


def _extract_frames_single_pass(
    video_path: Path,
    frame_indices: list[int],
    work_dir: Path,
) -> dict[int, Image.Image]:
    """Extract all requested zero-based frame indices in ONE FFmpeg pass, verify counts, and delete temps."""
    _validate_source_video_path(video_path)
    unique_sorted = sorted(set(int(f) for f in frame_indices))
    if not unique_sorted:
        return {}
    if unique_sorted[0] < 0:
        raise ValueError(f"Frame indices must be >= 0, got {unique_sorted[0]}")

    tmp_dir = work_dir / "_tmp_single_pass"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    select_expr = "+".join(f"eq(n\\,{f})" for f in unique_sorted)
    out_pattern = tmp_dir / "f_%06d.png"
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(video_path),
                "-vf", f"select='{select_expr}'",
                "-fps_mode", "passthrough", str(out_pattern),
            ],
            capture_output=True,
            check=True,
        )
        extracted_files = sorted(tmp_dir.glob("f_*.png"))
        if len(extracted_files) != len(unique_sorted):
            raise RuntimeError(
                f"Single-pass extraction count mismatch for {video_path}: "
                f"expected {len(unique_sorted)} frames {unique_sorted}, got {len(extracted_files)} files"
            )
        images: dict[int, Image.Image] = {}
        for f_idx, fp in zip(unique_sorted, extracted_files):
            with Image.open(fp) as im:
                images[f_idx] = im.convert("RGB")
        return images
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        _cleanup_temp_files(work_dir)


def _stitch_horizontal_strip(
    frames: list[Image.Image],
    out_strip: Path,
) -> Path:
    """Stitch PIL RGB images horizontally and verify the saved strip file."""
    w0, h0 = frames[0].size
    canvas = Image.new("RGB", (w0 * len(frames), h0))
    for i_im, im in enumerate(frames):
        canvas.paste(im, (i_im * w0, 0))
    out_strip.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_strip)
    if not out_strip.exists() or out_strip.stat().st_size == 0:
        raise RuntimeError(f"Saved strip PNG is missing or empty: {out_strip}")
    return out_strip


def _extract_strip_window(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    out_strip: Path,
    num_frames: int = 5,
    prefix: str = "win",
) -> Path:
    """Extract evenly spaced frames within [start_sec, end_sec] and stitch horizontally, cleaning temp files."""
    dur = max(0.05, end_sec - start_sec)
    tmp_dir = out_strip.parent / f"_tmp_strip_{prefix}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    imgs: list[Image.Image] = []
    try:
        for idx in range(num_frames):
            frac = 0.0 if num_frames == 1 else idx / (num_frames - 1)
            ts = min(end_sec, start_sec + dur * (0.04 + 0.92 * frac))
            fp = tmp_dir / f"{prefix}_{idx}.png"
            _extract_frame(video_path, ts, fp)
            with Image.open(fp) as im:
                imgs.append(im.convert("RGB"))
        return _stitch_horizontal_strip(imgs, out_strip)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        _cleanup_temp_files(out_strip.parent)


def probe_video_exact(video_path: Path) -> dict[str, Any]:
    """Probe video dimensions, exact rational timebase/fps, and total frame count via ffprobe."""
    _validate_source_video_path(video_path)
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,time_base,nb_frames:format=duration",
        "-of", "json", str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True, encoding="utf-8", errors="replace")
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


def choose_veo_duration(target_dur: float, model_id: str = "veo-3.1-fast-generate-001") -> int:
    """Choose a 4/6/8s Veo duration using src.veo_client.choose_veo_duration_bucket (0.90-1.10x tolerance)."""
    info = choose_veo_duration_bucket(target_dur, model_id, min_ratio=RETIME_CAP_MIN, max_ratio=RETIME_CAP_MAX)
    return int(info["bucket_sec"])


def compute_retime_check(source_window_dur: float, target_edit_dur: float) -> dict[str, Any]:
    """Compute retained_source_dur / target_edit_dur via src.veo_client.validate_retime_ratio without silent clamping."""
    res = validate_retime_ratio(
        source_window_dur,
        target_edit_dur,
        min_ratio=RETIME_CAP_MIN,
        max_ratio=RETIME_CAP_MAX,
    )
    return {
        "retained_source_dur_sec": res["retained_source_dur"],
        "target_edit_dur_sec": res["target_edit_dur"],
        "retime_ratio": res["retime_ratio"],
        "retime_cap": [RETIME_CAP_MIN, RETIME_CAP_MAX],
        "within_cap": res["within_cap"],
        "status": "OK" if res["within_cap"] else "FAIL_OUTSIDE_RETIME_CAP",
    }


def _fingerprint_inputs(*parts: Any, file_paths: list[Path] | None = None) -> str:
    """Compute a short deterministic sha256 fingerprint over parameters and actual input-file bytes."""
    h = hashlib.sha256()
    h.update(json.dumps(parts, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8"))
    for fp in file_paths or []:
        p = Path(fp)
        h.update(f"|{p.name}:".encode("utf-8"))
        if p.is_file():
            with p.open("rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    h.update(chunk)
        else:
            h.update(str(p).encode("utf-8"))
    return h.hexdigest()[:10]


def _decode_frames_rgb_small(
    video_path: Path,
    frame_indices: list[int],
    size: tuple[int, int] = (90, 160),
) -> dict[int, np.ndarray]:
    """Decode specific frame indices downscaled for fast transition/in-point comparison."""
    if not frame_indices:
        return {}
    uniq = sorted(set(max(0, int(f)) for f in frame_indices))
    expr = "+".join(f"eq(n\\,{f})" for f in uniq)
    w, h = size
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", f"select='{expr}',scale={w}:{h}",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err_txt = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg frame decode failed (rc={proc.returncode}): {err_txt[:300]}")
    frame_bytes = w * h * 3
    raw = proc.stdout
    out: dict[int, np.ndarray] = {}
    for i, f_idx in enumerate(uniq):
        offset = i * frame_bytes
        if offset + frame_bytes <= len(raw):
            arr = np.frombuffer(raw[offset:offset + frame_bytes], dtype=np.uint8).reshape((h, w, 3))
            out[f_idx] = arr.astype(np.float32)
    return out


def _require_cv2() -> Any:
    """Lazy-import OpenCV so non-clone CLI commands start even if opencv-python-headless is absent."""
    try:
        import cv2
        return cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (`opencv-python-headless`) is required for Clone Mode motion/layout analysis. "
            "Install dependencies via `pip install -r requirements.txt`."
        ) from exc


def _require_ssim() -> Any:
    """Lazy-import scikit-image SSIM so non-clone CLI commands start even if scikit-image is absent."""
    try:
        from skimage.metrics import structural_similarity as ssim
        return ssim
    except ImportError as exc:
        raise RuntimeError(
            "scikit-image (`scikit-image`) is required for Clone Mode SSIM layout scoring. "
            "Install dependencies via `pip install -r requirements.txt`."
        ) from exc


def _farneback_flow(gray_a: np.ndarray, gray_b: np.ndarray) -> np.ndarray:
    """Compute dense Farneback optical flow (H, W, 2) between two uint8 grayscale frames."""
    cv2 = _require_cv2()
    return cv2.calcOpticalFlowFarneback(
        gray_a, gray_b, None,
        pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )


def _estimate_step_camera_motion(gray_a: np.ndarray, gray_b: np.ndarray) -> tuple[float, float, float, float]:
    """Return (dx_scene_px, dy_scene_px, scale_delta, flow_mag_px) via Farneback flow + affine homography."""
    cv2 = _require_cv2()
    flow = _farneback_flow(gray_a, gray_b)
    fx = flow[..., 0]
    fy = flow[..., 1]
    mag = np.sqrt(fx * fx + fy * fy)
    mean_mag = float(np.mean(mag))

    h, w = gray_a.shape
    # Try RANSAC partial affine on tracked Shi-Tomasi features for clean background camera motion
    pts_a = cv2.goodFeaturesToTrack(gray_a, maxCorners=80, qualityLevel=0.02, minDistance=8)
    if pts_a is not None and len(pts_a) >= 6:
        pts_b, status, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, pts_a, None)
        if pts_b is not None and status is not None:
            mask = status.ravel() == 1
            if int(np.sum(mask)) >= 6:
                mat, _ = cv2.estimateAffinePartial2D(
                    pts_a[mask], pts_b[mask], method=cv2.RANSAC, ransacReprojThreshold=2.5
                )
                if mat is not None:
                    dx = float(mat[0, 2])
                    dy = float(mat[1, 2])
                    scale = float(np.hypot(mat[0, 0], mat[1, 0]))
                    return dx, dy, scale - 1.0, mean_mag

    # Fallback: median Farneback flow + radial divergence
    dx = float(np.median(fx))
    dy = float(np.median(fy))
    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rx = xx - cx
    ry = yy - cy
    denom = float(np.sum(rx * rx + ry * ry)) + 1e-6
    scale_delta = float(np.sum((fx - dx) * rx + (fy - dy) * ry)) / denom
    return dx, dy, scale_delta, mean_mag


def analyze_window_camera_motion(
    video_path: Path,
    start_frame: int,
    end_frame: int,
    fps_num: int,
    fps_den: int,
    *,
    num_samples: int = 10,
) -> dict[str, Any]:
    """Zero-cost local OpenCV optical-flow + affine/homography camera-motion analyzer for [start_frame, end_frame)."""
    _validate_source_video_path(video_path)
    span_frames = max(1, end_frame - start_frame)
    span_sec = round(span_frames * fps_den / fps_num, 4)
    n_pts = max(3, min(num_samples, span_frames))
    sample_indices = sorted(
        set(
            min(end_frame - 1, start_frame + int(round((span_frames - 1) * i / max(1, n_pts - 1))))
            for i in range(n_pts)
        )
    )
    assumptions_note = (
        "Estimated deg/s assumes ~28 deg horizontal / ~48 deg vertical 9:16 FOV and dominant background flow."
    )
    size = (90, 160)  # w=90, h=160 (9:16)
    try:
        decoded = _decode_frames_rgb_small(video_path, sample_indices, size=size)
    except Exception as exc:
        err_msg = str(exc)
        return {
            "status": "UNAVAILABLE",
            "error": err_msg,
            "window_sec": span_sec,
            "camera_assumptions_note": assumptions_note,
            "motion_summary": f"Camera motion measurement UNAVAILABLE ({err_msg})",
        }

    ordered = [idx for idx in sample_indices if idx in decoded]
    if len(ordered) < 2:
        err_msg = f"Decoded only {len(ordered)}/{len(sample_indices)} frame(s); at least 2 required"
        return {
            "status": "UNAVAILABLE",
            "error": err_msg,
            "window_sec": span_sec,
            "camera_assumptions_note": assumptions_note,
            "motion_summary": f"Camera motion measurement UNAVAILABLE ({err_msg})",
        }

    cv2 = _require_cv2()
    w, h = size
    step_pan_pcts: list[float] = []
    step_tilt_pcts: list[float] = []
    step_zoom_pcts: list[float] = []
    step_mags: list[float] = []
    for f_a, f_b in zip(ordered[:-1], ordered[1:]):
        dt = max(1e-4, (f_b - f_a) * fps_den / fps_num)
        gray_a = cv2.cvtColor(decoded[f_a].astype(np.uint8), cv2.COLOR_RGB2GRAY)
        gray_b = cv2.cvtColor(decoded[f_b].astype(np.uint8), cv2.COLOR_RGB2GRAY)
        dx, dy, sc_delta, mag = _estimate_step_camera_motion(gray_a, gray_b)
        # Camera pan right => scene features move left (dx < 0)
        # Camera tilt up => scene features move down (dy > 0)
        step_pan_pcts.append((-dx / w) * 100.0 / dt)
        step_tilt_pcts.append((dy / h) * 100.0 / dt)
        step_zoom_pcts.append(sc_delta * 100.0 / dt)
        step_mags.append(mag / dt)

    pan_pct_s = round(float(np.mean(step_pan_pcts)), 2)
    tilt_pct_s = round(float(np.mean(step_tilt_pcts)), 2)
    zoom_pct_s = round(float(np.mean(step_zoom_pcts)), 2)
    # Approximate FOV conversion for 9:16 (~28 deg horiz, ~48 deg vert)
    est_pan_deg_s = round(pan_pct_s * 0.28, 1)
    est_tilt_deg_s = round(tilt_pct_s * 0.48, 1)

    mid_idx = max(1, len(step_mags) // 2)
    first_half = float(np.mean(step_mags[:mid_idx]))
    second_half = float(np.mean(step_mags[mid_idx:])) if mid_idx < len(step_mags) else first_half
    if first_half > second_half * 1.35:
        timing_profile = "front-loaded (peaks in first half)"
    elif second_half > first_half * 1.35:
        timing_profile = "back-loaded (accelerates in second half)"
    else:
        timing_profile = "steady across window"

    components: list[tuple[float, str]] = []
    if abs(est_tilt_deg_s) >= 2.0:
        direction = "tilts up" if est_tilt_deg_s > 0 else "tilts down"
        components.append((abs(est_tilt_deg_s), f"camera {direction} (~{abs(est_tilt_deg_s):.1f} deg/s est.)"))
    if abs(est_pan_deg_s) >= 2.0:
        direction = "pans right" if est_pan_deg_s > 0 else "pans left"
        components.append((abs(est_pan_deg_s), f"camera {direction} (~{abs(est_pan_deg_s):.1f} deg/s est.)"))
    if abs(zoom_pct_s) >= 3.0:
        direction = "pushes/zooms in" if zoom_pct_s > 0 else "pulls/zooms out"
        components.append((abs(zoom_pct_s) * 0.5, f"camera {direction} (~{abs(zoom_pct_s):.1f}%/s est.)"))

    if not components:
        dominant = "static"
        summary = f"Measured camera motion: subtle/steady hold over {span_sec:.2f}s ({timing_profile})"
    else:
        components.sort(key=lambda x: x[0], reverse=True)
        top_desc = ", ".join(c[1] for c in components[:2])
        if abs(est_tilt_deg_s) >= abs(est_pan_deg_s) and abs(est_tilt_deg_s) >= 2.0:
            dominant = "tilt_up" if est_tilt_deg_s > 0 else "tilt_down"
        elif abs(est_pan_deg_s) >= 2.0:
            dominant = "pan_right" if est_pan_deg_s > 0 else "pan_left"
        else:
            dominant = "dolly_in" if zoom_pct_s > 0 else "dolly_out"
        summary = f"Measured camera motion over {span_sec:.2f}s (assuming 9:16 FOV): {top_desc}; {timing_profile}"

    return {
        "status": "OK",
        "window_sec": span_sec,
        "dominant_motion": dominant,
        "pan_pct_per_sec": pan_pct_s,
        "tilt_pct_per_sec": tilt_pct_s,
        "estimated_pan_deg_per_sec": est_pan_deg_s,
        "estimated_tilt_deg_per_sec": est_tilt_deg_s,
        "zoom_pct_per_sec": zoom_pct_s,
        "timing_profile": timing_profile,
        "camera_assumptions_note": assumptions_note,
        "motion_summary": summary,
    }


def _collect_scene_scores(video_path: Path, total_frames: int, fps: float = 30.0) -> list[tuple[int, float, float]]:
    """Collect per-frame (frame_idx, pts_time, scene_score) via FFmpeg without invented cuts."""
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", "select='gte(scene,0)',metadata=mode=print",
        "-f", "null", "-",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    scores: list[tuple[int, float, float]] = []
    cur_frame: int | None = None
    cur_pts: float = 0.0
    for line in proc.stderr.splitlines():
        m_hdr = _FRAME_HDR_RE.search(line)
        if m_hdr:
            cur_frame = int(m_hdr.group(1))
            cur_pts = float(m_hdr.group(2))
            continue
        m_sc = _SCENE_SCORE_RE.search(line)
        if m_sc and cur_frame is not None:
            scores.append((cur_frame, cur_pts, float(m_sc.group(1))))
            cur_frame = None

    if scores:
        return scores

    # Fallback: showinfo on lower scene threshold
    cmd_fb = [
        "ffmpeg", "-i", str(video_path),
        "-vf", "select='gt(scene,0.10)',showinfo",
        "-f", "null", "-",
    ]
    proc_fb = subprocess.run(
        cmd_fb, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    fb_scores: list[tuple[int, float, float]] = []
    eff_fps = fps if fps > 0 else 30.0
    for line in proc_fb.stderr.splitlines():
        m_pts = _SCENE_PTS_RE.search(line)
        if m_pts:
            ts = float(m_pts.group(1))
            idx = min(total_frames - 1, max(0, int(round(ts * eff_fps))))
            fb_scores.append((idx, ts, 0.25))
    return fb_scores


def _classify_transition_cluster(
    video_path: Path,
    cluster: list[tuple[int, float, float]],
    total_frames: int,
    fps_num: int,
    fps_den: int,
) -> dict[str, Any]:
    """Classify a scene-score cluster into hard_cut, dissolve (with overlap range), wipe, or continuous_move."""
    c_start = cluster[0][0]
    c_end = cluster[-1][0] + 1  # half-open [c_start, c_end)
    peak_score = max(s for _, _, s in cluster)
    before_f = max(0, c_start - 2)
    after_f = min(total_frames - 1, c_end + 1)

    sample_ids = list(range(before_f, min(total_frames, after_f + 1)))
    frames = _decode_frames_rgb_small(video_path, sample_ids)

    mean_lumas = {
        idx: float(np.mean(arr)) for idx, arr in frames.items()
    }
    dark_fracs = {
        idx: float(np.mean(np.mean(arr, axis=2) < 28.0)) for idx, arr in frames.items()
    }

    baseline_luma = max(1.0, (mean_lumas.get(before_f, 100.0) + mean_lumas.get(after_f, 100.0)) / 2.0)
    interior_ids = [idx for idx in range(c_start, c_end) if idx in frames]
    min_interior_luma = min((mean_lumas[i] for i in interior_ids), default=baseline_luma)
    max_dark_frac = max((dark_fracs[i] for i in interior_ids), default=0.0)

    # Check linear-blend dissolve signature if multi-frame cluster and endpoints decoded
    dissolve_score = 999.0
    if len(cluster) >= 2 and before_f in frames and after_f in frames:
        a = frames[before_f]
        b = frames[after_f]
        ab_diff = float(np.mean(np.abs(b - a))) + 1e-5
        residuals: list[float] = []
        n_span = max(1, after_f - before_f)
        for idx in interior_ids:
            alpha = (idx - before_f) / n_span
            blend = (1.0 - alpha) * a + alpha * b
            residuals.append(float(np.mean(np.abs(frames[idx] - blend))) / ab_diff)
        if residuals:
            dissolve_score = float(np.mean(residuals))

    # Wipe check: debris/dark dip OR spatial wipe progression across multi-frame cluster
    is_dark_wipe = (min_interior_luma < 0.55 * baseline_luma) or (max_dark_frac >= 0.45)

    # Directional spatial wipe check (columns/rows transition across frames)
    is_spatial_wipe = False
    if len(interior_ids) >= 2 and before_f in frames and after_f in frames:
        a = frames[before_f]
        b = frames[after_f]
        col_progress: list[float] = []
        for idx in interior_ids:
            err_a = np.mean(np.abs(frames[idx] - a), axis=(0, 2))
            err_b = np.mean(np.abs(frames[idx] - b), axis=(0, 2))
            b_closer_frac = float(np.mean(err_b < err_a))
            col_progress.append(b_closer_frac)
        if len(col_progress) >= 2 and (col_progress[-1] - col_progress[0]) > 0.25 and dissolve_score > 0.45:
            is_spatial_wipe = True

    if is_dark_wipe or is_spatial_wipe:
        t_type = "wipe"
    elif len(cluster) >= 2 and dissolve_score <= 0.48:
        t_type = "dissolve"
    elif len(cluster) == 1 and peak_score >= 0.28:
        t_type = "hard_cut"
    elif len(cluster) >= 2 and peak_score < 0.22:
        t_type = "continuous_move"
    else:
        t_type = "hard_cut" if peak_score >= 0.25 else "continuous_move"

    entry: dict[str, Any] = {
        "transition_type": t_type,
        "frame_range": [c_start, c_end],
        "split_frame": (c_start + c_end) // 2 if t_type in ("dissolve", "wipe") else c_start,
        "start_sec": _frame_to_sec(c_start, fps_num, fps_den),
        "end_sec": _frame_to_sec(c_end, fps_num, fps_den),
        "peak_scene_score": round(peak_score, 4),
    }
    if t_type == "dissolve":
        entry["overlap_frame_range"] = [c_start, c_end]
        entry["overlap_duration_sec"] = round((c_end - c_start) * fps_den / fps_num, 4)
        entry["dissolve_blend_residual"] = round(dissolve_score, 4)
    elif t_type == "wipe":
        entry["transition_frame_range"] = [c_start, c_end]
        entry["wipe_style"] = "debris_dark_wipe" if is_dark_wipe else "directional_wipe"
    return entry


def detect_real_transitions(
    video_path: Path,
    probe: dict[str, Any],
) -> dict[str, Any]:
    """Detect real edit transitions (hard_cut, dissolve with overlap range, wipe, continuous_move) without fake cuts."""
    _validate_source_video_path(video_path)
    total_frames = int(probe["total_frames"])
    fps_num = int(probe["fps_num"])
    fps_den = int(probe["fps_den"])

    raw_scores = _collect_scene_scores(video_path, total_frames, fps=fps_num / fps_den)
    # Candidate frames where scene score indicates a potential cut, wipe, or dissolve
    candidates = [
        (f_idx, pts, sc)
        for f_idx, pts, sc in raw_scores
        if 3 <= f_idx < (total_frames - 3) and sc >= 0.06
    ]

    clusters: list[list[tuple[int, float, float]]] = []
    for item in candidates:
        if not clusters or (item[0] - clusters[-1][-1][0]) > 2:
            clusters.append([item])
        else:
            clusters[-1].append(item)

    transitions: list[dict[str, Any]] = []
    for cl in clusters:
        peak = max(sc for _, _, sc in cl)
        # Ignore minor motion ripples unless multi-frame cluster or sharp cut spike
        if len(cl) == 1 and peak < 0.24:
            continue
        if len(cl) >= 2 and peak < 0.08:
            continue
        tr = _classify_transition_cluster(video_path, cl, total_frames, fps_num, fps_den)
        transitions.append(tr)

    # Only edit-boundary transitions (hard_cut, dissolve, wipe) split source_edit segments;
    # continuous_move stays recorded as motion/transition metadata without inventing fake cuts.
    edit_boundaries = [
        tr for tr in transitions
        if tr["transition_type"] in ("hard_cut", "dissolve", "wipe")
        and 0 < tr["split_frame"] < total_frames
    ]

    # Deduplicate boundaries closer than 6 frames, preferring higher-confidence edit boundary
    deduped: list[dict[str, Any]] = []
    for tr in sorted(edit_boundaries, key=lambda x: x["split_frame"]):
        if deduped and (tr["split_frame"] - deduped[-1]["split_frame"]) < 6:
            if tr["peak_scene_score"] > deduped[-1]["peak_scene_score"]:
                deduped[-1] = tr
        else:
            deduped.append(tr)

    segments: list[dict[str, Any]] = []
    cursor = 0
    prev_tr_in = "hard_cut"
    for idx, tr in enumerate(deduped, start=1):
        sf = cursor
        ef = int(tr["split_frame"])
        seg: dict[str, Any] = {
            "segment_id": f"seg_{idx:03d}",
            "start_frame": sf,
            "end_frame": ef,
            "frame_count": ef - sf,
            "start_sec": _frame_to_sec(sf, fps_num, fps_den),
            "end_sec": _frame_to_sec(ef, fps_num, fps_den),
            "transition_in": prev_tr_in,
            "transition_out": tr["transition_type"],
        }
        if tr["transition_type"] == "dissolve":
            seg["overlap_out_frame_range"] = tr["overlap_frame_range"]
        elif tr["transition_type"] == "wipe":
            seg["wipe_out_frame_range"] = tr["transition_frame_range"]
        segments.append(seg)
        cursor = ef
        prev_tr_in = tr["transition_type"]

    if cursor < total_frames:
        segments.append(
            {
                "segment_id": f"seg_{len(segments) + 1:03d}",
                "start_frame": cursor,
                "end_frame": total_frames,
                "frame_count": total_frames - cursor,
                "start_sec": _frame_to_sec(cursor, fps_num, fps_den),
                "end_sec": _frame_to_sec(total_frames, fps_num, fps_den),
                "transition_in": prev_tr_in,
                "transition_out": "hard_cut",
            }
        )

    # Tag internal continuous_move transitions onto the segments that contain them
    continuous_moves = [tr for tr in transitions if tr["transition_type"] == "continuous_move"]
    for seg in segments:
        sf, ef = seg["start_frame"], seg["end_frame"]
        inside = [
            cm for cm in continuous_moves
            if sf <= cm["frame_range"][0] and cm["frame_range"][1] <= ef
        ]
        if inside:
            seg["internal_continuous_moves"] = inside

    return {
        "segments": segments,
        "transitions": transitions,
        "raw_scene_score_count": len(raw_scores),
    }


def validate_source_edit(
    segments: list[dict[str, Any]],
    total_frames: int,
    transitions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate zero-based half-open [start, end) frame ranges for gaps, overlaps, and transition metadata."""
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

    for tr in transitions or []:
        if tr.get("transition_type") == "dissolve":
            ov = tr.get("overlap_frame_range")
            if not isinstance(ov, list) or len(ov) != 2 or int(ov[0]) >= int(ov[1]):
                raise ValueError(f"Dissolve transition missing valid overlap_frame_range: {tr}")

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
    style_key: str = DEFAULT_CLONE_STYLE_KEY,
) -> dict[str, Any]:
    """Zero-spend `--plan-only` pilot planner: real transition detection, exact ref PNGs, and pilot manifest."""
    _validate_source_video_path(source_video)
    if not source_video.exists():
        raise FileNotFoundError(f"Source video not found: {source_video}")

    run_dir.mkdir(parents=True, exist_ok=True)
    probe = probe_video_exact(source_video)
    fps_num = probe["fps_num"]
    fps_den = probe["fps_den"]
    total_frames = probe["total_frames"]
    timebase = probe["r_frame_rate"]
    style_desc = _resolve_style_desc(style_key)

    # 1. Honest source_edit from real transitions (NO invented cuts at 8.45s or 15.62s)
    detected = detect_real_transitions(source_video, probe)
    segments = detected["segments"]
    transitions = detected["transitions"]
    source_edit_validation = validate_source_edit(segments, total_frames, transitions=transitions)

    # 2. Extract original-derived character anchor from T3 reference window (single-pass alongside T3 or on demand)
    refs_dir = run_dir / "pilot_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    t3_spec = PILOT_SHOT_SPECS[0]
    t3_sf = _sec_to_frame(t3_spec["start_sec"], fps_num, fps_den, total_frames)
    t3_ef = _sec_to_frame(t3_spec["end_sec"], fps_num, fps_den, total_frames)
    anchor_frame_idx = min(total_frames - 1, max(t3_sf, t3_sf + min(8, (t3_ef - t3_sf) // 4)))
    orig_anchor_png = refs_dir / f"original_character_anchor_f{anchor_frame_idx:06d}.png"

    anchor_edit_prompt = (
        f"Re-render Image 1 in {style_desc}. {_RESTYLE_LOCK_CLAUSE} "
        f"Preserve the exact character identity from the original frame: {PILOT_WORLD_BIBLE['main_subject']}. "
        "Remove all burned-in captions, subtitles, emojis, and text overlays cleanly, reconstructing the underlying scene. "
        "High detail, consistent natural daylight, no text."
    )

    # 3. Extract exact reference PNGs (ONE ffmpeg pass per take) and build generation_plan for T3, T5, T8
    takes: list[dict[str, Any]] = []
    pilot_reference_windows: list[dict[str, Any]] = []
    total_veo_sec = 0
    total_veo_cost = 0.0
    needs_any_anchor = any(bool(s.get("attach_character_anchor", False)) for s in PILOT_SHOT_SPECS)
    still_count_total = 1 if needs_any_anchor else 0
    total_still_cost = NANO_BANANA_3_1K_COST_USD if needs_any_anchor else 0.0

    for spec in PILOT_SHOT_SPECS:
        tid = spec["test_id"]
        sf = _sec_to_frame(spec["start_sec"], fps_num, fps_den, total_frames)
        ef = _sec_to_frame(spec["end_sec"], fps_num, fps_den, total_frames)
        if ef <= sf:
            raise ValueError(f"Pilot {tid} produced empty frame range [{sf}, {ef})")

        last_included = ef - 1
        mid_frame = sf + (ef - sf) // 2

        overlapping_segs = [
            s["segment_id"] for s in segments
            if int(s["start_frame"]) < ef and int(s["end_frame"]) > sf
        ]
        overlapping_trs = [
            tr for tr in transitions
            if tr["frame_range"][0] < ef and tr["frame_range"][1] > sf
        ]
        pilot_reference_windows.append(
            {
                "test_id": tid,
                "label": spec["label"],
                "ref_window_sec": [spec["start_sec"], spec["end_sec"]],
                "frame_range": [sf, ef],
                "overlapping_source_segments": overlapping_segs,
                "note": "Reference window boundary only (not an edit hard cut unless confirmed in source_edit.transitions).",
            }
        )

        t_dir = refs_dir / tid
        t_dir.mkdir(parents=True, exist_ok=True)
        start_png = t_dir / f"{tid}_start_f{sf:06d}.png"
        mid_png = t_dir / f"{tid}_mid_f{mid_frame:06d}.png"
        end_png = t_dir / f"{tid}_end_f{last_included:06d}.png"
        strip_png = t_dir / f"{tid}_strip.png"
        dense_strip_png = t_dir / f"{tid}_dense_action_strip.png"

        strip_indices = [
            min(last_included, sf + int(round((last_included - sf) * frac)))
            for frac in (0.0, 0.25, 0.50, 0.75, 1.0)
        ]
        dense_indices = [
            min(last_included, sf + int(round((last_included - sf) * frac)))
            for frac in (0.08, 0.22, 0.36, 0.50, 0.64, 0.78, 0.92)
        ]

        expected_indices = [sf, mid_frame, last_included] + strip_indices + dense_indices
        if tid == "T3" and not orig_anchor_png.exists():
            expected_indices.append(anchor_frame_idx)

        need_extract = (
            not start_png.exists()
            or not mid_png.exists()
            or not end_png.exists()
            or not strip_png.exists()
            or not dense_strip_png.exists()
            or (tid == "T3" and not orig_anchor_png.exists())
        )
        if need_extract:
            frame_map = _extract_frames_single_pass(source_video, expected_indices, t_dir)
            if set(expected_indices) - set(frame_map.keys()):
                raise RuntimeError(f"Missing extracted frames for {tid}: {sorted(set(expected_indices) - set(frame_map.keys()))}")
            if tid == "T3" and not orig_anchor_png.exists():
                frame_map[anchor_frame_idx].save(orig_anchor_png)
            if not start_png.exists():
                frame_map[sf].save(start_png)
            if not mid_png.exists():
                frame_map[mid_frame].save(mid_png)
            if not end_png.exists():
                frame_map[last_included].save(end_png)
            if not strip_png.exists():
                _stitch_horizontal_strip([frame_map[i] for i in strip_indices], strip_png)
            if not dense_strip_png.exists():
                _stitch_horizontal_strip([frame_map[i] for i in dense_indices], dense_strip_png)

        _cleanup_temp_files(t_dir)
        # Verify all expected output files exist and are non-empty
        required_pngs = [start_png, mid_png, end_png, strip_png, dense_strip_png]
        if tid == "T3":
            required_pngs.append(orig_anchor_png)
        for req_p in required_pngs:
            if not req_p.exists() or req_p.stat().st_size == 0:
                raise RuntimeError(f"Extracted PNG verification failed for {tid}: {req_p}")

        retained_dur = round((ef - sf) * fps_den / fps_num, 4)
        target_edit_dur = round(float(spec["end_sec"] - spec["start_sec"]), 4)
        retime_check = compute_retime_check(retained_dur, target_edit_dur)
        if not retime_check["within_cap"]:
            raise ValueError(
                f"Take {tid}: retime_ratio {retime_check['retime_ratio']} outside [{RETIME_CAP_MIN}, {RETIME_CAP_MAX}]"
            )

        measured_cam = analyze_window_camera_motion(source_video, sf, ef, fps_num, fps_den)
        cinema = dict(spec.get("cinematography", {}))
        motion_summary = (
            measured_cam.get("motion_summary", "")
            if measured_cam.get("status", "OK") != "UNAVAILABLE"
            else ""
        )
        cam_motion_prompt = f"{spec['camera_motion']} [{motion_summary}]".strip() if motion_summary else spec["camera_motion"]
        cinema_clause = (
            f"Framing: {cinema.get('camera_height', '')}, {cinema.get('camera_angle', '')}, {cinema.get('lens_feel', '')}; "
            f"Positions/pose/expression: {cinema.get('subject_screen_position', '')}; {cinema.get('body_pose', '')}; {cinema.get('facial_expression', '')}"
        )
        bracket_info = f"{motion_summary}; {cinema_clause}" if motion_summary else cinema_clause
        act_prompt = f"{spec['action_prompt']} [{bracket_info}]".strip()

        veo_dur = int(spec["veo_duration_sec"])
        if veo_dur not in (4, 6, 8):
            raise ValueError(f"Take {tid}: veo_duration_sec must be 4, 6, or 8, got {veo_dur}")
        veo_cost = round(veo_dur * VEO_COST_PER_SEC_USD, 4)
        still_count = 2 if spec["use_end_frame"] else 1
        still_cost = round(still_count * NANO_BANANA_3_1K_COST_USD, 4)

        total_veo_sec += veo_dur
        total_veo_cost = round(total_veo_cost + veo_cost, 4)
        still_count_total += still_count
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
            {
                "role": "dense_action_strip",
                "path": str(dense_strip_png),
                "source_frame_indices": dense_indices,
                "remove_burned_in_captions": True,
            },
        ]

        attach_anchor = bool(spec.get("attach_character_anchor", False))
        take_entry: dict[str, Any] = {
            "test_id": tid,
            "label": spec["label"],
            "overlapping_source_segments": overlapping_segs,
            "overlapping_transitions": overlapping_trs,
            "ref_window_sec": [spec["start_sec"], spec["end_sec"]],
            "retained_frame_range": [sf, ef],
            "retained_source_dur_sec": retained_dur,
            "target_edit_dur_sec": target_edit_dur,
            "retime_ratio": retime_check["retime_ratio"],
            "retime_cap": [RETIME_CAP_MIN, RETIME_CAP_MAX],
            "retime_within_cap": retime_check["within_cap"],
            "has_main_character": bool(spec["has_main_character"]),
            "attach_character_anchor": attach_anchor,
            "character_anchor_reason": spec.get("character_anchor_reason", ""),
            "new_subject_partway": bool(spec.get("new_subject_partway", False)),
            "use_end_frame": bool(spec["use_end_frame"]),
            "trim_policy": "in_point_search_then_ss_t",
            "cinematography": cinema,
            "measured_camera_motion": measured_cam,
            "reference_frames": ref_frames,
            "editable_prompts": {
                "style_wrapper": style_desc,
                "start_frame_edit_prompt": spec["start_frame_edit_prompt"],
                "end_frame_edit_prompt": "" if not spec["use_end_frame"] else spec.get("end_frame_edit_prompt", ""),
                "camera_motion": cam_motion_prompt,
                "action_prompt": act_prompt,
                "negative_constraints": "no cuts, no brand text, no burned-in captions, no subtitles, no text overlays, no watermarks",
            },
            "nano_banana_payload": {
                "provider": "vertex_ai",
                "endpoint": "global",
                "model": "gemini-nano-banana-3",
                "output_resolution": "1K",
                "attach_character_anchor": attach_anchor,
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
                "action_cue_tolerance_sec": ACTION_CUE_TOLERANCE_SEC,
                "shift_trim_before_respend": True,
                "max_diagnosed_retries": 1,
                "block_assembly_on_qa_failure": True,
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
        if spec.get("new_subject_partway"):
            take_entry["subject_entry_frame"] = spec.get("subject_entry_frame")
            take_entry["subject_entry_note"] = spec.get("subject_entry_note", "")
        if "t8_split_and_end_frame_options" in spec:
            take_entry["t8_split_and_end_frame_options"] = spec["t8_split_and_end_frame_options"]
        takes.append(take_entry)

    total_est_usd = round(total_veo_cost + total_still_cost, 4)
    if total_est_usd > CLONE_MAX_COST_CAP_USD:
        raise ValueError(f"Pilot estimated cost ${total_est_usd:.4f} exceeds ${CLONE_MAX_COST_CAP_USD:.2f} cap")

    manifest: dict[str, Any] = {
        "manifest_version": "pilot_v2",
        "plan_only": True,
        "paid_calls_executed": 0,
        "style_key": style_key,
        "routing_policy": {
            "clone_provider": "vertex_ai_only",
            "auth_mode": "adc_only",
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
            "aspect_ratio": probe.get("aspect_ratio") or _detect_aspect_ratio(int(probe["width"]), int(probe["height"])),
            "timebase": timebase,
            "fps_num": fps_num,
            "fps_den": fps_den,
            "fps": probe["fps"],
            "total_frames": total_frames,
            "duration_sec": probe["duration_sec"],
        },
        "world_bible": dict(PILOT_WORLD_BIBLE),
        "character_anchor": {
            "source_role": "original_derived_character_anchor",
            "original_frame_path": str(orig_anchor_png),
            "source_frame_index": anchor_frame_idx,
            "timestamp_sec": _frame_to_sec(anchor_frame_idx, fps_num, fps_den),
            "remove_burned_in_captions": True,
            "edit_prompt": anchor_edit_prompt,
        },
        "source_edit": {
            "timebase": timebase,
            "validation": source_edit_validation,
            "transitions": transitions,
            "segments": segments,
        },
        "pilot_reference_windows": pilot_reference_windows,
        "generation_plan": {
            "pilot_scope": ["T3", "T5", "T8"],
            "retime_cap": [RETIME_CAP_MIN, RETIME_CAP_MAX],
            "qa_criteria": {
                "five_frame_strip_check": True,
                "dense_action_check": True,
                "action_cue_tolerance_sec": ACTION_CUE_TOLERANCE_SEC,
                "shift_trim_before_respend": True,
                "max_diagnosed_retries": 1,
            },
            "takes": takes,
            "cost_summary_usd": {
                "total_veo_duration_sec": total_veo_sec,
                "veo_rate_per_sec_usd": VEO_COST_PER_SEC_USD,
                "veo_subtotal_usd": total_veo_cost,
                "nano_banana_3_1k_per_still_usd": NANO_BANANA_3_1K_COST_USD,
                "nano_banana_stills_count": still_count_total,
                "nano_banana_stills_subtotal_usd": total_still_cost,
                "nano_banana_input_note": "plus image input charges (1 anchor + 3 keyframe stills)",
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
    style_key: str = DEFAULT_CLONE_STYLE_KEY,
) -> dict[str, Any]:
    """Convert a reviewed pilot_manifest.json into a 3-shot execution manifest (T3, T5, T8 only)."""
    src_info = pilot_manifest["source_video"]
    source_video = Path(src_info["path"])
    _validate_source_video_path(source_video)

    takes = pilot_manifest.get("generation_plan", {}).get("takes", [])
    if not takes:
        raise ValueError("pilot_manifest has no generation_plan.takes to execute")

    anchor_cfg = pilot_manifest.get("character_anchor", {})
    shots: list[dict[str, Any]] = []
    for idx, take in enumerate(takes, start=1):
        refs = {r["role"]: r for r in take.get("reference_frames", [])}
        prompts = take.get("editable_prompts", {})
        veo_params = take.get("veo_payload", {}).get("parameters", {})
        retime = compute_retime_check(
            float(take["retained_source_dur_sec"]),
            float(take["target_edit_dur_sec"]),
        )
        if not retime["within_cap"]:
            raise ValueError(
                f"Pilot take {take['test_id']} retime_ratio {retime['retime_ratio']} outside "
                f"[{RETIME_CAP_MIN}, {RETIME_CAP_MAX}] — flagged for review."
            )

        shots.append(
            {
                "id": idx,
                "test_id": take["test_id"],
                "label": take["label"],
                "start_sec": float(take["ref_window_sec"][0]),
                "end_sec": float(take["ref_window_sec"][1]),
                "start_frame": int(take["retained_frame_range"][0]),
                "end_frame": int(take["retained_frame_range"][1]),
                "retained_source_dur_sec": float(take["retained_source_dur_sec"]),
                "duration_sec": float(take["target_edit_dur_sec"]),
                "veo_duration_sec": int(veo_params.get("durationSeconds", 4)),
                "veo_aspect_ratio": str(veo_params.get("aspectRatio", "9:16")),
                "orig_start": refs["start_ref"]["path"],
                "orig_mid": refs["mid_ref"]["path"],
                "orig_end": refs["end_ref"]["path"],
                "orig_strip": refs["5frame_strip"]["path"],
                "orig_dense_strip": refs.get("dense_action_strip", {}).get("path", ""),
                "new_subject_partway": bool(take.get("new_subject_partway", False)),
                "subject_entry_frame": take.get("subject_entry_frame"),
                "t8_split_and_end_frame_options": take.get("t8_split_and_end_frame_options"),
                "cinematography": take.get("cinematography", {}),
                "measured_camera_motion": take.get("measured_camera_motion", {}),
                "analysis": {
                    "has_main_character": bool(take.get("has_main_character", True)),
                    "attach_character_anchor": bool(take.get("attach_character_anchor", False)),
                    "use_end_frame": bool(take.get("use_end_frame", False)),
                    "camera_motion": prompts.get("camera_motion", ""),
                    "action_prompt": prompts.get("action_prompt", ""),
                    "start_frame_edit_prompt": prompts.get("start_frame_edit_prompt", ""),
                    "end_frame_edit_prompt": prompts.get("end_frame_edit_prompt", ""),
                },
            }
        )

    eff_style_key = style_key or str(pilot_manifest.get("style_key") or DEFAULT_CLONE_STYLE_KEY)
    style_desc = _resolve_style_desc(eff_style_key)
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
        "audio_path": None,  # Clone mode never muxes original audio; ElevenLabs track handles narration
        "style_key": eff_style_key,
        "style_desc": style_desc,
        "world_bible": pilot_manifest.get("world_bible", dict(PILOT_WORLD_BIBLE)),
        "character_anchor": anchor_cfg,
        "source_edit": pilot_manifest.get("source_edit"),
        "shots": shots,
    }
    (run_dir / "clone_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    return run_manifest


def _find_motion_pivots_in_segment(
    video_path: Path,
    start_frame: int,
    end_frame: int,
    fps_num: int,
    fps_den: int,
    max_take_sec: float = 8.0,
) -> list[tuple[int, int]]:
    """Split a >8s continuous segment at camera/motion pivots rather than blind even-splitting."""
    span_sec = (end_frame - start_frame) * fps_den / fps_num
    if span_sec <= max_take_sec:
        return [(start_frame, end_frame)]

    max_frames = max(2, int(round(max_take_sec * fps_num / fps_den)))
    min_frames = max(2, int(round(2.5 * fps_num / fps_den)))
    step_f = max(2, int(round(0.25 * fps_num / fps_den)))
    sample_ids = list(range(start_frame, end_frame, step_f))
    try:
        frames = _decode_frames_rgb_small(video_path, sample_ids)
    except Exception:
        frames = {}

    # Motion energy & directional continuity via OpenCV Farneback optical flow + grayscale SSIM
    cv2 = _require_cv2()
    ssim = _require_ssim()
    motion_at: list[tuple[int, float]] = []
    prev_vec: tuple[float, float] | None = None
    for a_idx, b_idx in zip(sample_ids[:-1], sample_ids[1:]):
        if a_idx in frames and b_idx in frames:
            gray_a = cv2.cvtColor(frames[a_idx].astype(np.uint8), cv2.COLOR_RGB2GRAY)
            gray_b = cv2.cvtColor(frames[b_idx].astype(np.uint8), cv2.COLOR_RGB2GRAY)
            dx, dy, _, mean_mag = _estimate_step_camera_motion(gray_a, gray_b)
            struct_sim = float(ssim(gray_a, gray_b, data_range=255))
            # Lower score = motion pause or direction turn (ideal camera-journey pivot)
            dir_penalty = 0.0
            if prev_vec is not None:
                n_prev = float(np.hypot(prev_vec[0], prev_vec[1]))
                n_cur = float(np.hypot(dx, dy))
                if n_prev > 0.25 and n_cur > 0.25:
                    cos_sim = (prev_vec[0] * dx + prev_vec[1] * dy) / (n_prev * n_cur)
                    if cos_sim < 0.35:
                        dir_penalty = 0.5  # camera reversed/turned direction here -> strong pivot
            pivot_cost = mean_mag + (1.0 - struct_sim) * 2.0 - dir_penalty
            motion_at.append((b_idx, pivot_cost))
            prev_vec = (dx, dy)

    ranges: list[tuple[int, int]] = []
    cur = start_frame
    while (end_frame - cur) > max_frames:
        lo = cur + min_frames
        hi = min(end_frame - min_frames, cur + max_frames)
        if lo > hi:
            lo = cur + 1
            hi = min(end_frame - 1, cur + max_frames)
        window_pts = [(f, d) for f, d in motion_at if lo <= f <= hi]
        if window_pts:
            # Prefer a motion pivot (inflection/minimum motion velocity where a camera move settles or turns)
            pivot = min(window_pts, key=lambda x: x[1])[0]
        else:
            pivot = min(end_frame - 1, cur + max_frames)
        ranges.append((cur, pivot))
        cur = pivot
    ranges.append((cur, end_frame))
    return ranges


def build_camera_journey_takes(
    video_path: Path,
    probe: dict[str, Any],
    transitions_data: dict[str, Any],
    max_take_sec: float = 8.0,
) -> list[dict[str, Any]]:
    """Build full-run takes from real transitions without merging <4s shots or blind even-splitting."""
    fps_num = int(probe["fps_num"])
    fps_den = int(probe["fps_den"])
    segments = transitions_data["segments"]

    takes: list[dict[str, Any]] = []
    take_idx = 1
    for seg in segments:
        sf = int(seg["start_frame"])
        ef = int(seg["end_frame"])
        sub_ranges = _find_motion_pivots_in_segment(
            video_path, sf, ef, fps_num, fps_den, max_take_sec=max_take_sec
        )
        for sub_sf, sub_ef in sub_ranges:
            start_sec = _frame_to_sec(sub_sf, fps_num, fps_den)
            end_sec = _frame_to_sec(sub_ef, fps_num, fps_den)
            dur = round(max(0.05, end_sec - start_sec), 4)
            is_continuous = (
                seg["transition_in"] == "continuous_move"
                or seg["transition_out"] == "continuous_move"
                or len(sub_ranges) > 1
            )
            takes.append(
                {
                    "id": take_idx,
                    "source_segment_id": seg["segment_id"],
                    "start_frame": sub_sf,
                    "end_frame": sub_ef,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "duration_sec": dur,
                    "transition_in": seg["transition_in"] if sub_sf == sf else "continuous_move",
                    "transition_out": seg["transition_out"] if sub_ef == ef else "continuous_move",
                    "is_continuous_camera_journey": is_continuous,
                    "default_i2v_mode": "start_frame_only",
                }
            )
            take_idx += 1
    return takes


def ingest_and_segment_video(
    *,
    source_video: Path,
    run_dir: Path,
    scene_threshold: float = 0.30,  # kept in signature for CLI compatibility; real transitions drive segmentation
) -> dict[str, Any]:
    """Probe source video, detect real transitions, build camera-journey takes (keeping <4s shots), extract PNGs."""
    del scene_threshold
    _validate_source_video_path(source_video)
    probe = probe_video_exact(source_video)
    width, height = probe["width"], probe["height"]
    fps = float(probe["fps"])
    fps_num, fps_den = probe["fps_num"], probe["fps_den"]
    total_frames = probe["total_frames"]
    duration_sec = probe["duration_sec"]
    aspect_ratio = probe.get("aspect_ratio") or _detect_aspect_ratio(width, height)

    run_dir.mkdir(parents=True, exist_ok=True)
    shots_dir = run_dir / "source_shots"
    shots_dir.mkdir(parents=True, exist_ok=True)

    detected = detect_real_transitions(source_video, probe)
    source_edit_validation = validate_source_edit(
        detected["segments"], total_frames, transitions=detected["transitions"]
    )
    takes = build_camera_journey_takes(source_video, probe, detected)

    shots: list[dict[str, Any]] = []
    for take in takes:
        idx = take["id"]
        sf = take["start_frame"]
        ef = take["end_frame"]
        last_included = max(sf, ef - 1)
        mid_frame = sf + (ef - sf) // 2

        s_dir = shots_dir / f"shot_{idx:03d}"
        s_dir.mkdir(parents=True, exist_ok=True)

        orig_start = s_dir / "orig_start.png"
        orig_mid = s_dir / "orig_mid.png"
        orig_end = s_dir / "orig_end.png"
        orig_strip = s_dir / "orig_strip.png"
        strip_indices = [
            min(last_included, sf + int(round((last_included - sf) * frac)))
            for frac in (0.0, 0.25, 0.50, 0.75, 1.0)
        ]
        expected_indices = [sf, mid_frame, last_included] + strip_indices
        if (
            not orig_start.exists()
            or not orig_mid.exists()
            or not orig_end.exists()
            or not orig_strip.exists()
        ):
            frame_map = _extract_frames_single_pass(source_video, expected_indices, s_dir)
            if not orig_start.exists():
                frame_map[sf].save(orig_start)
            if not orig_mid.exists():
                frame_map[mid_frame].save(orig_mid)
            if not orig_end.exists():
                frame_map[last_included].save(orig_end)
            if not orig_strip.exists():
                _stitch_horizontal_strip([frame_map[i] for i in strip_indices], orig_strip)
        _cleanup_temp_files(s_dir)
        for req_p in (orig_start, orig_mid, orig_end, orig_strip):
            if not req_p.exists() or req_p.stat().st_size == 0:
                raise RuntimeError(f"Extracted shot PNG verification failed for shot {idx}: {req_p}")

        shots.append(
            {
                **take,
                "retained_source_dur_sec": take["duration_sec"],
                "measured_camera_motion": analyze_window_camera_motion(
                    source_video, sf, ef, fps_num, fps_den
                ),
                "orig_start": str(orig_start),
                "orig_mid": str(orig_mid),
                "orig_end": str(orig_end),
                "orig_strip": str(orig_strip),
            }
        )

    manifest = {
        "source_video": str(source_video),
        "width": width,
        "height": height,
        "fps": fps,
        "timebase": probe["r_frame_rate"],
        "fps_num": fps_num,
        "fps_den": fps_den,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
        "aspect_ratio": aspect_ratio,
        "audio_path": None,  # Clone Mode does not mux original audio; narration comes from clone_audio
        "source_edit": {
            "timebase": probe["r_frame_rate"],
            "validation": source_edit_validation,
            "transitions": detected["transitions"],
            "segments": detected["segments"],
        },
        "shots": shots,
    }
    (run_dir / "clone_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _vision_json_call(
    *,
    vision_client: Any,
    step_key: str,
    stage: str,
    prompt: str,
    image_paths: list[Path],
    temperature: float = 0.1,
) -> dict[str, Any]:
    """Call Vertex ADC vision JSON endpoint and guarantee a dict response (never fal or non-ADC API key)."""
    if vision_client is None:
        raise RuntimeError("Vertex vision client is required for Clone Mode vision/QA calls.")
    res = vision_client.generate_json(
        step_key=step_key,
        stage=stage,
        prompt=prompt,
        image_paths=image_paths,
        temperature=temperature,
    )
    if not isinstance(res, dict):
        raise RuntimeError(
            f"Vertex vision JSON call '{step_key}' returned {type(res).__name__} instead of dict"
        )
    return res


def analyze_shots_with_gemini(
    *,
    manifest: dict[str, Any],
    style_key: str = DEFAULT_CLONE_STYLE_KEY,
    gemini: Any,
    run_dir: Path,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Extract World Bible and per-shot prompts via Vertex ADC vision; default to start-frame I2V."""
    shots = manifest["shots"]
    style_desc = _resolve_style_desc(style_key)
    veo_model = settings.vertex_veo_model if settings is not None else "veo-3.1-fast-generate-001"

    step = max(1, len(shots) // 6)
    sample_shots = shots[::step][:6]
    sample_imgs = [Path(s["orig_mid"]) for s in sample_shots]
    sample_ids = [s["id"] for s in sample_shots]

    world_bible = _vision_json_call(
        vision_client=gemini,
        step_key="clone_world_bible",
        stage="Clone Stage 2a: Global World & Identity Bible (Vertex ADC)",
        prompt=(
            f"You are analyzing {len(sample_imgs)} key frames (from shots {sample_ids}) of a source video "
            "to clone it into a higher-fidelity visual style.\n"
            f"Target visual style: {style_desc}\n\n"
            "Describe the actual recurring subject(s), exact clothing/hair/colors, real props, and real environment. "
            "Pick the clearest shot ID from the list to derive an original-frame character anchor.\n"
            "Return JSON ONLY:\n"
            "{\n"
            '  "main_subject": "exact physical & outfit description",\n'
            '  "recurring_props": "comma-separated key props & colors",\n'
            '  "environment": "actual settings, buildings, interior/exterior details",\n'
            f'  "best_anchor_shot_id": {sample_ids[0]}\n'
            "}"
        ),
        image_paths=sample_imgs,
        temperature=0.1,
    )
    manifest["world_bible"] = world_bible
    manifest["style_key"] = style_key
    manifest["style_desc"] = style_desc

    for shot in shots:
        sid = shot["id"]
        dur = float(shot["duration_sec"])
        veo_dur = choose_veo_duration(dur, veo_model)
        retime_ok = RETIME_CAP_MIN <= (dur / veo_dur) <= RETIME_CAP_MAX
        is_cont = bool(shot.get("is_continuous_camera_journey", False))

        measured_cam = shot.get("measured_camera_motion") or {}
        measured_note = measured_cam.get("motion_summary", "")
        analysis = _vision_json_call(
            vision_client=gemini,
            step_key=f"clone_shot_{sid:03d}_analysis",
            stage="Clone Stage 2b: Shot Motion & Keyframe Analysis (Vertex ADC)",
            prompt=(
                f"Analyze this 5-frame chronological storyboard strip of Shot {sid} ({dur:.2f}s).\n"
                f"World Bible: {json.dumps(world_bible)}\n"
                f"Measured Camera Motion: {measured_note}\n"
                f"Target Visual Style: {style_desc}\n\n"
                "Rules:\n"
                "- Default use_end_frame=false (start-frame I2V). Set use_end_frame=true ONLY if continuous motion "
                "with no cut/wipe/dissolve AND end frame is an authentic continuous end state.\n"
                "- Set attach_character_anchor=true ONLY when attaching the character anchor solves a visible continuity issue.\n"
                "- start_frame_edit_prompt must restyle only (NO crop/zoom/pan/reframe), remove all burned-in captions/subtitles/text, "
                "and preserve exact composition, camera angle, pose, and object placement.\n"
                "- action_prompt MUST state 'One continuous shot, no cuts', integrate the measured camera motion, and describe "
                "camera height, angle, lens feel, subject screen position, body pose, facial expression, and motion timeline.\n\n"
                "Return JSON ONLY:\n"
                "{\n"
                '  "has_main_character": true,\n'
                '  "attach_character_anchor": false,\n'
                '  "use_end_frame": false,\n'
                '  "camera_height": "...",\n'
                '  "camera_angle": "...",\n'
                '  "lens_feel": "...",\n'
                '  "framing": "...",\n'
                '  "subject_screen_position": "...",\n'
                '  "body_pose": "...",\n'
                '  "facial_expression": "...",\n'
                '  "motion_timeline": ["0.0s-..."],\n'
                '  "camera_motion": "One continuous shot, no cuts: ...",\n'
                '  "action_prompt": "One continuous shot, no cuts. ...",\n'
                '  "start_frame_edit_prompt": "...",\n'
                '  "end_frame_edit_prompt": ""\n'
                "}"
            ),
            image_paths=[Path(shot["orig_strip"])],
            temperature=0.2,
        )
        shot["cinematography"] = {
            k: analysis.get(k, "")
            for k in (
                "camera_height", "camera_angle", "lens_feel", "framing",
                "subject_screen_position", "body_pose", "facial_expression", "motion_timeline",
            )
        }
        # Enforce brief checks for end-frame guidance: continuous journey + 0.90-1.10x ratio
        if not (bool(analysis.get("use_end_frame", False)) and is_cont and retime_ok):
            analysis["use_end_frame"] = False
        shot["veo_duration_sec"] = veo_dur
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
    vertex_client: Any,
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
    gemini: Any,
    run_dir: Path,
    vertex_client: Any = None,
) -> dict[str, Any]:
    """Generate original-derived character anchor + Nano Banana 3 keyframes with fail-closed QA."""
    kf_dir = run_dir / "clone_keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    aspect_ratio = manifest["aspect_ratio"]
    style_desc = manifest["style_desc"]
    world_bible = manifest["world_bible"]
    shots = manifest["shots"]
    anchor_cfg = manifest.get("character_anchor", {})

    # 1. Original-derived Canonical Character Anchor (generated ONLY if at least one shot attaches it for continuity)
    needs_anchor = any(bool(s.get("analysis", {}).get("attach_character_anchor", False)) for s in shots)
    char_anchor_path: Path | None = None
    if needs_anchor:
        orig_anchor_str = anchor_cfg.get("original_frame_path")
        if orig_anchor_str and Path(orig_anchor_str).exists():
            anchor_src = Path(orig_anchor_str)
        else:
            anchor_sid = int(world_bible.get("best_anchor_shot_id") or 1)
            anchor_src = next(
                (Path(s["orig_start"]) for s in shots if s["id"] == anchor_sid),
                Path(shots[0]["orig_start"]),
            )
        anchor_prompt = anchor_cfg.get("edit_prompt") or (
            f"Re-render Image 1 in {style_desc}. {_RESTYLE_LOCK_CLAUSE} "
            f"Preserve the exact character identity ({world_bible.get('main_subject', '')}), "
            "remove all burned-in captions, subtitles, emojis, and text overlays cleanly, and keep exact pose/framing."
        )
        anchor_fp = _fingerprint_inputs(
            {
                "model": settings.vertex_nano_banana_model,
                "location": settings.vertex_global_location,
                "aspect_ratio": aspect_ratio,
                "prompt": anchor_prompt,
            },
            file_paths=[anchor_src],
        )
        char_anchor_path = kf_dir / f"character_anchor_{anchor_fp}.png"
        if not char_anchor_path.exists():
            _render_nano_banana_frame(
                step_key=f"clone_character_anchor_{anchor_fp}",
                stage="Clone Stage 3a: Original-Derived Character Anchor (Nano Banana 3)",
                prompt=anchor_prompt,
                image_paths=[anchor_src],
                out_path=char_anchor_path,
                aspect_ratio=aspect_ratio,
                backend=backend,
                vertex_client=vertex_client,
            )
        manifest["character_anchor_path"] = str(char_anchor_path)
        manifest["character_anchor_fingerprint"] = anchor_fp
    else:
        manifest["character_anchor_path"] = None
        manifest["character_anchor_fingerprint"] = None

    # 2. Per-shot Start & Optional End Frames
    for shot in shots:
        sid = shot["id"]
        ana = shot["analysis"]
        attach_anchor = bool(ana.get("attach_character_anchor", False)) and char_anchor_path is not None
        use_end = bool(ana.get("use_end_frame", False))
        dur = float(shot["duration_sec"])
        if use_end:
            veo_dur = int(shot.get("veo_duration_sec") or choose_veo_duration(dur, settings.vertex_veo_model))
            retime = compute_retime_check(dur, float(veo_dur))
            if not retime["within_cap"]:
                use_end = False
                ana["use_end_frame"] = False

        refs_start = [Path(shot["orig_start"])] + ([char_anchor_path] if attach_anchor and char_anchor_path else [])
        identity_clause = (
            f"Image 2 is the canonical character identity anchor ({world_bible.get('main_subject', '')}): "
            "preserve that exact person's face, beard, hair, clothing, and sneakers. "
            if attach_anchor else ""
        )
        start_prompt = (
            f"Re-render Image 1 in {style_desc}. {_RESTYLE_LOCK_CLAUSE} {identity_clause}"
            "Remove all burned-in captions, subtitles, emojis, and text overlays cleanly. "
            "Strictly preserve Image 1's exact camera angle, spatial layout, character pose, and object positions. "
            + str(ana.get("start_frame_edit_prompt", ""))
        ).strip()

        start_fp = _fingerprint_inputs(
            {
                "shot_id": sid,
                "start_frame": shot.get("start_frame"),
                "end_frame": shot.get("end_frame"),
                "model": settings.vertex_nano_banana_model,
                "location": settings.vertex_global_location,
                "aspect_ratio": aspect_ratio,
                "prompt": start_prompt,
            },
            file_paths=refs_start,
        )
        clone_start = kf_dir / f"shot_{sid:03d}_start_{start_fp}.png"
        if not clone_start.exists():
            _render_nano_banana_frame(
                step_key=f"clone_shot_{sid:03d}_start_{start_fp}",
                stage="Clone Stage 3b: Start Keyframe (Nano Banana 3)",
                prompt=start_prompt,
                image_paths=refs_start,
                out_path=clone_start,
                aspect_ratio=aspect_ratio,
                backend=backend,
                vertex_client=vertex_client,
            )
        shot["start_keyframe_fingerprint"] = start_fp

        # Fail-closed Layout, Identity & Style QA bound to exact image bytes (missing "pass" or style_pass=False MUST fail)
        kf_style_key = str(manifest.get("style_key") or DEFAULT_CLONE_STYLE_KEY)
        style_qa_q = _style_qa_clause(kf_style_key)
        kf_qa_fp = _fingerprint_inputs(
            {"start_fp": start_fp, "vision_model": settings.vertex_vision_model, "style_key": kf_style_key, "style_qa": True},
            file_paths=[Path(shot["orig_start"]), clone_start],
        )
        existing_kf_qa = shot.get("keyframe_qa")
        if (
            isinstance(existing_kf_qa, dict)
            and existing_kf_qa.get("qa_fingerprint") == kf_qa_fp
            and isinstance(existing_kf_qa.get("pass"), bool)
        ):
            qa = existing_kf_qa
        else:
            qa = _vision_json_call(
                vision_client=gemini,
                step_key=f"clone_shot_{sid:03d}_kf_qa_{kf_qa_fp}",
                stage="Clone Stage 3c: Keyframe Layout, Identity & Style QA (Vertex ADC)",
                prompt=(
                    "Compare Image 1 (original frame) and Image 2 (cloned re-rendered frame). "
                    "Verify: (1) camera angle, perspective, character identity/clothing, and major object positions match Image 1 "
                    "without crop, zoom, or reframe, "
                    "(2) all burned-in captions/text overlays are removed cleanly without artifacts, "
                    f"(3) {style_qa_q} "
                    'Return JSON ONLY: {"pass": true|false, "style_pass": true|false, "reason": "..."}'
                ),
                image_paths=[Path(shot["orig_start"]), clone_start],
                temperature=0.1,
            )
            qa["asset_fingerprint"] = start_fp
            qa["qa_fingerprint"] = kf_qa_fp
        qa_passed = _qa_passed(qa)
        shot["keyframe_qa"] = qa
        if not qa_passed:
            retry_est_usd = round(
                settings.cost_nano_banana_3_output + len(refs_start) * settings.cost_nano_banana_image_input,
                4,
            )
            can_afford_kf = (
                vertex_client is None
                or (google_exposure_usd(vertex_client.ledger) + retry_est_usd) <= settings.max_google_run_cost_usd
            )
            if not can_afford_kf:
                shot["needs_review"] = True
                shot["keyframe_qa_status"] = "FLAGGED_FOR_REVIEW_CAP"
            else:
                retry_reason = qa.get("reason", "missing pass, style mismatch, or layout mismatch") if isinstance(qa, dict) else "invalid QA"
                retry_prompt = f"{start_prompt} FIX PREVIOUS ISSUE: {retry_reason}"
                retry_kf_fp = _fingerprint_inputs(
                    {
                        "shot_id": sid,
                        "start_fp": start_fp,
                        "model": settings.vertex_nano_banana_model,
                        "aspect_ratio": aspect_ratio,
                        "prompt": retry_prompt,
                    },
                    file_paths=refs_start,
                )
                retry_start = kf_dir / f"shot_{sid:03d}_start_retry_{retry_kf_fp}.png"
                if not retry_start.exists():
                    _render_nano_banana_frame(
                        step_key=f"clone_shot_{sid:03d}_start_retry_{retry_kf_fp}",
                        stage="Clone Stage 3b: Start Keyframe Retry (Nano Banana 3)",
                        prompt=retry_prompt,
                        image_paths=refs_start,
                        out_path=retry_start,
                        aspect_ratio=aspect_ratio,
                        backend=backend,
                        vertex_client=vertex_client,
                    )
                clone_start = retry_start
                shot["start_keyframe_fingerprint"] = retry_kf_fp
                kf_retry_qa_fp = _fingerprint_inputs(
                    {"retry_kf_fp": retry_kf_fp, "vision_model": settings.vertex_vision_model, "style_key": kf_style_key, "style_qa": True},
                    file_paths=[Path(shot["orig_start"]), clone_start],
                )
                qa_retry = _vision_json_call(
                    vision_client=gemini,
                    step_key=f"clone_shot_{sid:03d}_kf_qa_retry_{kf_retry_qa_fp}",
                    stage="Clone Stage 3c: Keyframe Retry QA (Vertex ADC)",
                    prompt=(
                        "Compare Image 1 (original frame) and Image 2 (retried cloned frame). "
                        f"Verify layout/identity, caption removal, and: {style_qa_q} "
                        'Return JSON ONLY: {"pass": true|false, "style_pass": true|false, "reason": "..."}'
                    ),
                    image_paths=[Path(shot["orig_start"]), clone_start],
                    temperature=0.1,
                )
                qa_retry["asset_fingerprint"] = retry_kf_fp
                qa_retry["qa_fingerprint"] = kf_retry_qa_fp
                shot["keyframe_qa_retry"] = qa_retry
                if not _qa_passed(qa_retry):
                    shot["needs_review"] = True
                    shot["keyframe_qa_status"] = "FLAGGED_FOR_REVIEW"
                else:
                    shot["keyframe_qa_status"] = "PASSED_RETRY"
        else:
            shot["keyframe_qa_status"] = "PASSED"

        shot["clone_start"] = str(clone_start)

        if use_end:
            refs_end = [Path(shot["orig_end"])] + ([char_anchor_path] if attach_anchor and char_anchor_path else [])
            end_prompt = (
                f"Re-render Image 1 in {style_desc}. {_RESTYLE_LOCK_CLAUSE} {identity_clause}"
                "Remove all burned-in captions, subtitles, emojis, and text overlays cleanly. "
                "Strictly preserve Image 1's exact camera angle, spatial layout, and object positions. "
                + str(ana.get("end_frame_edit_prompt", ""))
            ).strip()
            end_fp = _fingerprint_inputs(
                {
                    "shot_id": sid,
                    "end_frame": shot.get("end_frame"),
                    "model": settings.vertex_nano_banana_model,
                    "location": settings.vertex_global_location,
                    "aspect_ratio": aspect_ratio,
                    "prompt": end_prompt,
                },
                file_paths=refs_end,
            )
            clone_end = kf_dir / f"shot_{sid:03d}_end_{end_fp}.png"
            if not clone_end.exists():
                _render_nano_banana_frame(
                    step_key=f"clone_shot_{sid:03d}_end_{end_fp}",
                    stage="Clone Stage 3d: End Keyframe (Nano Banana 3)",
                    prompt=end_prompt,
                    image_paths=refs_end,
                    out_path=clone_end,
                    aspect_ratio=aspect_ratio,
                    backend=backend,
                    vertex_client=vertex_client,
                )
            shot["end_keyframe_fingerprint"] = end_fp
            shot["clone_end"] = str(clone_end)
        else:
            shot["end_keyframe_fingerprint"] = None
            shot["clone_end"] = None

    (run_dir / "clone_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def find_best_in_point(
    raw_mp4: Path,
    orig_strip_path: Path,
    target_window_dur: float,
    *,
    use_end_frame: bool = False,
    step_sec: float = 0.15,
) -> dict[str, Any]:
    """Search for the best trim start (-ss) within raw_mp4 covering target_window_dur (retaining end state if end-frame guided)."""
    probed = probe_video(raw_mp4)
    raw_dur = float(probed["duration_sec"])
    win_dur = min(raw_dur, max(0.2, float(target_window_dur)))

    if use_end_frame:
        # Retain the end-frame state (and start-frame too when raw_dur / target_window_dur fits 0.90-1.10x)
        if RETIME_CAP_MIN <= (raw_dur / max(0.2, float(target_window_dur))) <= RETIME_CAP_MAX:
            return {
                "trim_start_sec": 0.0,
                "trim_end_sec": round(raw_dur, 3),
                "window_dur_sec": round(raw_dur, 3),
                "raw_duration_sec": round(raw_dur, 3),
                "retained_end_frame": True,
                "score": 1.0,
                "candidates": [{"trim_start_sec": 0.0, "score": 1.0}],
            }
        trim_ss = round(max(0.0, raw_dur - win_dur), 3)
        return {
            "trim_start_sec": trim_ss,
            "trim_end_sec": round(raw_dur, 3),
            "window_dur_sec": round(win_dur, 3),
            "raw_duration_sec": round(raw_dur, 3),
            "retained_end_frame": True,
            "score": 1.0,
            "candidates": [{"trim_start_sec": trim_ss, "score": 1.0}],
        }

    if not orig_strip_path.exists() or raw_dur <= win_dur + 0.05:
        return {
            "trim_start_sec": 0.0,
            "trim_end_sec": round(win_dur, 3),
            "window_dur_sec": round(win_dur, 3),
            "raw_duration_sec": round(raw_dur, 3),
            "retained_end_frame": False,
            "score": 0.0,
            "candidates": [{"trim_start_sec": 0.0, "score": 0.0}],
        }

    # Split 5-frame original strip into 5 grayscale + Canny edge panels + Farneback flow vectors
    cv2 = _require_cv2()
    ssim = _require_ssim()
    eval_size = (64, 114)  # (w, h)
    with Image.open(orig_strip_path) as st_im:
        st_rgb = st_im.convert("RGB")
        sw, sh = st_rgb.size
        panel_w = max(1, sw // 5)
        ref_grays: list[np.ndarray] = []
        ref_edges: list[np.ndarray] = []
        for i in range(5):
            crop = st_rgb.crop((i * panel_w, 0, (i + 1) * panel_w, sh)).resize(eval_size)
            gray = cv2.cvtColor(np.asarray(crop, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
            ref_grays.append(gray)
            ref_edges.append(cv2.Canny(gray, 50, 150))

    ref_flow_vecs: list[tuple[float, float, float]] = []
    for i in range(4):
        dx, dy, _, mag = _estimate_step_camera_motion(ref_grays[i], ref_grays[i + 1])
        ref_flow_vecs.append((dx, dy, mag))

    # Decode raw_mp4 densely (~10 fps at 64x114) once in memory for SSIM + Farneback sliding-window scoring
    sample_fps = 10.0
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(raw_mp4),
        "-vf", f"fps={sample_fps},scale=64:114",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    frame_bytes = 64 * 114 * 3
    n_samples = len(proc.stdout) // frame_bytes
    if n_samples < 5:
        return {
            "trim_start_sec": 0.0,
            "trim_end_sec": round(win_dur, 3),
            "window_dur_sec": round(win_dur, 3),
            "raw_duration_sec": round(raw_dur, 3),
            "retained_end_frame": False,
            "score": 0.0,
            "candidates": [{"trim_start_sec": 0.0, "score": 0.0}],
        }

    decoded_grays: list[np.ndarray] = []
    decoded_edges: list[np.ndarray] = []
    for i in range(n_samples):
        rgb = np.frombuffer(proc.stdout[i * frame_bytes:(i + 1) * frame_bytes], dtype=np.uint8).reshape((114, 64, 3))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        decoded_grays.append(gray)
        decoded_edges.append(cv2.Canny(gray, 50, 150))

    max_ss = max(0.0, raw_dur - win_dur)
    candidates: list[dict[str, float]] = []
    ss = 0.0
    while ss <= max_ss + 1e-6:
        sample_idxs = [
            min(n_samples - 1, max(0, int(round((ss + win_dur * (i / 4.0)) * sample_fps))))
            for i in range(5)
        ]
        # 1) Grayscale & edge SSIM (structural layout match, invariant to relighting shifts)
        gray_ssims = [
            float(ssim(decoded_grays[s_i], ref_grays[p_i], data_range=255))
            for p_i, s_i in enumerate(sample_idxs)
        ]
        edge_ssims = [
            float(ssim(decoded_edges[s_i], ref_edges[p_i], data_range=255))
            for p_i, s_i in enumerate(sample_idxs)
        ]
        layout_ssim = float(np.mean(gray_ssims))
        edge_ssim = float(np.mean(edge_ssims))

        # 2) Farneback optical flow direction & magnitude match against original window
        flow_matches: list[float] = []
        for i in range(4):
            c_dx, c_dy, _, c_mag = _estimate_step_camera_motion(
                decoded_grays[sample_idxs[i]], decoded_grays[sample_idxs[i + 1]]
            )
            r_dx, r_dy, r_mag = ref_flow_vecs[i]
            n_c = float(np.hypot(c_dx, c_dy))
            n_r = float(np.hypot(r_dx, r_dy))
            if n_r > 0.25 and n_c > 0.25:
                cos_align = ((c_dx * r_dx + c_dy * r_dy) / (n_c * n_r) + 1.0) / 2.0
            elif n_r <= 0.25 and n_c <= 0.25:
                cos_align = 1.0
            else:
                cos_align = 0.35
            mag_sim = 1.0 - min(1.0, abs(c_mag - r_mag) / max(0.5, r_mag, c_mag))
            flow_matches.append(0.65 * cos_align + 0.35 * mag_sim)
        flow_score = float(np.mean(flow_matches))

        score = round(0.45 * layout_ssim + 0.25 * edge_ssim + 0.30 * flow_score, 4)
        candidates.append(
            {
                "trim_start_sec": round(ss, 3),
                "score": score,
                "layout_ssim": round(layout_ssim, 4),
                "edge_ssim": round(edge_ssim, 4),
                "flow_score": round(flow_score, 4),
            }
        )
        ss += step_sec

    candidates.sort(key=lambda c: c["score"], reverse=True)
    best = candidates[0]
    return {
        "trim_start_sec": best["trim_start_sec"],
        "trim_end_sec": round(min(raw_dur, best["trim_start_sec"] + win_dur), 3),
        "window_dur_sec": round(win_dur, 3),
        "raw_duration_sec": round(raw_dur, 3),
        "retained_end_frame": False,
        "score": best["score"],
        "candidates": candidates[:5],
    }


def _run_retained_window_qa(
    *,
    shot: dict[str, Any],
    raw_mp4: Path,
    trim_start_sec: float,
    window_dur: float,
    vid_dir: Path,
    vision_client: Any,
    attempt_tag: str,
    vision_model: str = "",
    video_fingerprint: str = "",
    style_key: str = DEFAULT_CLONE_STYLE_KEY,
) -> dict[str, Any]:
    """Compare retained Veo slice [trim_start, trim_start + window_dur] against matching original window."""
    sid = shot["id"]
    trim_end = trim_start_sec + window_dur
    orig_dense = Path(shot["orig_dense_strip"]) if shot.get("orig_dense_strip") else None
    measured_cam = shot.get("measured_camera_motion") or {}
    cinema = shot.get("cinematography") or {}

    vqa_fp = _fingerprint_inputs(
        {
            "shot_id": sid,
            "attempt_tag": attempt_tag,
            "trim_start_sec": round(trim_start_sec, 3),
            "window_dur": round(window_dur, 3),
            "vision_model": vision_model,
            "style_key": style_key,
            "style_qa": True,
            "measured_cam": measured_cam,
        },
        file_paths=[raw_mp4, Path(shot["orig_strip"])] + ([orig_dense] if orig_dense and orig_dense.exists() else []),
    )

    clone_5strip = vid_dir / f"shot_{sid:03d}_{attempt_tag}_{vqa_fp}_5strip.png"
    _extract_strip_window(
        raw_mp4, trim_start_sec, trim_end, clone_5strip, num_frames=5, prefix=f"s{sid}_{attempt_tag}_{vqa_fp}_5"
    )

    imgs = [Path(shot["orig_strip"]), clone_5strip]
    dense_note = ""
    if orig_dense and orig_dense.exists():
        clone_dense = vid_dir / f"shot_{sid:03d}_{attempt_tag}_{vqa_fp}_dense.png"
        _extract_strip_window(
            raw_mp4,
            trim_start_sec + window_dur * 0.08,
            trim_start_sec + window_dur * 0.92,
            clone_dense,
            num_frames=7,
            prefix=f"s{sid}_{attempt_tag}_{vqa_fp}_d",
        )
        imgs.extend([orig_dense, clone_dense])
        dense_note = (
            " Image 3 is the ORIGINAL 7-frame dense action strip and Image 4 is the AI CLONED 7-frame dense action strip."
        )

    expected_motion_clause = (
        f" Expected original camera motion: {measured_cam['motion_summary']}."
        if measured_cam.get("status", "OK") != "UNAVAILABLE" and measured_cam.get("motion_summary")
        else ""
    )
    expected_cinema_clause = (
        f" Expected framing/pose: height={cinema.get('camera_height', '')}, "
        f"angle={cinema.get('camera_angle', '')}, pose={cinema.get('body_pose', '')}."
        if cinema else ""
    )
    style_qa_q = _style_qa_clause(style_key)

    qa = _vision_json_call(
        vision_client=vision_client,
        step_key=f"clone_shot_{sid:03d}_vid_qa_{attempt_tag}_{vqa_fp}",
        stage="Clone Stage 4b: Retained-Window 5-Frame + Dense Action + Style QA (Vertex ADC)",
        prompt=(
            f"Compare the retained Veo window [{trim_start_sec:.2f}s, {trim_end:.2f}s] (span {window_dur:.2f}s) "
            f"against the matching ORIGINAL window ({shot.get('test_id', sid)}). "
            "Image 1 is the ORIGINAL 5-frame strip. Image 2 is the AI CLONED 5-frame strip."
            f"{dense_note}{expected_motion_clause}{expected_cinema_clause} "
            f"Action cue tolerance is ~{ACTION_CUE_TOLERANCE_SEC:.1f}s. Verify: "
            "(1) camera path, pan/tilt/zoom direction & speed match Image 1 and expected camera motion without cuts, "
            "(2) main action cues, subject screen position, and body pose align within 0.3s, "
            "(3) character identity/props remain coherent without severe glitches, brand text, or captions, "
            f"(4) {style_qa_q} "
            'Return JSON ONLY: {"pass": true|false, "style_pass": true|false, "cue_offset_sec": 0.0, '
            '"diagnosis": "ok"|"timing_shift"|"bad_still"|"prompt_drift"|"last_frame_artifact"|"style_drift", "reason": "..."}'
        ),
        image_paths=imgs,
        temperature=0.1,
    )
    if not isinstance(qa, dict):
        qa = {"pass": False, "style_pass": False, "diagnosis": "prompt_drift", "reason": "Non-dict QA output"}
    qa["passed"] = _qa_passed(qa)
    qa["video_fingerprint"] = video_fingerprint
    qa["qa_fingerprint"] = vqa_fp
    qa["evaluated_window"] = [round(trim_start_sec, 3), round(trim_end, 3)]
    return qa


def generate_clone_videos(
    *,
    manifest: dict[str, Any],
    backend: str,
    settings: Settings,
    gemini: Any,
    veo: VeoClient | None,
    run_dir: Path,
    vertex_client: Any = None,
) -> dict[str, Any]:
    """Generate Veo 3.1 Fast clips, run in-point search + retained-window QA, shift trim first, then max 1 diagnosed retry."""
    if backend != "vertex":
        raise ValueError(
            f"Clone Mode routes ONLY through Vertex AI (got backend='{backend}'). "
            "fal, Kling, H3 Max, and LTX are disabled for Clone Mode."
        )
    if veo is None:
        raise RuntimeError("vertex backend selected but VeoClient is not initialized")

    vid_dir = run_dir / "clone_videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    kf_dir = run_dir / "clone_keyframes"
    aspect_ratio = manifest["aspect_ratio"]
    run_style_key = str(manifest.get("style_key") or DEFAULT_CLONE_STYLE_KEY)
    style_desc = manifest.get("style_desc") or _resolve_style_desc(run_style_key)

    for shot in manifest["shots"]:
        sid = shot["id"]
        # Block Veo generation if keyframe QA failed or is missing
        kf_qa = shot.get("keyframe_qa")
        kf_retry = shot.get("keyframe_qa_retry")
        kf_ok = _qa_passed(kf_qa) or _qa_passed(kf_retry)
        if not kf_ok:
            raise ValueError(
                f"Shot {sid}: Veo generation BLOCKED because keyframe_qa is missing or failed "
                f"(status={shot.get('keyframe_qa_status')})."
            )

        target_dur = float(shot["duration_sec"])
        retained_dur = float(shot.get("retained_source_dur_sec") or target_dur)
        veo_req_dur = float(shot.get("veo_duration_sec") or choose_veo_duration(target_dur, settings.vertex_veo_model))
        shot_aspect = str(shot.get("veo_aspect_ratio") or aspect_ratio)
        ana = shot["analysis"]
        use_end = bool(ana.get("use_end_frame", False))
        start_img = Path(shot["clone_start"])
        end_img = Path(shot["clone_end"]) if (use_end and shot.get("clone_end")) else None

        measured_cam = shot.get("measured_camera_motion") or {}
        measured_clause = (
            f" {measured_cam['motion_summary']}."
            if (
                measured_cam.get("status", "OK") != "UNAVAILABLE"
                and measured_cam.get("motion_summary")
                and measured_cam["motion_summary"] not in str(ana.get("action_prompt", ""))
            )
            else ""
        )
        veo_style_clause = (
            f"Style: {style_desc}."
            if run_style_key == "clone_photoreal"
            else _VEO_3D_STYLE_SENTENCE
        )
        prompt = (
            f"One continuous shot, no cuts. {ana.get('action_prompt', '')}{measured_clause} "
            f"Camera: {ana.get('camera_motion', 'match reference')}. "
            f"{veo_style_clause}"
        ).strip()

        veo_inputs = [start_img] + ([end_img] if end_img is not None else [])
        veo_fp = _fingerprint_inputs(
            {
                "shot_id": sid,
                "start_frame": shot.get("start_frame"),
                "end_frame": shot.get("end_frame"),
                "model": settings.vertex_veo_model,
                "location": settings.vertex_veo_location,
                "aspect_ratio": shot_aspect,
                "duration_sec": veo_req_dur,
                "resolution": "720p",
                "generateAudio": False,
                "prompt": prompt,
            },
            file_paths=veo_inputs,
        )
        raw_mp4 = vid_dir / f"shot_{sid:03d}_raw_{veo_fp}.mp4"
        if not raw_mp4.exists():
            veo.generate_video(
                step_key=f"clone_shot_{sid:03d}_veo_{veo_fp}",
                stage="Clone Stage 4: Veo 3.1 Fast (Vertex AI us-central1)",
                prompt=prompt,
                start_image_path=start_img,
                end_image_path=end_img,
                out_path=raw_mp4,
                aspect_ratio=shot_aspect,
                duration_sec=veo_req_dur,
            )
        shot["video_fingerprint"] = veo_fp

        # In-point search + retained-window QA
        in_point = find_best_in_point(
            raw_mp4, Path(shot["orig_strip"]), retained_dur, use_end_frame=use_end
        )
        trim_ss = float(in_point["trim_start_sec"])
        raw_dur = float(in_point["raw_duration_sec"])
        qa = _run_retained_window_qa(
            shot=shot,
            raw_mp4=raw_mp4,
            trim_start_sec=trim_ss,
            window_dur=in_point["window_dur_sec"],
            vid_dir=vid_dir,
            vision_client=gemini,
            attempt_tag="try0",
            vision_model=settings.vertex_vision_model,
            video_fingerprint=veo_fp,
            style_key=run_style_key,
        )

        # 1) Shift trim locally ($0) before any re-spend if cue offset or timing_shift diagnosed
        if not qa["passed"] and not use_end:
            cue_offset = float(qa.get("cue_offset_sec") or 0.0)
            alt_ss: float | None = None
            if qa.get("diagnosis") == "timing_shift" or abs(cue_offset) > ACTION_CUE_TOLERANCE_SEC:
                shifted = max(0.0, min(max(0.0, raw_dur - retained_dur), trim_ss + cue_offset))
                if abs(shifted - trim_ss) >= 0.15:
                    alt_ss = round(shifted, 3)
            if alt_ss is None:
                for cand in in_point.get("candidates", [])[1:]:
                    if abs(float(cand["trim_start_sec"]) - trim_ss) >= 0.25:
                        alt_ss = float(cand["trim_start_sec"])
                        break
            if alt_ss is not None:
                qa_shift = _run_retained_window_qa(
                    shot=shot,
                    raw_mp4=raw_mp4,
                    trim_start_sec=alt_ss,
                    window_dur=in_point["window_dur_sec"],
                    vid_dir=vid_dir,
                    vision_client=gemini,
                    attempt_tag="trimshift",
                    vision_model=settings.vertex_vision_model,
                    video_fingerprint=veo_fp,
                    style_key=run_style_key,
                )
                shot["trim_shift_qa"] = qa_shift
                if qa_shift["passed"]:
                    trim_ss = alt_ss
                    in_point["trim_start_sec"] = alt_ss
                    in_point["trim_end_sec"] = round(min(raw_dur, alt_ss + in_point["window_dur_sec"]), 3)
                    qa = qa_shift

        # 2) At most ONE diagnosed retry inside Google spend cap, else flag for review
        if not qa["passed"]:
            diagnosis = str(qa.get("diagnosis") or "prompt_drift")
            est_retry_usd = round(veo_req_dur * settings.cost_veo_per_sec, 4)
            if diagnosis == "bad_still" and vertex_client is not None:
                n_ref_imgs = 2 if (ana.get("attach_character_anchor") and manifest.get("character_anchor_path")) else 1
                est_retry_usd = round(
                    est_retry_usd + settings.cost_nano_banana_3_output + n_ref_imgs * settings.cost_nano_banana_image_input,
                    4,
                )
            can_afford = (google_exposure_usd(veo.ledger) + est_retry_usd) <= settings.max_google_run_cost_usd
            if can_afford:
                retry_start = start_img
                retry_end = end_img
                retry_prompt = prompt

                if diagnosis == "bad_still" and vertex_client is not None:
                    refs = [Path(shot["orig_start"])]
                    anchor_p = manifest.get("character_anchor_path")
                    attach_diag_anchor = bool(ana.get("attach_character_anchor") and anchor_p and Path(anchor_p).exists())
                    if attach_diag_anchor:
                        refs.append(Path(anchor_p))
                    wb = manifest.get("world_bible", {})
                    diag_identity_clause = (
                        f"Image 2 is the canonical character identity anchor ({wb.get('main_subject', '')}): "
                        "preserve that exact person's face, beard, hair, clothing, and sneakers. "
                        if attach_diag_anchor else ""
                    )
                    diag_still_prompt = (
                        f"Re-render Image 1 in {style_desc}. {_RESTYLE_LOCK_CLAUSE} {diag_identity_clause}"
                        "Remove all burned-in captions, subtitles, emojis, and text overlays cleanly. "
                        "Strictly preserve Image 1's exact camera angle, spatial layout, character pose, and object positions. "
                        f"FIX DIAGNOSED ISSUE: {qa.get('reason', '')}. "
                        + str(ana.get("start_frame_edit_prompt", ""))
                    ).strip()
                    diag_fp = _fingerprint_inputs(
                        {
                            "shot_id": sid,
                            "veo_fp": veo_fp,
                            "model": settings.vertex_nano_banana_model,
                            "aspect_ratio": shot_aspect,
                            "prompt": diag_still_prompt,
                        },
                        file_paths=refs,
                    )
                    fixed_still = kf_dir / f"shot_{sid:03d}_start_diagfix_{diag_fp}.png"
                    if not fixed_still.exists():
                        _render_nano_banana_frame(
                            step_key=f"clone_shot_{sid:03d}_start_diagfix_{diag_fp}",
                            stage="Clone Stage 4c: Diagnosed Still Fix (Nano Banana 3)",
                            prompt=diag_still_prompt,
                            image_paths=refs,
                            out_path=fixed_still,
                            aspect_ratio=shot_aspect,
                            backend=backend,
                            vertex_client=vertex_client,
                        )
                    retry_start = fixed_still
                    shot["clone_start"] = str(fixed_still)
                    shot["start_keyframe_fingerprint"] = diag_fp
                elif diagnosis == "last_frame_artifact":
                    retry_end = None
                    use_end = False
                    ana["use_end_frame"] = False
                    shot["clone_end"] = None
                else:  # prompt_drift
                    retry_prompt = f"{prompt} FIX ACTION/CAMERA ALIGNMENT: {qa.get('reason', '')}"

                retry_inputs = [retry_start] + ([retry_end] if retry_end is not None else [])
                retry_veo_fp = _fingerprint_inputs(
                    {
                        "shot_id": sid,
                        "prev_veo_fp": veo_fp,
                        "diagnosis": diagnosis,
                        "model": settings.vertex_veo_model,
                        "aspect_ratio": shot_aspect,
                        "duration_sec": veo_req_dur,
                        "resolution": "720p",
                        "generateAudio": False,
                        "prompt": retry_prompt,
                    },
                    file_paths=retry_inputs,
                )
                retry_mp4 = vid_dir / f"shot_{sid:03d}_retry_{retry_veo_fp}.mp4"
                if not retry_mp4.exists():
                    veo.generate_video(
                        step_key=f"clone_shot_{sid:03d}_veo_retry_{retry_veo_fp}",
                        stage=f"Clone Stage 4c: Diagnosed Veo Retry ({diagnosis})",
                        prompt=retry_prompt,
                        start_image_path=retry_start,
                        end_image_path=retry_end,
                        out_path=retry_mp4,
                        aspect_ratio=shot_aspect,
                        duration_sec=veo_req_dur,
                    )
                raw_mp4 = retry_mp4
                shot["video_fingerprint"] = retry_veo_fp
                in_point = find_best_in_point(
                    raw_mp4, Path(shot["orig_strip"]), retained_dur, use_end_frame=use_end
                )
                trim_ss = float(in_point["trim_start_sec"])
                qa = _run_retained_window_qa(
                    shot=shot,
                    raw_mp4=raw_mp4,
                    trim_start_sec=trim_ss,
                    window_dur=in_point["window_dur_sec"],
                    vid_dir=vid_dir,
                    vision_client=gemini,
                    attempt_tag="retry",
                    vision_model=settings.vertex_vision_model,
                    video_fingerprint=retry_veo_fp,
                    style_key=run_style_key,
                )
                shot["qa_status"] = "PASSED_DIAGNOSED_RETRY" if qa["passed"] else "FLAGGED_FOR_REVIEW"
                shot["needs_review"] = not qa["passed"]
            else:
                shot["qa_status"] = "FLAGGED_FOR_REVIEW_CAP"
                shot["needs_review"] = True
        else:
            shot["qa_status"] = "PASSED"
            shot["needs_review"] = False

        retime_check = compute_retime_check(float(in_point["window_dur_sec"]), target_dur)
        shot["retime_check"] = retime_check
        if not retime_check["within_cap"]:
            shot["qa_status"] = "FLAGGED_RETIME_OUTSIDE_CAP"
            shot["needs_review"] = True

        shot["raw_video_path"] = str(raw_mp4)
        shot["probed_video"] = probe_video(raw_mp4)
        shot["in_point_search"] = in_point
        shot["video_qa"] = qa

    (run_dir / "clone_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _build_matched_original_windows(
    *,
    manifest: dict[str, Any],
    norm_dir: Path,
    w: int,
    h: int,
    fps: int,
) -> Path:
    """Extract and concatenate ONLY the matching original windows for fair side-by-side comparison."""
    src = Path(manifest["source_video"])
    _validate_source_video_path(src)
    orig_parts: list[str] = []
    for shot in manifest["shots"]:
        sid = shot["id"]
        s_sec = float(shot["start_sec"])
        dur = float(shot["duration_sec"])
        part = norm_dir / f"orig_win_{sid:03d}.mp4"
        vf = (
            f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps={fps},format=yuv420p"
        )
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-ss", f"{s_sec:.3f}", "-t", f"{dur:.3f}",
                "-i", str(src),
                "-vf", vf, "-an",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                str(part),
            ],
            capture_output=True,
            check=True,
        )
        orig_parts.append(f"file '{part.resolve().as_posix()}'")

    orig_concat = norm_dir / "orig_matched_concat.txt"
    orig_concat.write_text("\n".join(orig_parts), encoding="utf-8")
    orig_matched = norm_dir / "orig_matched_windows.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(orig_concat), "-c", "copy", str(orig_matched)],
        capture_output=True,
        check=True,
    )
    return orig_matched


def assemble_cloned_video(
    *,
    manifest: dict[str, Any],
    run_dir: Path,
    side_by_side: bool = False,
    keep_audio: bool = False,
    compare_right_video: Path | None = None,
) -> dict[str, Any]:
    """Apply in-point (-ss/-t) trim, validate 0.90-1.10x retime without clamping, concat, and build matched side-by-side."""
    del keep_audio  # Original audio is never muxed into cloned output; ElevenLabs narration comes from clone_audio
    w, h = int(manifest["width"]), int(manifest["height"])
    fps = int(round(float(manifest["fps"]))) or 30
    norm_dir = run_dir / "clone_normalized"
    norm_dir.mkdir(parents=True, exist_ok=True)

    concat_list = norm_dir / "concat.txt"
    lines: list[str] = []
    clip_paths: list[Path] = []
    cuts: list[float] = []
    cum_t = 0.0

    for shot in manifest["shots"]:
        sid = shot["id"]
        # Strict fail-closed QA gate: failed or missing QA (including style_pass=False) MUST BLOCK assembly
        kf_qa = shot.get("keyframe_qa")
        kf_retry = shot.get("keyframe_qa_retry")
        kf_ok = _qa_passed(kf_qa) or _qa_passed(kf_retry)
        if not kf_ok:
            raise ValueError(
                f"Shot {sid}: assembly BLOCKED because keyframe_qa is missing or failed "
                f"(status={shot.get('keyframe_qa_status')})."
            )
        vid_qa = shot.get("video_qa")
        if not _qa_passed(vid_qa) or shot.get("needs_review"):
            raise ValueError(
                f"Shot {sid}: assembly BLOCKED because video_qa is missing, failed, or flagged for review "
                f"(qa_status={shot.get('qa_status')})."
            )

        target_dur = float(shot["duration_sec"])
        raw_mp4 = Path(shot["raw_video_path"])
        raw_dur = float(shot["probed_video"]["duration_sec"])
        use_end = bool(shot.get("clone_end"))

        in_point = shot.get("in_point_search") or {}
        trim_ss = float(in_point.get("trim_start_sec", 0.0))
        clip_win_dur = float(in_point.get("window_dur_sec") or (raw_dur if use_end else min(raw_dur, target_dur)))

        retime = compute_retime_check(clip_win_dur, target_dur)
        shot["assembly_retime"] = retime
        if not retime["within_cap"]:
            shot["needs_review"] = True
            raise ValueError(
                f"Shot {sid}: retime ratio {retime['retime_ratio']} ({clip_win_dur:.3f}s / {target_dur:.3f}s) "
                f"is outside [{RETIME_CAP_MIN}, {RETIME_CAP_MAX}]. Refusing silent clamp; flagged for review."
            )

        pts_factor = target_dur / clip_win_dur
        setpts_clause = f"setpts={pts_factor:.6f}*(PTS-STARTPTS)," if abs(pts_factor - 1.0) > 0.002 else "setpts=PTS-STARTPTS,"
        vf = (
            f"{setpts_clause}"
            f"scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},fps={fps},format=yuv420p"
        )

        norm_mp4 = norm_dir / f"shot_{sid:03d}.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-ss", f"{trim_ss:.3f}", "-t", f"{clip_win_dur:.3f}",
                "-i", str(raw_mp4),
                "-vf", vf, "-an",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                str(norm_mp4),
            ],
            capture_output=True,
            check=True,
        )
        lines.append(f"file '{norm_mp4.resolve().as_posix()}'")
        clip_paths.append(norm_mp4)
        cum_t = round(cum_t + target_dur, 4)
        cuts.append(cum_t)

    concat_list.write_text("\n".join(lines), encoding="utf-8")
    final_mp4 = run_dir / "cloned_output_silent.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(final_mp4)],
        capture_output=True,
        check=True,
    )

    out: dict[str, Any] = {
        "cloned_mp4": str(final_mp4),
        "clip_paths": [str(p) for p in clip_paths],
        "cuts": cuts[:-1] if len(cuts) > 1 else [],
    }

    if side_by_side or compare_right_video is not None:
        sbs_info = build_side_by_side_comparison(
            manifest=manifest,
            run_dir=run_dir,
            right_panel_video=compare_right_video or final_mp4,
        )
        out.update(sbs_info)

    (run_dir / "clone_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def build_side_by_side_comparison(
    *,
    manifest: dict[str, Any],
    run_dir: Path,
    right_panel_video: Path,
) -> dict[str, Any]:
    """Render ORIGINAL (MATCHED) | AI CLONE side-by-side comparison from matching original windows."""
    w, h = int(manifest["width"]), int(manifest["height"])
    fps = int(round(float(manifest["fps"]))) or 30
    norm_dir = run_dir / "clone_normalized"
    norm_dir.mkdir(parents=True, exist_ok=True)
    comp_mp4 = run_dir / "comparison_side_by_side.mp4"
    orig_matched = _build_matched_original_windows(
        manifest=manifest, norm_dir=norm_dir, w=w, h=h, fps=fps
    )
    # right_panel_video is comparison-only and is NEVER a generation input
    right_panel = Path(right_panel_video)
    if not right_panel.exists():
        raise FileNotFoundError(f"Comparison right-panel video not found: {right_panel}")

    vf_comp = (
        f"[0:v]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
        "drawtext=text='ORIGINAL (MATCHED)':x=(w-text_w)/2:y=28:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=10[left];"
        f"[1:v]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
        "drawtext=text='AI CLONE':x=(w-text_w)/2:y=28:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=10[right];"
        "[left][right]hstack=inputs=2[v]"
    )
    orig_info = probe_video(orig_matched)
    matched_dur = float(orig_info["duration_sec"])
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(orig_matched), "-i", str(right_panel),
            "-filter_complex", vf_comp,
            "-map", "[v]", "-map", "1:a?",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-c:a", "aac", "-t", f"{matched_dur:.3f}",
            str(comp_mp4),
        ],
        capture_output=True,
        check=True,
    )
    return {
        "comparison_mp4": str(comp_mp4),
        "original_matched_mp4": str(orig_matched),
        "comparison_right_panel": str(right_panel),
    }


def dry_run_clone_cost(manifest: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Print per-shot Vertex Nano Banana 3 + Veo 3.1 Fast cost estimate without spending on generation."""
    shots = manifest["shots"]
    needs_anchor = any(bool(s.get("analysis", {}).get("attach_character_anchor", False)) for s in shots)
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
        else:
            veo_dur = choose_veo_duration(dur, settings.vertex_veo_model)
        if use_end:
            retime = compute_retime_check(dur, float(veo_dur))
            if not retime["within_cap"]:
                use_end = False
        n_kf = 2 if use_end else 1
        n_inputs = 2 if bool(s.get("analysis", {}).get("attach_character_anchor", False)) else 1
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


def _extract_eval_comparison_frame(video_path: Path, timestamp_sec: float, out_path: Path) -> Path:
    """Extract an evaluation-only comparison frame from --compare-clone (NEVER a generation input)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-ss", f"{max(0.0, timestamp_sec):.3f}",
            "-i", str(video_path), "-frames:v", "1", "-q:v", "2", str(out_path),
        ],
        capture_output=True,
        check=True,
    )
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to extract evaluation comparison frame at {timestamp_sec:.3f}s from {video_path}")
    return out_path


def _stitch_labeled_contact_sheet(
    panels: list[tuple[str, Path]],
    out_path: Path,
) -> Path:
    """Stitch [original | zackd_clone | semi_realistic_cgi | clone_photoreal | optional eval clone] contact sheet."""
    from PIL import ImageDraw, ImageFont

    with Image.open(panels[0][1]) as base_im:
        w0, h0 = base_im.size
    header_h = 36
    canvas = Image.new("RGB", (w0 * len(panels), h0 + header_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, (label, panel_path) in enumerate(panels):
        with Image.open(panel_path) as im:
            rgb = im.convert("RGB")
            if rgb.size != (w0, h0):
                rgb = rgb.resize((w0, h0), Image.Resampling.LANCZOS)
        x0 = idx * w0
        canvas.paste(rgb, (x0, header_h))
        draw.text((x0 + 12, 10), label, fill=(240, 244, 248), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Saved style contact sheet is missing or empty: {out_path}")
    return out_path


def plan_style_test(
    *,
    source_video: Path,
    run_dir: Path,
    compare_clone: Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Zero-Veo, zero-spend style-test planner for f468 (T5) and f253 (T3) across 3 style keys."""
    _validate_source_video_path(source_video)
    if not source_video.exists():
        raise FileNotFoundError(f"Source video not found: {source_video}")
    if compare_clone is not None and not compare_clone.exists():
        raise FileNotFoundError(f"Comparison clone video not found: {compare_clone}")

    cfg = settings or Settings()
    probe = probe_video_exact(source_video)
    fps_num = int(probe["fps_num"])
    fps_den = int(probe["fps_den"])
    total_frames = int(probe["total_frames"])
    aspect_ratio = probe.get("aspect_ratio") or _detect_aspect_ratio(int(probe["width"]), int(probe["height"]))

    style_dir = run_dir / "style_test"
    style_dir.mkdir(parents=True, exist_ok=True)

    spec_by_id = {s["test_id"]: s for s in PILOT_SHOT_SPECS}
    target_specs = [
        {"test_id": "T5", "target_frame": 468, "label": "bottle_start"},
        {"test_id": "T3", "target_frame": 253, "label": "tilt_up_start"},
    ]
    extract_indices = [
        min(max(0, total_frames - 1), t["target_frame"]) for t in target_specs
    ]
    frame_map = _extract_frames_single_pass(source_video, extract_indices, style_dir)
    _cleanup_temp_files(style_dir)

    frames_plan: list[dict[str, Any]] = []
    total_output_usd = 0.0
    total_input_usd = 0.0
    per_frame_output_usd = round(len(STYLE_TEST_KEYS) * cfg.cost_nano_banana_3_output, 4)
    per_frame_input_usd = round(len(STYLE_TEST_KEYS) * cfg.cost_nano_banana_image_input, 4)

    for t_info, f_idx in zip(target_specs, extract_indices):
        tid = t_info["test_id"]
        orig_png = style_dir / f"orig_{tid}_f{f_idx:06d}.png"
        if not orig_png.exists():
            frame_map[f_idx].save(orig_png)
        if not orig_png.exists() or orig_png.stat().st_size == 0:
            raise RuntimeError(f"Extracted style-test PNG missing or empty: {orig_png}")

        base_edit_prompt = str(spec_by_id[tid]["start_frame_edit_prompt"]).strip()
        variants: list[dict[str, Any]] = []
        for s_key in STYLE_TEST_KEYS:
            style_desc = _resolve_style_desc(s_key)
            prompt = (
                f"Re-render Image 1 in {style_desc}. {_RESTYLE_LOCK_CLAUSE} "
                "Remove all burned-in captions, subtitles, emojis, and text overlays cleanly. "
                "Strictly preserve Image 1's exact camera angle, spatial layout, character pose, and object positions. "
                f"{base_edit_prompt}"
            ).strip()
            fp = _fingerprint_inputs(
                {
                    "test_id": tid,
                    "frame_index": f_idx,
                    "style_key": s_key,
                    "model": cfg.vertex_nano_banana_model,
                    "location": cfg.vertex_global_location,
                    "aspect_ratio": aspect_ratio,
                    "prompt": prompt,
                },
                file_paths=[orig_png],
            )
            out_png = style_dir / f"{tid}_f{f_idx:06d}_{s_key}_{fp}.png"
            variants.append(
                {
                    "style_key": s_key,
                    "style_wrapper": style_desc,
                    "prompt": prompt,
                    "fingerprint": fp,
                    "step_key": f"style_test_{tid}_f{f_idx:06d}_{s_key}_{fp}",
                    "image_paths": [str(orig_png)],
                    "output_path": str(out_png),
                }
            )

        total_output_usd = round(total_output_usd + per_frame_output_usd, 4)
        total_input_usd = round(total_input_usd + per_frame_input_usd, 4)
        frames_plan.append(
            {
                "frame_id": f"{tid}_f{f_idx}",
                "test_id": tid,
                "label": t_info["label"],
                "frame_index": f_idx,
                "timestamp_sec": _frame_to_sec(f_idx, fps_num, fps_den),
                "original_frame_path": str(orig_png),
                "generation_inputs": [str(orig_png)],
                "variants": variants,
                "contact_sheet_path": str(style_dir / f"style_contact_sheet_{tid}_f{f_idx:06d}.png"),
                "cost_estimate_usd": {
                    "variants_count": len(variants),
                    "nano_banana_1k_output_usd": per_frame_output_usd,
                    "nano_banana_image_input_usd": per_frame_input_usd,
                    "frame_total_est_usd": round(per_frame_output_usd + per_frame_input_usd, 4),
                    "veo_calls": 0,
                },
            }
        )

    total_est_usd = round(total_output_usd + total_input_usd, 4)
    plan: dict[str, Any] = {
        "mode": "style_test",
        "plan_only": True,
        "paid_calls_executed": 0,
        "veo_calls": 0,
        "provider": "vertex_ai_only",
        "model": cfg.vertex_nano_banana_model,
        "style_keys": list(STYLE_TEST_KEYS),
        "source_video": {
            "path": str(source_video),
            "width": int(probe["width"]),
            "height": int(probe["height"]),
            "aspect_ratio": aspect_ratio,
            "timebase": probe["r_frame_rate"],
            "fps_num": fps_num,
            "fps_den": fps_den,
            "total_frames": total_frames,
        },
        "evaluation_only_compare_clone": str(compare_clone) if compare_clone is not None else None,
        "compare_clone_is_generation_input": False,
        "frames": frames_plan,
        "cost_summary_usd": {
            "frames_count": len(frames_plan),
            "variants_per_frame": len(STYLE_TEST_KEYS),
            "total_stills_count": len(frames_plan) * len(STYLE_TEST_KEYS),
            "per_frame_output_usd": per_frame_output_usd,
            "per_frame_input_usd": per_frame_input_usd,
            "per_frame_total_est_usd": round(per_frame_output_usd + per_frame_input_usd, 4),
            "total_output_usd": total_output_usd,
            "total_input_usd": total_input_usd,
            "total_est_usd": total_est_usd,
            "veo_calls": 0,
            "veo_usd": 0.0,
            "cap_usd": cfg.max_google_run_cost_usd,
        },
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "style_test_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan


def execute_style_test(
    *,
    plan: dict[str, Any],
    settings: Settings,
    run_dir: Path,
    vertex_client: Any,
    ledger: CostLedger,
    compare_clone: Path | None = None,
) -> dict[str, Any]:
    """Generate Nano Banana 3 style variants (ZERO Veo calls) and build labeled comparison contact sheets."""
    if vertex_client is None:
        raise RuntimeError("VertexClient is required to execute style-test")
    _validate_source_video_path(Path(plan["source_video"]["path"]))

    est_total = float(plan["cost_summary_usd"]["total_est_usd"])
    if (google_exposure_usd(ledger) + est_total) > settings.max_google_run_cost_usd:
        raise ValueError(
            f"Style test estimated cost (${est_total:.4f}) would exceed MAX_GOOGLE_RUN_COST_USD (${settings.max_google_run_cost_usd:.2f})"
        )

    aspect_ratio = str(plan["source_video"]["aspect_ratio"])
    style_dir = run_dir / "style_test"
    eval_clone = compare_clone or (
        Path(plan["evaluation_only_compare_clone"]) if plan.get("evaluation_only_compare_clone") else None
    )
    if eval_clone is not None and not eval_clone.exists():
        raise FileNotFoundError(f"Comparison clone video not found: {eval_clone}")

    contact_sheets: list[str] = []
    for f_entry in plan["frames"]:
        orig_png = Path(f_entry["original_frame_path"])
        panels: list[tuple[str, Path]] = [("ORIGINAL", orig_png)]
        for var in f_entry["variants"]:
            out_png = Path(var["output_path"])
            if not out_png.exists():
                _render_nano_banana_frame(
                    step_key=var["step_key"],
                    stage=f"Style Test: {f_entry['frame_id']} [{var['style_key']}] (Nano Banana 3)",
                    prompt=var["prompt"],
                    image_paths=[orig_png],  # Original PNG is the ONLY generation input
                    out_path=out_png,
                    aspect_ratio=aspect_ratio,
                    backend="vertex",
                    vertex_client=vertex_client,
                )
            panels.append((var["style_key"], out_png))

        if eval_clone is not None:
            eval_png = style_dir / f"eval_compare_{f_entry['test_id']}_f{int(f_entry['frame_index']):06d}.png"
            _extract_eval_comparison_frame(eval_clone, float(f_entry["timestamp_sec"]), eval_png)
            panels.append(("AI CLONE (EVAL)", eval_png))
            f_entry["eval_compare_frame_path"] = str(eval_png)

        sheet_path = Path(f_entry["contact_sheet_path"])
        _stitch_labeled_contact_sheet(panels, sheet_path)
        contact_sheets.append(str(sheet_path))

    result = {
        **plan,
        "plan_only": False,
        "veo_calls": 0,
        "contact_sheets": contact_sheets,
    }
    (run_dir / "style_test_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
