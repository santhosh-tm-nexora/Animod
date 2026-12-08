"""Stage 11: Local 2.5D motion, exact beat trimming, glowing SVG/PNG overlays, captions, SFX & 1080x1920 export."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.config import SFX_DIR, Settings


def _create_overlay_assets(
    *,
    label: str,
    show_arrow: bool,
    out_svg: Path,
    out_png: Path,
    width: int = 1080,
    height: int = 1920,
) -> Path | None:
    """Write an SVG callout spec and rasterize a crisp glowing arrow/badge PNG for FFmpeg overlay."""
    if not label and not show_arrow:
        return None

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
    ]
    if show_arrow:
        svg_parts.append(
            '<line x1="760" y1="620" x2="580" y2="860" stroke="#FF2E2E" stroke-width="14" stroke-linecap="round"/>'
            '<polygon points="560,888 618,866 574,826" fill="#FF2E2E"/>'
        )
    if label:
        svg_parts.append(
            f'<rect x="640" y="520" rx="18" ry="18" width="320" height="84" fill="#111111" stroke="#FF2E2E" stroke-width="5"/>'
            f'<text x="800" y="576" font-size="42" font-family="Arial" font-weight="bold" fill="#FFFFFF" text-anchor="middle">{label}</text>'
        )
    svg_parts.append("</svg>")
    out_svg.write_text("\n".join(svg_parts), encoding="utf-8")

    # Rasterize cleanly with Pillow glow (no external SVG binary dependency needed on Windows)
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    if show_arrow:
        gdraw.line((760, 620, 580, 860), fill=(255, 40, 40, 220), width=22)
        gdraw.polygon([(555, 892), (625, 868), (572, 822)], fill=(255, 40, 40, 220))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=10))

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    canvas = Image.alpha_composite(canvas, glow)
    draw = ImageDraw.Draw(canvas)
    if show_arrow:
        draw.line((760, 620, 580, 860), fill=(255, 55, 55, 255), width=12)
        draw.polygon([(560, 888), (618, 866), (574, 826)], fill=(255, 55, 55, 255))

    if label:
        box = (630, 515, 970, 605)
        draw.rounded_rectangle(box, radius=18, fill=(15, 15, 20, 225), outline=(255, 55, 55, 255), width=5)
        try:
            font = ImageFont.truetype("arialbd.ttf", 44)
        except OSError:
            font = ImageFont.load_default()
        draw.text((800, 560), label.upper(), fill=(255, 255, 255, 255), font=font, anchor="mm")

    canvas.save(out_png)
    return out_png


def _write_ass_captions(word_timings_path: Path, ass_path: Path) -> None:
    """Generate bold centered Shorts-style .ass word captions from ElevenLabs timings."""
    words = json.loads(word_timings_path.read_text(encoding="utf-8"))

    def _fmt(sec: float) -> str:
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = sec % 60
        return f"{h}:{m:02d}:{s:05.2f}"

    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,82,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,2,2,60,60,360,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for w in words:
        st = _fmt(w["start_sec"])
        en = _fmt(max(w["end_sec"], w["start_sec"] + 0.08))
        txt = w["word"].replace("{", "").replace("}", "")
        lines.append(f"Dialogue: 0,{st},{en},Default,,0,0,0,,{txt.upper()}")
    ass_path.write_text("\n".join(lines), encoding="utf-8")


def _resolve_overlay_window(
    beat: dict[str, Any], dur: float, words: list[dict[str, Any]]
) -> tuple[float, float]:
    """Resolve shot-relative [start, end] window for an overlay from explicit times or a spoken cue."""
    b_start = float(beat.get("start_sec", 0.0))
    b_end = b_start + dur
    ov_start = beat.get("overlay_start_sec")
    ov_end = beat.get("overlay_end_sec")

    if ov_start is None and beat.get("overlay_cue"):
        cue = str(beat["overlay_cue"]).strip().lower()
        for w in words:
            w_start = float(w.get("start_sec", 0.0))
            if b_start <= w_start <= b_end and cue in str(w.get("word", "")).lower():
                ov_start = round(max(0.0, w_start - b_start), 3)
                break

    s = max(0.0, float(ov_start)) if ov_start is not None else 0.0
    e = min(dur, float(ov_end)) if ov_end is not None else dur
    return s, max(e, s + 0.1)


def _render_25d_segment(
    *,
    image_path: Path,
    duration_sec: float,
    overlay_png: Path | None,
    out_mp4: Path,
    settings: Settings,
    still_motion: str = "hold",
    overlay_window: tuple[float, float] = (0.0, 999.0),
) -> None:
    frames = max(int(round(duration_sec * settings.target_fps)), 15)
    motion = (still_motion or "hold").strip().lower()
    if motion in ("push", "pull", "pan_left", "pan_right"):
        if motion == "pull":
            zoom = f"1.12-0.12*(on/{frames})"
        elif motion == "push":
            zoom = f"1.0+0.12*(on/{frames})"
        else:
            zoom = "1.08"
        pan_dir = -1 if motion == "pan_left" else (1 if motion == "pan_right" else 0)
        vf = (
            f"scale=1280:2276:force_original_aspect_ratio=increase,crop=1280:2276,"
            f"zoompan=z='{zoom}':"
            f"x='iw/2-(iw/zoom/2)+{pan_dir}*24*(on/{frames}-0.5)':"
            f"y='ih/2-(ih/zoom/2)':"
            f"d={frames}:s={settings.target_width}x{settings.target_height}:fps={settings.target_fps}"
        )
    else:
        # Default: steady hold for diagrams and fallback stills
        vf = (
            f"scale={settings.target_width}:{settings.target_height}:force_original_aspect_ratio=increase,"
            f"crop={settings.target_width}:{settings.target_height},fps={settings.target_fps}"
        )
    cmd = ["ffmpeg", "-y", "-loop", "1", "-i", str(image_path)]
    if overlay_png is not None:
        ov_s, ov_e = overlay_window
        cmd += ["-loop", "1", "-i", str(overlay_png)]
        cmd += [
            "-filter_complex",
            f"[0:v]{vf}[bg];[bg][1:v]overlay=0:0:shortest=1:enable='between(t,{ov_s:.3f},{ov_e:.3f})'[out]",
            "-map",
            "[out]",
        ]
    else:
        cmd += ["-vf", vf]

    cmd += [
        "-t",
        f"{duration_sec:.3f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(settings.target_fps),
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _trim_and_scale_video_segment(
    *,
    raw_video: Path,
    duration_sec: float,
    overlay_png: Path | None,
    out_mp4: Path,
    settings: Settings,
    overlay_window: tuple[float, float] = (0.0, 999.0),
) -> None:
    vf = (
        f"scale={settings.target_width}:{settings.target_height}:force_original_aspect_ratio=increase,"
        f"crop={settings.target_width}:{settings.target_height},fps={settings.target_fps},"
        f"tpad=stop_mode=clone:stop_duration={duration_sec:.3f}"
    )
    cmd = ["ffmpeg", "-y", "-i", str(raw_video)]
    if overlay_png is not None:
        ov_s, ov_e = overlay_window
        cmd += ["-loop", "1", "-i", str(overlay_png)]
        cmd += [
            "-filter_complex",
            f"[0:v]{vf}[bg];[bg][1:v]overlay=0:0:shortest=1:enable='between(t,{ov_s:.3f},{ov_e:.3f})'[out]",
            "-map",
            "[out]",
        ]
    else:
        cmd += ["-vf", vf]

    cmd += [
        "-t",
        f"{duration_sec:.3f}",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def render_final_short(
    *,
    plan: dict[str, Any],
    settings: Settings,
    run_dir: Path,
) -> dict[str, Any]:
    """Assemble trimmed clips, 2.5D segments, SVG overlays, captions, and audio into 1080x1920 MP4."""
    seg_dir = run_dir / "segments"
    ov_dir = run_dir / "overlays"
    seg_dir.mkdir(parents=True, exist_ok=True)
    ov_dir.mkdir(parents=True, exist_ok=True)

    segments: list[Path] = []
    usable_ai_video_sec = 0.0
    usable_25d_sec = 0.0
    words_file = run_dir / "word_timings.json"
    word_timings = json.loads(words_file.read_text(encoding="utf-8")) if words_file.exists() else []

    beats = plan["beats"]
    for index, beat in enumerate(beats):
        bid = beat["id"]
        # Include the pauses between spoken beats, otherwise the assembled video
        # runs ahead of narration and cuts off its final words.
        next_start = (
            float(beats[index + 1]["start_sec"])
            if index + 1 < len(beats)
            else float(plan["total_audio_sec"])
        )
        dur = max(next_start - float(beat["start_sec"]), 0.05)
        ov_png = _create_overlay_assets(
            label=beat.get("overlay_label", ""),
            show_arrow=bool(beat.get("overlay_arrow", False)),
            out_svg=ov_dir / f"beat_{bid}.svg",
            out_png=ov_dir / f"beat_{bid}.png",
            width=settings.target_width,
            height=settings.target_height,
        )

        ov_window = _resolve_overlay_window(beat, dur, word_timings)
        seg_path = seg_dir / f"seg_{bid}.mp4"
        if beat.get("raw_video_path") and beat.get("video_status") not in ("LOCAL_25D_PLANNED", "SKIPPED_FAL_25D"):
            _trim_and_scale_video_segment(
                raw_video=Path(beat["raw_video_path"]),
                duration_sec=dur,
                overlay_png=ov_png,
                out_mp4=seg_path,
                settings=settings,
                overlay_window=ov_window,
            )
            usable_ai_video_sec += dur
        else:
            _render_25d_segment(
                image_path=Path(beat["start_frame_path"]),
                duration_sec=dur,
                overlay_png=ov_png,
                out_mp4=seg_path,
                settings=settings,
                still_motion=beat.get("still_motion", "hold"),
                overlay_window=ov_window,
            )
            usable_25d_sec += dur
        segments.append(seg_path)

    concat_list = seg_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in segments),
        encoding="utf-8",
    )
    silent_concat = run_dir / "silent_concat.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(silent_concat)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    ass_path = run_dir / "captions.ass"
    _write_ass_captions(run_dir / "word_timings.json", ass_path)

    audio_path = Path(plan["audio_path"])
    final_mp4 = run_dir / "final_short.mp4"

    # Mix optional local SFX cues if present in assets/sfx/
    sfx_inputs: list[str] = []
    sfx_filters: list[str] = []
    sfx_labels = ["[1:a]"]
    idx = 2
    for beat in plan["beats"]:
        cue = beat.get("sfx", "")
        if not cue:
            continue
        for ext in (".wav", ".mp3"):
            sfx_file = SFX_DIR / f"{cue}{ext}"
            if sfx_file.exists():
                delay_ms = int(float(beat["start_sec"]) * 1000)
                sfx_inputs += ["-i", str(sfx_file)]
                sfx_filters.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms},volume=0.35[sfx{idx}]")
                sfx_labels.append(f"[sfx{idx}]")
                idx += 1
                break

    # Mix optional background music from assets/music/ (ducked under voice)
    music_dir = SFX_DIR.parent / "music"
    if music_dir.exists():
        music_file = next((p for p in sorted(music_dir.iterdir()) if p.suffix.lower() in (".mp3", ".wav")), None)
        if music_file is not None:
            sfx_inputs += ["-stream_loop", "-1", "-i", str(music_file)]
            sfx_filters.append(f"[{idx}:a]volume=0.12[bgm{idx}]")
            sfx_labels.append(f"[bgm{idx}]")
            idx += 1

    ass_escaped = ass_path.resolve().as_posix().replace(":", r"\:")
    cmd = ["ffmpeg", "-y", "-i", str(silent_concat), "-i", str(audio_path)] + sfx_inputs
    if sfx_filters:
        amix = f"{''.join(sfx_labels)}amix=inputs={len(sfx_labels)}:duration=first:normalize=0[aout]"
        filter_complex = f"[0:v]ass='{ass_escaped}'[vout];" + ";".join(sfx_filters) + ";" + amix
        cmd += ["-filter_complex", filter_complex, "-map", "[vout]", "-map", "[aout]"]
    else:
        cmd += ["-vf", f"ass='{ass_escaped}'", "-map", "0:v", "-map", "1:a"]

    cmd += ["-c:v", "libx264", "-c:a", "aac", "-shortest", str(final_mp4)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    total_final = round(usable_ai_video_sec + usable_25d_sec, 3)
    raw_target = plan.get("target_duration_sec")
    if plan.get("phase") != "phase0_micro_test" and raw_target is not None and float(raw_target) > 0 and total_final > 0:
        target = float(raw_target)
        factor = target / total_final
        retimed = run_dir / "final_retimed.mp4"
        retime_cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(final_mp4),
            "-filter_complex",
            f"[0:v]setpts=PTS*{factor:.9f},fps={settings.target_fps},"
            f"tpad=stop_mode=clone:stop_duration=1,trim=duration={target},"
            "setpts=PTS-STARTPTS[v];"
            f"[0:a]atempo={1 / factor:.9f},apad,atrim=duration={target}[a]",
            "-map", "[v]", "-map", "[a]",
            "-frames:v", str(int(target * settings.target_fps)),
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart", str(retimed),
        ]
        subprocess.run(retime_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        retimed.replace(final_mp4)
        usable_ai_video_sec *= factor
        usable_25d_sec *= factor
        total_final = target
    return {
        "final_mp4": str(final_mp4),
        "total_final_sec": total_final,
        "usable_ai_video_sec": round(usable_ai_video_sec, 3),
        "usable_25d_sec": round(usable_25d_sec, 3),
        "usable_ai_share_pct": round((usable_ai_video_sec / total_final) * 100, 1) if total_final else 0.0,
    }
