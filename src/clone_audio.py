"""Clone Mode audio, captions, and FFmpeg assembly (ElevenLabs + .ass + silent Veo clips).

Guarantees:
- Uses ElevenLabs TTS (`provider="elevenlabs"`) tracked separately from the $6.00 Google cap.
- Reuses `src.renderer._write_ass_captions` to generate `.ass` word-level captions.
- Treats original source audio/captions strictly as pacing guides; NEVER muxes original audio.
- Assembles silent Veo clips + ElevenLabs narration via FFmpeg without the `-shortest` hack.
- Validates that narration, `.ass` captions, and shot cut timings agree within tolerance.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import requests

from src.audio import WordTiming, char_alignment_to_words
from src.config import Settings
from src.ledger import CostLedger, ReconciliationRequiredError, hash_payload
from src.renderer import _write_ass_captions
from src.vertex_client import google_exposure_usd

_ASS_TIME_RE = re.compile(r"^(\d+):(\d{2}):(\d{2}\.\d{2})$")


def _tokenize(text: str) -> list[str]:
    return [tok for tok in re.split(r"\s+", text.strip()) if tok]


def get_elevenlabs_spend_usd(ledger: CostLedger) -> float:
    """Return total committed + pending USD for ElevenLabs only (separate from Google cap)."""
    committed = sum(
        e.actual_usd for e in ledger.entries if e.provider == "elevenlabs" and e.status == "COMPLETED"
    )
    pending = sum(
        e.estimated_usd
        for e in ledger.entries
        if e.provider == "elevenlabs" and e.status in {"RESERVED", "SUBMITTED", "UNKNOWN"}
    )
    return round(committed + pending, 4)


def get_google_spend_usd(ledger: CostLedger) -> float:
    """Return total committed + pending USD for Google/Vertex providers only."""
    return round(google_exposure_usd(ledger), 4)


def probe_media_info(media_path: Path) -> dict[str, Any]:
    """Probe duration and stream presence of an audio or video file via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height",
        "-of",
        "json",
        str(media_path),
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    return {
        "path": str(media_path),
        "duration_sec": round(duration, 4),
        "has_video": has_video,
        "has_audio": has_audio,
    }


def build_pacing_guide(cuts: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute a silent pacing guide from shot/cut timings (original audio is never muxed)."""
    cursor = 0.0
    guided_cuts: list[dict[str, Any]] = []
    for idx, cut in enumerate(cuts):
        dur = float(cut.get("duration_sec") or cut.get("target_edit_dur_sec") or 0.0)
        if dur <= 0 and "start_sec" in cut and "end_sec" in cut:
            dur = float(cut["end_sec"]) - float(cut["start_sec"])
        start_sec = round(cursor, 4)
        end_sec = round(cursor + max(dur, 0.0), 4)
        cursor = end_sec
        guided_cuts.append(
            {
                "id": cut.get("id") or cut.get("test_id") or (idx + 1),
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_sec": round(end_sec - start_sec, 4),
                "pacing_note": cut.get("pacing_note") or cut.get("original_caption_guide") or "",
                "narration": str(cut.get("narration", "")).strip(),
            }
        )
    return {
        "total_video_sec": round(cursor, 4),
        "approx_word_budget": max(1, int(round(cursor * 2.5))),
        "cuts": guided_cuts,
        "original_audio_muxed": False,
    }


def generate_clone_narration(
    *,
    narration_segments: list[dict[str, Any]] | None = None,
    script_text: str = "",
    settings: Settings,
    ledger: CostLedger,
    run_dir: Path,
    pacing_guide: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate ElevenLabs narration + word timings + .ass captions for Clone Mode.

    Billed under `provider="elevenlabs"`, tracked separately from the $6.00 Google cap.
    Original audio/captions (if summarized in `pacing_guide`) are pacing guides only.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    audio_path = run_dir / "clone_narration.mp3"
    words_path = run_dir / "clone_word_timings.json"
    ass_path = run_dir / "clone_captions.ass"
    meta_path = run_dir / "clone_narration_meta.json"

    if narration_segments:
        segments = [
            {
                "id": seg.get("id") or seg.get("test_id") or (idx + 1),
                "narration": str(seg.get("narration", "")).strip(),
                "target_start_sec": seg.get("start_sec"),
                "target_end_sec": seg.get("end_sec"),
            }
            for idx, seg in enumerate(narration_segments)
            if str(seg.get("narration", "")).strip()
        ]
    elif script_text.strip():
        segments = [{"id": 1, "narration": script_text.strip()}]
    else:
        raise ValueError("Clone narration requires non-empty narration_segments or script_text.")

    full_script = " ".join(s["narration"] for s in segments)
    speech_hash = hash_payload(
        {
            "provider": "elevenlabs",
            "voice_id": settings.elevenlabs_voice_id,
            "model": settings.elevenlabs_model,
            "segments": [s["narration"] for s in segments],
        }
    )

    reuse_cached = False
    if meta_path.exists() and audio_path.exists() and words_path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved.get("speech_hash") == speech_hash:
            reuse_cached = True

    if reuse_cached:
        word_timings = [WordTiming(**w) for w in json.loads(words_path.read_text(encoding="utf-8"))]
    else:
        if not settings.elevenlabs_api_key:
            raise RuntimeError("ELEVENLABS_API_KEY is required to generate Clone Mode narration.")

        char_count = len(full_script)
        est_usd = max((char_count / 1000.0) * settings.cost_elevenlabs_per_1k_chars, 0.005)
        entry = ledger.reserve(
            step_key=f"clone_elevenlabs_tts_{speech_hash[:8]}",
            stage="Clone Audio: ElevenLabs TTS + Alignment",
            provider="elevenlabs",
            model_id=settings.elevenlabs_model,
            payload_hash=speech_hash,
            estimated_usd=est_usd,
        )

        if entry.status != "COMPLETED" or not audio_path.exists() or not words_path.exists():
            url = (
                f"https://api.elevenlabs.io/v1/text-to-speech/"
                f"{settings.elevenlabs_voice_id}/with-timestamps"
            )
            try:
                resp = requests.post(
                    url,
                    headers={
                        "xi-api-key": settings.elevenlabs_api_key,
                        "Content-Type": "application/json",
                    },
                    json={
                        "text": full_script,
                        "model_id": settings.elevenlabs_model,
                    },
                    timeout=60,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                ledger.mark_unknown(entry, f"ElevenLabs request failed: {exc}")
                raise ReconciliationRequiredError(
                    f"ElevenLabs network/timeout error (entry={entry.entry_id}). Reconcile before retrying."
                ) from exc

            if 400 <= resp.status_code < 500:
                ledger.release(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
                resp.raise_for_status()
            if resp.status_code >= 500:
                ledger.mark_unknown(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
                raise ReconciliationRequiredError(
                    f"ElevenLabs 5xx error (entry={entry.entry_id}). Marked UNKNOWN."
                )

            data = resp.json()
            audio_bytes = base64.b64decode(data["audio_base64"])
            audio_path.write_bytes(audio_bytes)

            alignment = data.get("alignment") or data.get("normalized_alignment") or {}
            word_timings = char_alignment_to_words(alignment)
            words_path.write_text(
                json.dumps([asdict(w) for w in word_timings], indent=2),
                encoding="utf-8",
            )
            total_sec = word_timings[-1].end_sec if word_timings else 0.0
            ledger.commit(
                entry,
                actual_usd=est_usd,
                billed_seconds=round(total_sec, 3),
                billed_units=f"{char_count} chars",
                output_meta={
                    "audio_path": str(audio_path),
                    "word_count": len(word_timings),
                    "tracked_separately_from_google_cap": True,
                },
            )
        else:
            word_timings = [WordTiming(**w) for w in json.loads(words_path.read_text(encoding="utf-8"))]

    write_clone_ass_captions(words_path, ass_path)
    probed_audio = probe_media_info(audio_path)

    # Map segments to word-timing spans for cut agreement validation
    cursor = 0
    segment_timings: list[dict[str, Any]] = []
    for seg in segments:
        n_words = len(_tokenize(seg["narration"]))
        if word_timings and n_words > 0:
            s_idx = min(cursor, len(word_timings) - 1)
            e_idx = min(cursor + n_words - 1, len(word_timings) - 1)
            seg_start = round(word_timings[s_idx].start_sec, 4)
            seg_end = round(word_timings[e_idx].end_sec, 4)
        else:
            seg_start = 0.0
            seg_end = 0.0
        cursor += max(n_words, 0)
        segment_timings.append(
            {
                **seg,
                "actual_start_sec": seg_start,
                "actual_end_sec": seg_end,
                "word_count": n_words,
            }
        )

    meta = {
        "speech_hash": speech_hash,
        "provider": "elevenlabs",
        "model_id": settings.elevenlabs_model,
        "voice_id": settings.elevenlabs_voice_id,
        "audio_path": str(audio_path),
        "word_timings_path": str(words_path),
        "ass_path": str(ass_path),
        "audio_duration_sec": probed_audio["duration_sec"],
        "word_count": len(word_timings),
        "segment_timings": segment_timings,
        "pacing_guide": pacing_guide,
        "elevenlabs_spend_usd": get_elevenlabs_spend_usd(ledger),
        "google_spend_usd": get_google_spend_usd(ledger),
        "original_audio_muxed": False,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def write_clone_ass_captions(word_timings_path: Path, ass_path: Path) -> Path:
    """Write .ass word-level captions reusing `src.renderer._write_ass_captions`."""
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    _write_ass_captions(word_timings_path, ass_path)
    return ass_path


def _parse_ass_sec(ts: str) -> float:
    m = _ASS_TIME_RE.match(ts.strip())
    if not m:
        raise ValueError(f"Invalid ASS timestamp: {ts!r}")
    h, mn, sec = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600.0 + mn * 60.0 + sec


def parse_ass_dialogues(ass_path: Path) -> list[dict[str, Any]]:
    """Parse Dialogue events from a generated .ass file for timing verification."""
    events: list[dict[str, Any]] = []
    for raw_line in ass_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.startswith("Dialogue:"):
            continue
        payload = raw_line[len("Dialogue:"):].strip()
        parts = payload.split(",", 9)
        if len(parts) < 10:
            continue
        events.append(
            {
                "start_sec": round(_parse_ass_sec(parts[1]), 4),
                "end_sec": round(_parse_ass_sec(parts[2]), 4),
                "text": parts[9].strip(),
            }
        )
    return events


def validate_clone_audio_caption_cut_timing(
    *,
    cuts: list[dict[str, Any]],
    word_timings: list[dict[str, Any]],
    ass_path: Path,
    audio_duration_sec: float,
    video_duration_sec: float,
    segment_timings: list[dict[str, Any]] | None = None,
    tolerance_sec: float = 0.35,
) -> dict[str, Any]:
    """Verify that narration duration, .ass captions, and video cut boundaries agree."""
    issues: list[str] = []
    warnings: list[str] = []

    if video_duration_sec <= 0:
        issues.append(f"Silent video duration must be > 0, got {video_duration_sec}")
    if audio_duration_sec <= 0:
        issues.append(f"Narration audio duration must be > 0, got {audio_duration_sec}")

    # 1. Narration vs assembled silent video duration (never truncate narration via -shortest)
    delta_av = round(audio_duration_sec - video_duration_sec, 4)
    if audio_duration_sec > video_duration_sec + tolerance_sec:
        issues.append(
            f"Narration ({audio_duration_sec:.3f}s) exceeds silent video ({video_duration_sec:.3f}s) "
            f"by {delta_av:.3f}s (> {tolerance_sec:.2f}s tolerance); trim/rewrite script instead of using -shortest."
        )
    elif video_duration_sec - audio_duration_sec > tolerance_sec:
        warnings.append(
            f"Narration ({audio_duration_sec:.3f}s) ends {video_duration_sec - audio_duration_sec:.3f}s "
            f"before video end ({video_duration_sec:.3f}s)."
        )

    # 2. Cut timeline contiguity vs video_duration_sec
    cut_cursor = 0.0
    cut_windows: list[tuple[Any, float, float]] = []
    for idx, cut in enumerate(cuts):
        cid = cut.get("id") or cut.get("test_id") or (idx + 1)
        dur = float(cut.get("duration_sec") or cut.get("target_edit_dur_sec") or 0.0)
        if dur <= 0:
            issues.append(f"Cut {cid} has non-positive duration {dur}")
            continue
        c_start = cut_cursor
        c_end = cut_cursor + dur
        cut_windows.append((cid, c_start, c_end))
        cut_cursor = c_end

    if cut_windows and abs(cut_cursor - video_duration_sec) > tolerance_sec:
        issues.append(
            f"Sum of cut durations ({cut_cursor:.3f}s) disagrees with silent video ({video_duration_sec:.3f}s)."
        )

    # 3. .ass caption events vs word_timings and video boundary
    if not ass_path.exists():
        issues.append(f"Missing .ass caption file: {ass_path}")
        ass_events: list[dict[str, Any]] = []
    else:
        ass_events = parse_ass_dialogues(ass_path)

    if len(ass_events) != len(word_timings):
        issues.append(
            f".ass event count ({len(ass_events)}) != word_timings count ({len(word_timings)})."
        )

    prev_start = -1.0
    caption_end_sec = 0.0
    for idx, (ev, wt) in enumerate(zip(ass_events, word_timings)):
        w_start = float(wt["start_sec"])
        w_end = float(wt["end_sec"])
        if ev["start_sec"] < prev_start - 0.02:
            issues.append(f"Caption index {idx} moves backward in time ({ev['start_sec']} < {prev_start}).")
        prev_start = ev["start_sec"]
        if abs(ev["start_sec"] - w_start) > 0.03:
            issues.append(
                f"Caption {idx} start ({ev['start_sec']:.2f}s) disagrees with word timing ({w_start:.2f}s)."
            )
        # Note: renderer clamps caption duration to >= 0.08s
        expected_end = max(w_end, w_start + 0.08)
        if abs(ev["end_sec"] - expected_end) > 0.03:
            issues.append(
                f"Caption {idx} end ({ev['end_sec']:.2f}s) disagrees with word timing ({expected_end:.2f}s)."
            )
        caption_end_sec = max(caption_end_sec, ev["end_sec"])

    if caption_end_sec > video_duration_sec + tolerance_sec:
        issues.append(
            f"Final .ass caption end ({caption_end_sec:.3f}s) exceeds video duration ({video_duration_sec:.3f}s)."
        )
    if word_timings and abs(caption_end_sec - audio_duration_sec) > max(tolerance_sec, 0.50):
        warnings.append(
            f"Final caption ({caption_end_sec:.3f}s) differs from probed MP3 duration ({audio_duration_sec:.3f}s)."
        )

    # 4. Per-cut narration alignment (when segment_timings align 1:1 with cuts)
    if segment_timings and len(segment_timings) == len(cut_windows):
        for seg, (cid, c_start, c_end) in zip(segment_timings, cut_windows):
            s_start = float(seg.get("actual_start_sec", 0.0))
            s_end = float(seg.get("actual_end_sec", 0.0))
            if s_start < c_start - tolerance_sec:
                issues.append(
                    f"Cut {cid} narration starts at {s_start:.2f}s before cut start {c_start:.2f}s."
                )
            if s_end > c_end + tolerance_sec:
                issues.append(
                    f"Cut {cid} narration ends at {s_end:.2f}s past cut end {c_end:.2f}s "
                    f"(> {tolerance_sec:.2f}s tolerance)."
                )

    return {
        "ok": len(issues) == 0,
        "video_duration_sec": round(video_duration_sec, 4),
        "audio_duration_sec": round(audio_duration_sec, 4),
        "caption_end_sec": round(caption_end_sec, 4),
        "delta_audio_video_sec": delta_av,
        "cut_count": len(cut_windows),
        "caption_count": len(ass_events),
        "tolerance_sec": tolerance_sec,
        "issues": issues,
        "warnings": warnings,
    }


def assemble_clone_with_narration(
    *,
    clip_paths: list[Path],
    cuts: list[dict[str, Any]],
    narration_mp3: Path,
    word_timings_path: Path,
    out_mp4: Path,
    run_dir: Path,
    ass_path: Path | None = None,
    segment_timings: list[dict[str, Any]] | None = None,
    burn_captions: bool = True,
    tolerance_sec: float = 0.35,
    strict_timing: bool = True,
) -> dict[str, Any]:
    """Assemble silent Veo clips + ElevenLabs narration + .ass captions via FFmpeg.

    Never uses `-shortest` and never muxes original source audio.
    """
    if not clip_paths:
        raise ValueError("assemble_clone_with_narration requires at least one silent clip.")
    if not narration_mp3.exists():
        raise FileNotFoundError(f"Narration audio not found: {narration_mp3}")
    if not word_timings_path.exists():
        raise FileNotFoundError(f"Word timings JSON not found: {word_timings_path}")

    work_dir = run_dir / "clone_audio_assembly"
    work_dir.mkdir(parents=True, exist_ok=True)
    resolved_ass = ass_path or (run_dir / "clone_captions.ass")
    write_clone_ass_captions(word_timings_path, resolved_ass)

    # Strip any audio stream defensively from each clip so only silent video enters concat
    silent_clips: list[Path] = []
    for idx, clip in enumerate(clip_paths, start=1):
        if not clip.exists():
            raise FileNotFoundError(f"Silent clip not found: {clip}")
        silent_seg = work_dir / f"silent_{idx:03d}.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(clip),
                "-an", "-c:v", "copy", str(silent_seg),
            ],
            capture_output=True,
            check=True,
        )
        silent_clips.append(silent_seg)

    concat_txt = work_dir / "silent_concat.txt"
    concat_txt.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in silent_clips),
        encoding="utf-8",
    )
    silent_concat = work_dir / "silent_concat.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", "-an", str(silent_concat)],
        capture_output=True,
        check=True,
    )

    video_info = probe_media_info(silent_concat)
    audio_info = probe_media_info(narration_mp3)
    video_dur = float(video_info["duration_sec"])
    audio_dur = float(audio_info["duration_sec"])

    word_timings = json.loads(word_timings_path.read_text(encoding="utf-8"))
    timing_report = validate_clone_audio_caption_cut_timing(
        cuts=cuts,
        word_timings=word_timings,
        ass_path=resolved_ass,
        audio_duration_sec=audio_dur,
        video_duration_sec=video_dur,
        segment_timings=segment_timings,
        tolerance_sec=tolerance_sec,
    )
    if strict_timing and not timing_report["ok"]:
        raise ValueError(
            "Clone narration/caption/cut timing check failed: " + "; ".join(timing_report["issues"])
        )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Explicit exact-duration audio pad/trim to video_dur (NO -shortest hack)
    audio_filter = f"[1:a]apad=whole_dur={video_dur:.6f},atrim=0:{video_dur:.6f},asetpts=PTS-STARTPTS[aout]"
    if burn_captions:
        ass_escaped = resolved_ass.resolve().as_posix().replace(":", r"\:")
        filter_complex = f"[0:v]ass='{ass_escaped}'[vout];{audio_filter}"
        cmd = [
            "ffmpeg", "-y",
            "-i", str(silent_concat),
            "-i", str(narration_mp3),
            "-filter_complex", filter_complex,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            str(out_mp4),
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(silent_concat),
            "-i", str(narration_mp3),
            "-filter_complex", audio_filter,
            "-map", "0:v:0", "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            str(out_mp4),
        ]
    subprocess.run(cmd, capture_output=True, check=True)

    out_info = probe_media_info(out_mp4)
    return {
        "out_mp4": str(out_mp4),
        "ass_path": str(resolved_ass),
        "narration_mp3": str(narration_mp3),
        "timing_report": timing_report,
        "output_probe": out_info,
        "original_audio_muxed": False,
        "used_shortest_flag": False,
    }
