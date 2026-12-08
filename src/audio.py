"""Stages 3-4: ElevenLabs TTS with character->word alignment and final Stage 4 5s merge logic."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests

from src.config import Settings
from src.ledger import CostLedger, hash_payload


@dataclass
class WordTiming:
    word: str
    start_sec: float
    end_sec: float


def char_alignment_to_words(alignment: dict[str, Any]) -> list[WordTiming]:
    """Convert ElevenLabs character-level alignment arrays into word-level timings."""
    chars: list[str] = alignment.get("characters", [])
    starts: list[float] = alignment.get("character_start_times_seconds", [])
    ends: list[float] = alignment.get("character_end_times_seconds", [])

    words: list[WordTiming] = []
    buf: list[str] = []
    w_start: float | None = None
    w_end: float = 0.0

    for ch, st, en in zip(chars, starts, ends):
        if ch.isspace():
            if buf and w_start is not None:
                words.append(WordTiming(word="".join(buf), start_sec=w_start, end_sec=w_end))
                buf = []
                w_start = None
        else:
            if w_start is None:
                w_start = float(st)
            buf.append(ch)
            w_end = float(en)

    if buf and w_start is not None:
        words.append(WordTiming(word="".join(buf), start_sec=w_start, end_sec=w_end))
    return words


def _tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"\s+", text.strip()) if t]


def _flatten_spoken_segments(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand beats (including sub_beats) into sequential spoken units."""
    units: list[dict[str, Any]] = []
    for beat in plan.get("beats", []):
        subs = beat.get("sub_beats")
        if subs:
            for sub in subs:
                units.append(
                    {
                        "beat_id": beat["id"],
                        "sub_id": sub["sub_id"],
                        "narration": sub["narration"],
                    }
                )
        else:
            units.append(
                {
                    "beat_id": beat["id"],
                    "sub_id": None,
                    "narration": beat["narration"],
                }
            )
    return units


def generate_audio_and_finalize_beats(
    *,
    draft_plan: dict[str, Any],
    settings: Settings,
    ledger: CostLedger,
    run_dir: Path,
) -> dict[str, Any]:
    """Stage 3: Generate TTS + timestamps. Stage 4: Lock beat windows & finalize 5s merges."""
    final_plan_path = run_dir / "final_plan.json"
    audio_path = run_dir / "narration.mp3"
    words_path = run_dir / "word_timings.json"

    units = _flatten_spoken_segments(draft_plan)
    full_script = " ".join(u["narration"].strip() for u in units)
    speech_hash = hash_payload(
        {
            "voice_id": settings.elevenlabs_voice_id,
            "model": settings.elevenlabs_model,
            "units": [u["narration"].strip() for u in units],
        }
    )
    target_sec = draft_plan.get("target_duration_sec")

    reuse_cached_audio = False
    if final_plan_path.exists() and audio_path.exists() and words_path.exists():
        saved = json.loads(final_plan_path.read_text(encoding="utf-8"))
        if saved.get("speech_hash") == speech_hash:
            reuse_cached_audio = True

    if target_sec is not None and float(target_sec) > 0 and draft_plan.get("phase") != "phase0_micro_test":
        max_words = 185 if float(target_sec) >= 55.0 else 75
        if len(_tokenize(full_script)) > max_words:
            raise ValueError(f"Narration exceeds {max_words} words for {float(target_sec):.0f}s target.")
    char_count = len(full_script)
    est_usd = max((char_count / 1000.0) * settings.cost_elevenlabs_per_1k_chars, 0.005)

    p_hash = speech_hash
    if reuse_cached_audio:
        word_timings = [WordTiming(**w) for w in json.loads(words_path.read_text(encoding="utf-8"))]
    else:
        entry = ledger.reserve(
            step_key=f"stage3_elevenlabs_tts_{speech_hash[:8]}",
            stage="Stage 3: ElevenLabs TTS + Alignment",
            provider="elevenlabs",
            model_id=settings.elevenlabs_model,
            payload_hash=p_hash,
            estimated_usd=est_usd,
        )

        if entry.status != "COMPLETED":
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
                if 400 <= resp.status_code < 500:
                    ledger.release(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
                    resp.raise_for_status()
                resp.raise_for_status()
            except requests.RequestException as exc:
                ledger.mark_unknown(entry, f"ElevenLabs request failed: {exc}")
                raise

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
                billed_seconds=round(total_sec, 2),
                billed_units=f"{char_count} chars",
                output_meta={"audio_path": str(audio_path), "word_count": len(word_timings)},
            )
        else:
            word_timings = [WordTiming(**w) for w in json.loads(words_path.read_text(encoding="utf-8"))]

    # Map spoken units to exact word-timing windows
    cursor = 0
    unit_windows: list[dict[str, Any]] = []
    for idx, unit in enumerate(units):
        n_words = len(_tokenize(unit["narration"]))
        start_idx = min(cursor, max(len(word_timings) - 1, 0))
        end_idx = min(cursor + max(n_words, 1) - 1, max(len(word_timings) - 1, 0))
        start_sec = 0.0 if idx == 0 else word_timings[start_idx].start_sec
        end_sec = word_timings[end_idx].end_sec if word_timings else start_sec + 2.5
        cursor += max(n_words, 1)
        unit_windows.append(
            {
                **unit,
                "start_sec": round(start_sec, 3),
                "end_sec": round(end_sec, 3),
                "duration_sec": round(max(end_sec - start_sec, 0.5), 3),
            }
        )

    # Apply timings onto beats and run Stage 4 final merge decision
    final_beats = _apply_stage4_timing_and_merge(draft_plan["beats"], unit_windows)
    final_plan = {
        **draft_plan,
        "speech_hash": speech_hash,
        "merge_status": "FINALIZED_FROM_STAGE4_AUDIO",
        "audio_path": str(audio_path),
        "total_audio_sec": round(word_timings[-1].end_sec, 3) if word_timings else 0.0,
        "beats": final_beats,
    }
    if target_sec is not None and float(target_sec) > 0 and draft_plan.get("phase") != "phase0_micro_test":
        if final_plan["total_audio_sec"] > float(target_sec) + 5.0:
            print(
                f"WARNING: Recorded narration lasts {final_plan['total_audio_sec']:.1f}s "
                f"(above {float(target_sec):.0f}s target); continuing anyway."
            )
    final_plan_path.write_text(json.dumps(final_plan, indent=2), encoding="utf-8")
    return final_plan


def _apply_stage4_timing_and_merge(
    beats: list[dict[str, Any]],
    unit_windows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Stage 4: Lock beat windows and finalize 5s Kling merges from real narration timings."""
    by_beat: dict[int, list[dict[str, Any]]] = {}
    for w in unit_windows:
        by_beat.setdefault(w["beat_id"], []).append(w)

    timed_beats: list[dict[str, Any]] = []
    for idx, beat in enumerate(beats):
        wins = by_beat[beat["id"]]
        start_sec = wins[0]["start_sec"]
        end_sec = wins[-1]["end_sec"]
        # Include any pause up to the next beat's start_sec so preflight, provider request, and render agree.
        next_start = by_beat[beats[idx + 1]["id"]][0]["start_sec"] if idx + 1 < len(beats) else end_sec
        dur_sec = round(max(next_start - start_sec, end_sec - start_sec, 0.5), 3)
        beat_copy = {**beat, "start_sec": start_sec, "end_sec": end_sec, "duration_sec": dur_sec}

        # Case 1: Beat already has 2 same-scene sub_beats (Phase 0 merged 5s Kling test)
        if beat.get("sub_beats") and len(wins) == 2:
            beat_copy["sub_beat_windows"] = [
                {
                    "sub_id": wins[0]["sub_id"],
                    "start_sec": wins[0]["start_sec"],
                    "end_sec": wins[0]["end_sec"],
                    "duration_sec": wins[0]["duration_sec"],
                    "relative_split_sec": round(wins[0]["end_sec"] - start_sec, 3),
                },
                {
                    "sub_id": wins[1]["sub_id"],
                    "start_sec": wins[1]["start_sec"],
                    "end_sec": wins[1]["end_sec"],
                    "duration_sec": wins[1]["duration_sec"],
                    "relative_split_sec": dur_sec,
                },
            ]
            beat_copy["kling_merge_decision"] = (
                "MERGED_5S" if dur_sec <= 5.2 else "EXCEEDS_5S_TRIM_OR_SPLIT"
            )
        timed_beats.append(beat_copy)

    # Case 2: Pair consecutive standalone CHARACTER_ACTION beats sharing scene+camera <=5.2s
    merged_result: list[dict[str, Any]] = []
    i = 0
    while i < len(timed_beats):
        curr = timed_beats[i]
        if (
            i + 1 < len(timed_beats)
            and curr["movement_class"] == "CHARACTER_ACTION"
            and not curr.get("sub_beats")
            and timed_beats[i + 1]["movement_class"] == "CHARACTER_ACTION"
            and not timed_beats[i + 1].get("sub_beats")
            and curr.get("scene_id") == timed_beats[i + 1].get("scene_id")
            and curr.get("continuity_id") == timed_beats[i + 1].get("continuity_id")
            and curr.get("camera_setup") == timed_beats[i + 1].get("camera_setup")
            and (timed_beats[i + 1]["end_sec"] - curr["start_sec"]) <= 5.2
        ):
            nxt = timed_beats[i + 1]
            combined_dur = round(nxt["end_sec"] - curr["start_sec"], 3)
            merged_result.append(
                {
                    **curr,
                    "merged_from_ids": [curr["id"], nxt["id"]],
                    "narration": f"{curr['narration']} {nxt['narration']}",
                    "end_sec": nxt["end_sec"],
                    "duration_sec": combined_dur,
                    "sub_beat_windows": [
                        {
                            "sub_id": f"{curr['id']}a",
                            "start_sec": curr["start_sec"],
                            "end_sec": curr["end_sec"],
                            "duration_sec": curr["duration_sec"],
                            "relative_split_sec": round(curr["end_sec"] - curr["start_sec"], 3),
                        },
                        {
                            "sub_id": f"{nxt['id']}b",
                            "start_sec": nxt["start_sec"],
                            "end_sec": nxt["end_sec"],
                            "duration_sec": nxt["duration_sec"],
                            "relative_split_sec": combined_dur,
                        },
                    ],
                    "kling_merge_decision": "MERGED_5S_AT_STAGE4",
                    "action_prompt": f"First {curr['verb']}. Then smoothly {nxt['verb']}.",
                }
            )
            i += 2
        else:
            merged_result.append(curr)
            i += 1

    return merged_result
