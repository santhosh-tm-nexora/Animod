"""Stages 1-2: Draft beat-sheet JSON generation with physics guardrail and anti-fallback rules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import Settings
from src.gemini_client import GeminiFlashClient

BANNED_VISUALS_TERMS = (
    "small text",
    "readable text",
    "crowd",
    "interlocking gears",
    "tangled fingers",
)


def _apply_style_wrapper(prompt: str, style_wrapper: str) -> str:
    if style_wrapper.lower() in prompt.lower():
        return prompt
    return f"{prompt.rstrip('.')}. {style_wrapper}."


def build_phase0_draft(topic: str, settings: Settings) -> dict[str, Any]:
    """Generate a strict 3-beat (~10s) Phase 0 draft beat sheet via Gemini Flash."""
    prompt = f"""
You are a 3D YouTube Shorts director creating a Phase 0 10-second micro-test for the topic:
"{topic}"

Output valid JSON ONLY matching this exact schema:
{{
  "topic": "...",
  "phase": "phase0_micro_test",
  "beats": [
    {{
      "id": 1,
      "narration": "short spoken sentence (~2.5s, 6-8 words)",
      "movement_class": "CAMERA_CUTAWAY",
      "camera_preset": "orbit_right",
      "scene_id": "scene_cutaway",
      "camera_setup": "same_angle_push_in",
      "subject": "single main 3D subject",
      "verb": "one simple physical/camera action",
      "camera_state": "slow dolly-in",
      "sfx": "deep_rumble",
      "overlay_label": "short 1-2 word callout like 3000m",
      "overlay_arrow": true,
      "start_prompt": "Detailed 3D visual description for start frame",
      "end_prompt": "Same camera angle and lighting, <=30% visual/position change for end frame"
    }},
    {{
      "id": 2,
      "narration": "two short consecutive character phrases (~5s total, ~13-16 words) split cleanly in middle with a comma or period",
      "sub_beats": [
        {{
          "sub_id": "2a",
          "narration": "first spoken phrase (~2.5s, 6-8 words)",
          "action": "single simple character action part 1 (e.g. character steps toward lever)"
        }},
        {{
          "sub_id": "2b",
          "narration": "second spoken phrase (~2.5s, 6-8 words)",
          "action": "continuous follow-up action in SAME scene and camera angle (e.g. character pulls lever)"
        }}
      ],
      "movement_class": "CHARACTER_ACTION",
      "scene_id": "scene_char_same",
      "camera_setup": "medium_static_3_quarter",
      "subject": "single 3D character",
      "verb": "reaches then pulls control lever",
      "camera_state": "static medium shot",
      "sfx": "mechanical_clunk",
      "overlay_label": "",
      "overlay_arrow": false,
      "start_prompt": "Detailed 3D visual of character in medium shot ready for action"
    }},
    {{
      "id": 3,
      "narration": "punchy final 2.5s reveal line (5-7 words)",
      "movement_class": "SECONDARY_MOTION",
      "scene_id": "scene_diagram_reveal",
      "camera_setup": "macro_closeup",
      "subject": "single focal object cutaway",
      "verb": "impact zoom reveal",
      "camera_state": "2.5D fast zoom-in",
      "sfx": "sharp_impact",
      "overlay_label": "CRITICAL",
      "overlay_arrow": true,
      "start_prompt": "Crisp macro 3D cutaway diagram showing result clearly"
    }}
  ]
}}

MANDATORY ANTI-FALLBACK & PHYSICS GUARDRAIL RULES:
1. Exactly ONE subject + ONE simple verb + ONE camera state per beat/sub-beat.
2. Small delta <=30% between start_prompt and end_prompt on Beat 1 (same camera angle and lighting).
3. Beat 2 MUST keep both sub-actions in the exact same room and camera angle so a single 5s clip works naturally.
4. BANNED VISUALS: Never include small readable text, crowds, interlocking gears, or tangled fingers.
5. Keep narration tight (~26-31 words total across all 3 beats) for ~10s total duration.
"""
    return {"prompt": prompt}


def generate_draft_plan(
    *,
    topic: str,
    settings: Settings,
    gemini: GeminiFlashClient,
    run_dir: Path,
    phase0: bool = True,
    target_duration_sec: float | None = None,
    facts_text: str = "",
) -> dict[str, Any]:
    """Stages 1-2: Produce draft beat-sheet JSON (final 5s merge happens in Stage 4)."""
    draft_path = run_dir / "draft_plan.json"
    if draft_path.exists():
        return json.loads(draft_path.read_text(encoding="utf-8"))

    dur = 10.0 if phase0 else (float(target_duration_sec) if target_duration_sec and target_duration_sec > 0 else None)
    if phase0:
        prompt = build_phase0_draft(topic, settings)["prompt"]
    elif dur is not None and dur >= 55.0:
        facts_block = f"\nApproved Fact Sheet (cite claim IDs in each beat's fact_refs):\n{facts_text}\n" if facts_text else ""
        prompt = f"""
You are a 3D YouTube Shorts director creating a 60-second English draft beat sheet for:
"{topic}"
{facts_block}
Plan the story first, then choose a shot count and pacing that fit the narration (allowing longer continuous shots for uninterrupted action and short inserts for quick details).
Return JSON with keys: "topic", "character_bible" (fixed visual description of recurring character and main prop), "beats" (array of beat objects with id, narration, fact_refs, viewer_goal, opening_composition, motion_needed, intended_duration_sec, cut_reason, continuity_id, visual_identity, movement_class in ["CAMERA_CUTAWAY", "CHARACTER_ACTION", "SECONDARY_MOTION", "STATIC_25D"], camera_preset in ["orbit_right", "orbit_left", "rise_reveal", "slide_right", "slide_left", "pan_right", "pan_left", "dolly_in", "dolly_out", "pedestal_up", "pedestal_down", ""], scene_id, camera_setup, subject, verb, camera_state, sfx, overlay_label, overlay_arrow, start_prompt, end_prompt).
Rules:
- Structure: Hook in the first 2 seconds of Beat 1 -> Problem -> Failed Attempts -> Payoff.
- Choose each shot's route from what the viewer needs to see (no forced quota; omit any route the story doesn't need):
  * "CAMERA_CUTAWAY" (H3 Max, <=5s): directed 3D camera move (orbit, slide, rise reveal).
  * "CHARACTER_ACTION" (Kling 2.6 Pro, <=10s): visible character/object action or physical contact.
  * "SECONDARY_MOTION" (LTX-2.3, <=4.8s): optional subtle supporting motion.
  * "STATIC_25D" (local still + overlay): diagrams, measurements, or steady holds.
- Draft beats ONLY; final merging will be decided in Stage 4 after narration timestamps are recorded.
- 1 subject + 1 simple verb + 1 camera state per beat.
- <=30% delta between start_prompt and end_prompt.
- Ban small readable text, crowds, interlocking gears, and tangled fingers.
- Keep the complete spoken narration between 150 and 160 English words.
- Write short, continuous sentences that leave space for the visual payoff.
"""
    else:
        facts_block = f"\nApproved Fact Sheet (cite claim IDs in each beat's fact_refs):\n{facts_text}\n" if facts_text else ""
        prompt = f"""
You are a 3D YouTube Shorts director creating a 30-second English draft beat sheet for:
"{topic}"
{facts_block}
Plan the story first, then choose a shot count and pacing that fit the narration (allowing longer continuous shots for uninterrupted action and short inserts for quick details).
Return JSON with keys: "topic", "character_bible" (fixed visual description of recurring character and main prop), "beats" (array of beat objects with id, narration, fact_refs, viewer_goal, opening_composition, motion_needed, intended_duration_sec, cut_reason, continuity_id, visual_identity, movement_class in ["CAMERA_CUTAWAY", "CHARACTER_ACTION", "SECONDARY_MOTION", "STATIC_25D"], camera_preset in ["orbit_right", "orbit_left", "rise_reveal", "slide_right", "slide_left", "pan_right", "pan_left", "dolly_in", "dolly_out", "pedestal_up", "pedestal_down", ""], scene_id, camera_setup, subject, verb, camera_state, sfx, overlay_label, overlay_arrow, start_prompt, end_prompt).
Rules:
- Structure: Hook in the first 2 seconds of Beat 1 -> Problem -> Failed Attempt -> Payoff.
- Choose each shot's route from what the viewer needs to see (no forced quota; omit any route the story doesn't need):
  * "CAMERA_CUTAWAY" (H3 Max, <=5s): directed 3D camera move (orbit, slide, rise reveal).
  * "CHARACTER_ACTION" (Kling 2.6 Pro, <=10s): visible character/object action or physical contact.
  * "SECONDARY_MOTION" (LTX-2.3, <=4.8s): optional subtle supporting motion.
  * "STATIC_25D" (local still + overlay): diagrams, measurements, or steady holds.
- Draft beats ONLY; final merging will be decided in Stage 4 after narration timestamps are recorded.
- 1 subject + 1 simple verb + 1 camera state per beat.
- <=30% delta between start_prompt and end_prompt.
- Ban small readable text, crowds, interlocking gears, and tangled fingers.
- Keep the complete spoken narration between 62 and 70 English words.
- Write short, continuous sentences that leave space for the visual payoff.
"""

    prompt += """
Visual direction:
- Establish the subject, then cut to a different viewpoint when it reveals
  something: opposite three-quarter, side profile, overhead, or macro cutaway.
  State the opening angle in camera_setup and start_prompt. Use camera_state
  for one physical camera move or a locked camera.
- Repeat the subject's identifying shape, proportions, colors, materials and
  lighting across shots with the same scene_id. Describe foreground and
  background geometry to give moving shots depth and parallax.
- Set continuity_id on each beat with a recurring subject or recurring prop
  assembly. Reuse that exact ID and a visual_identity description of its fixed
  face, build, clothing, colors, materials and identifying details wherever it
  appears in this video, including across scene_id changes. Give shots without
  those subjects a different ID or omit it. Keep shot-specific action and framing
  in the existing fields, separate from visual_identity.
- Use CHARACTER_ACTION for visible subject motion. Give verb a concrete
  starting state, movement and readable result. Use CAMERA_CUTAWAY to reveal
  depth or structure. Reserve STATIC_25D for emphasis or held diagrams.
"""
    plan = gemini.generate_json(
        step_key="stage2_draft_plan",
        stage="Stages 1-2: Draft Beat-Sheet + Physics Guardrail",
        prompt=prompt,
        temperature=0.2,
    )

    # Enforce physics guardrail + style wrapper deterministically
    identities = {}
    for beat in plan.get("beats", []):
        group = beat.get("continuity_id")
        if group and beat.get("visual_identity"):
            identities.setdefault(group, beat["visual_identity"])
    for beat in plan.get("beats", []):
        identity = identities.get(beat.get("continuity_id"))
        if identity:
            beat["visual_identity"] = identity
        for key in ("start_prompt", "end_prompt"):
            if beat.get(key):
                text = beat[key]
                if identity:
                    text = f"Preserve this visual identity: {identity}. {text}"
                for banned in BANNED_VISUALS_TERMS:
                    text = text.replace(banned, "clean 3D cutaway shape")
                beat[key] = _apply_style_wrapper(text, settings.style_wrapper)

    plan.setdefault("target_duration_sec", dur)
    if not phase0:
        beats = plan.get("beats", [])
        animated = sum(1 for b in beats if b.get("movement_class") in ("CAMERA_CUTAWAY", "CHARACTER_ACTION"))
        secondary = sum(1 for b in beats if b.get("movement_class") in ("SECONDARY_MOTION", "STATIC_25D"))
        dur_label = f"{dur:.0f}s" if dur else "script-driven"
        print(f"[Planner] {dur_label} story-driven mix: {len(beats)} shots ({animated} hero, {secondary} supporting/still)")
    plan["style_mode"] = settings.style_mode
    plan["merge_status"] = "DRAFT_ONLY_PENDING_STAGE4_AUDIO"
    draft_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan
