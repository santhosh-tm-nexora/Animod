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
      "movement_class": "STATIC_25D",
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
) -> dict[str, Any]:
    """Stages 1-2: Produce draft beat-sheet JSON (final 5s merge happens in Stage 4)."""
    draft_path = run_dir / "draft_plan.json"
    if draft_path.exists():
        return json.loads(draft_path.read_text(encoding="utf-8"))

    dur = 10.0 if phase0 else float(target_duration_sec or 30.0)
    if phase0:
        prompt = build_phase0_draft(topic, settings)["prompt"]
    elif dur >= 55.0:
        prompt = f"""
You are a 3D YouTube Shorts director creating a 60-second (14 shots, 3-5s each) English draft beat sheet for:
"{topic}"

Return JSON with keys: "topic", "character_bible" (fixed visual description of recurring character and main prop), "beats" (array of 14 beat objects with id, narration, movement_class in ["CAMERA_CUTAWAY", "CHARACTER_ACTION", "STATIC_25D"], scene_id, camera_setup, subject, verb, camera_state, sfx, overlay_label, overlay_arrow, start_prompt, end_prompt).
Rules:
- Structure: Hook in the first 2 seconds of Beat 1 -> Problem -> Failed Attempts -> Payoff.
- Route mix: 6 hero animated shots ("CAMERA_CUTAWAY" for H3 Max 3D camera orbits/reveals or "CHARACTER_ACTION" for Kling physical action) and 8 secondary motion shots ("STATIC_25D" for LTX-2.3 subtle 3D motion).
- Draft beats ONLY; final merging will be decided in Stage 4 after narration timestamps are recorded.
- 1 subject + 1 simple verb + 1 camera state per beat.
- <=30% delta between start_prompt and end_prompt.
- Ban small readable text, crowds, interlocking gears, and tangled fingers.
- Keep the complete spoken narration between 150 and 160 English words. This is a hard timing budget for a 60-second short.
- Write short, continuous sentences that leave space for the visual payoff.
"""
    else:
        prompt = f"""
You are a 3D YouTube Shorts director creating a 30-second (8 shots, 3-4s each) English draft beat sheet for:
"{topic}"

Return JSON with keys: "topic", "character_bible" (fixed visual description of recurring character and main prop), "beats" (array of 8 beat objects with id, narration, movement_class in ["CAMERA_CUTAWAY", "CHARACTER_ACTION", "SECONDARY_MOTION", "STATIC_25D"], camera_preset in ["orbit_right", "orbit_left", "rise_reveal", "slide_right", "dolly_in", ""], scene_id, camera_setup, subject, verb, camera_state, sfx, overlay_label, overlay_arrow, start_prompt, end_prompt).
Rules:
- Structure: Hook in the first 2 seconds of Beat 1 -> Problem -> Failed Attempt -> Payoff.
- Route mix: 4 hero animated shots ("CAMERA_CUTAWAY" for H3 Max 3D camera orbits/reveals or "CHARACTER_ACTION" for Kling physical action) and 4 secondary motion shots ("SECONDARY_MOTION" for LTX-2.3 subtle 3D motion; use "STATIC_25D" only for still diagrams).
- Draft beats ONLY; final merging will be decided in Stage 4 after narration timestamps are recorded.
- 1 subject + 1 simple verb + 1 camera state per beat.
- <=30% delta between start_prompt and end_prompt.
- Ban small readable text, crowds, interlocking gears, and tangled fingers.
- Keep the complete spoken narration between 62 and 70 English words. This is a hard timing budget for a 30-second short.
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
        print(f"[Planner] {dur:.0f}s route mix: {len(beats)} shots ({animated} hero, {secondary} secondary)")
        min_shots = 10 if dur >= 55.0 else 6
        max_hero = 7 if dur >= 55.0 else 5
        if len(beats) < min_shots or animated > max_hero:
            raise ValueError(
                f"Invalid {dur:.0f}s route mix: {len(beats)} shots ({animated} hero, {secondary} secondary). "
                f"Expected >={min_shots} shots with at most {max_hero} hero shots."
            )
    plan["style_mode"] = settings.style_mode
    plan["merge_status"] = "DRAFT_ONLY_PENDING_STAGE4_AUDIO"
    draft_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan
