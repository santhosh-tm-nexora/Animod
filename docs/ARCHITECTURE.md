# animod — Automated 3D YouTube Shorts Architecture

> **Current Implementation:** Story-driven `1080×1920` (9:16, 30 fps) 3D animated explainer Shorts in English. Supports script-driven duration (or explicit `--duration 30` / `60`), manual `--facts-file` grounding, `--plan-only` script review, `--dry-run` full-run preflight pricing, and `--skip-fal` / `--free-visuals` local testing.

---

## 1. Tech Stack & Swappable Model IDs (`src/config.py`)

Runs on **3 API keys** (`GEMINI_API_KEY`, `ELEVENLABS_API_KEY`, `FAL_KEY`) plus local **Python** + **FFmpeg / FFprobe**.

| Layer | Configured Model / Tool | Role & Billing Basis |
| :--- | :--- | :--- |
| **CLI & Orchestrator** | `main.py` + `src/ledger.py` | Pipeline runner, `--plan-only`, `--dry-run`, `reconcile`, `report`, `MAX_RUN_COST_USD=7.50` ($0) |
| **Director / Continuity / QA** | **Gemini 3.8 Flash** (`GEMINI_FLASH_MODEL`) | Story-driven beat-sheet JSON, Continuity Vision QA, 5-frame clip QA (`timeout=(30, 600)`) |
| **Narration & Word Timings** | **ElevenLabs** (`eleven_flash_v2_5`) | English TTS + word-level timestamps; cached by `speech_hash` (`voice_id`, `model`, lines) |
| **Anchor 3D Keyframes** | **FLUX 3** (`blackforestlabs/flux-3/text-to-image`) | Initial 9:16 3D CGI keyframe (~$0.048 / 1K image) |
| **Shot Continuity Frames** | **Gemini 2.5 Flash Image Edit** (`fal-ai/gemini-25-flash-image/edit`) | Subsequent shots anchored via `continuity_id` / `assets/anchors/` (~$0.0398 / image) |
| **3D Camera Orbits & Reveals** | **H3 Max** (`minimax/h3-max/camera-controls`) | `CAMERA_CUTAWAY`: 5–15s @ `768P` using explicit `free_camera_preset` or `camera_trajectory` (~$0.08/s) |
| **Character / Physical Action** | **Kling 2.6 Pro** (`fal-ai/kling-video/v2.6/pro/image-to-video`) | `CHARACTER_ACTION`: 5s ($0.35) or 10s ($0.70) silent (`generate_audio=false`, `$0.07/s`) |
| **Supporting Motion** | **LTX-2.3 22B** (`fal-ai/ltx-2.3-22b/image-to-video`) | `SECONDARY_MOTION`: `720×1280`, `121` frames @ `25` fps (`4.84s`, pixel-billed via `LTX_VIDEO_CONFIG`) |
| **Clone Keyframes** | **Nano Banana** (`NANO_BANANA_MODEL`, default `gemini-2.5-flash-image`) | `clone` mode: re-renders source frames with canonical character anchor (~$0.039 / image) |
| **Clone Video** | **Veo Fast** (`VEO_MODEL`, default `veo-3.1-fast-generate-001`) | `clone` mode: First+Last Frame or Start-Only I2V (`4/6/8s`, ~$0.08/s) |
| **Assembly, Overlays & Export** | **Local FFmpeg + Pillow** (`src/renderer.py` / `src/cloner.py`) | `STATIC_25D` holds/pans, timed SVG/PNG callouts, `.ass` word captions, SFX + ducked music ($0) |

---

## 2. End-to-End Workflow Diagram

```mermaid
flowchart TD
    A["1. Topic + Optional --facts-file"] --> B["2. Story-Driven Draft Beat Sheet (src/planner.py / Gemini Flash)"]
    B --> C{"--plan-only?"}
    C -- "Yes" --> C1["Stop at draft_plan.json for Human Script Review"]
    C1 -. "Resume with --run-id" .-> D
    C -- "No" --> D["3. ElevenLabs TTS + Word Timings (src/audio.py, cached by speech_hash)"]
    D --> E["4. Stage 4 Window Lock (next_start - start_sec, incl. pauses)"]
    E --> F{"--dry-run?"}
    F -- "Yes" --> F1["Print Routes, Billed Settings & Full Cost Estimate ($0 fal)"]
    F -- "No" --> G["5. Preflight Gate: validate_and_price_plan()"]

    G -- "Empty / Unknown Route / Duration Exceeded / Invalid H3 Move / Over Cap" --> G1["Abort Before Any fal.ai Spend"]
    G -- "Pass" --> H["6. Start Keyframes + Anchor Continuity QA (src/keyframes.py)"]
    H --> I{"7. Movement Router (src/video_router.py)"}

    I -- "CAMERA_CUTAWAY (5-15s)" --> J1["H3 Max 768P (free_camera_preset / camera_trajectory)"]
    I -- "CHARACTER_ACTION (5s or 10s)" --> J2["Kling 2.6 Pro (generate_audio=false)"]
    I -- "SECONDARY_MOTION (<=4.84s)" --> J3["LTX-2.3 22B (720x1280, 121f @ 25fps)"]
    I -- "STATIC_25D" --> J4["Local Still Hold / Explicit still_motion ($0)"]

    J1 --> K["8. ffprobe + Content-Hashed 5-Frame Strip QA (Gemini Flash)"]
    J2 --> K
    J3 --> K
    K -- "Fail (Max 1 retry) -> Exhausted" --> J4
    K -- "Pass" --> L["9. Stage 11 Assembly (src/renderer.py)"]
    J4 --> L

    L --> M["10. Export 1080x1920 @ 30fps MP4 + ffprobe Verification -> Human Review"]
```

---

## 3. Core Pipeline Guarantees

### A. Story-Driven Planning & Checkpoints
- **No Forced Shot Quotas:** `src/planner.py` lets Gemini choose the shot count, pacing, and route mix based on what each story needs (including omitting LTX or using longer continuous Kling/H3 shots).
- **Optional Target Duration:** Leaving `--duration` unset (`0`) exports at the natural ElevenLabs voiceover duration (`1.0x` audio speed, no `atempo` stretching). Setting `--duration 30` or `60` enables word-count checks and exact duration retiming.
- **Safe Resume (`speech_hash`):** Editing camera presets, prompts, or routes in `draft_plan.json` and resuming with `--run-id` reuses cached `narration.mp3` and `word_timings.json` while rebuilding shot windows and merges. Editing any spoken line triggers a fresh TTS job.

### B. Pre-Spend Validation & Cache Integrity
- **Preflight (`validate_and_price_plan`):** Rejects empty plans, unknown `movement_class` routes, unsupported H3 `camera_preset` values, shots longer than the chosen model can cover (`>15s` H3, `>10s` Kling, `>4.84s` LTX), and plans whose worst-case cost (committed spend + keyframes + video + retries) exceeds `MAX_RUN_COST_USD`.
- **Content-Hashed Caches:** Keyframes hash `start_prompt + anchor` (`kf_hash`), video clips hash `model_id + payload` (`req_hash`), and 5-frame QA strips/verdicts hash the `.mp4` bytes (`clip_hash`).
- **Idempotent Ledger (`src/ledger.py`):** Tracks every provider request in `ledger.jsonl`; interrupted `SUBMITTED` fal.ai jobs are resumed via `fal.resume_submitted()`, and ambiguous timeouts are marked `UNKNOWN` for `python main.py reconcile`.

### C. Stage 11 Rendering (`src/renderer.py`)
- **Still Shots:** `STATIC_25D` defaults to a **steady hold** (`still_motion="hold"`), applying push/pull/pan only when explicitly requested.
- **Timed Overlays:** Supports whole-shot callouts or shot-relative / spoken-cue timing (`overlay_start_sec`, `overlay_end_sec`, `overlay_cue`) via FFmpeg `enable='between(t,...)'`.
- **Audio & Export:** Burns centered `.ass` word-by-word captions, mixes local `assets/sfx/` cues and optional looped `assets/music/` at `volume=0.12`, exports `runs/<run_id>/final_short.mp4`, and verifies `1080×1920` and duration via `probe_video()`.

---

## 4. Repository Structure

```text
animod/
├── assets/
│   ├── anchors/               # Optional local character/prop reference images
│   ├── music/                 # Optional background music (.mp3/.wav, auto-ducked at 0.12)
│   └── sfx/                   # Optional local SFX cues (.wav/.mp3)
├── docs/
│   └── ARCHITECTURE.md        # Current architecture specification
├── src/
│   ├── config.py              # Swappable model IDs, unit costs, retry/budget caps
│   ├── ledger.py              # CostLedger reservations, commits, UNKNOWN reconciliation
│   ├── gemini_client.py       # Gemini Flash REST client (timeout=(30,600), 429/503 retry)
│   ├── fal_queue.py           # fal.ai queue client with resume_submitted()
│   ├── planner.py             # Story-driven draft beat-sheet + Phase 0 3-model pilot
│   ├── audio.py               # ElevenLabs TTS, speech_hash cache, Stage 4 window lock
│   ├── keyframes.py           # FLUX 3 / Gemini Edit start frames + Continuity QA
│   ├── free_visuals.py        # Optional --free-visuals local/free frame preparation
│   ├── video_router.py        # Preflight + H3 Max / Kling / LTX-2.3 routing + 5-frame QA
│   ├── veo_client.py          # Google Veo REST client (predictLongRunning + CostLedger)
│   ├── cloner.py              # Video cloning pipeline (segmentation, Nano Banana, Veo, trim/retime)
│   └── renderer.py            # FFmpeg assembly, timed overlays, captions, SFX/music, export
├── runs/                      # Per-run drafts, plans, audio, clips, ledger, final_short.mp4
└── main.py                    # CLI: phase0-test, run, clone, reconcile, report
```

---

## 5. Typical CLI Commands

```powershell
# 1. Generate script only (review draft_plan.json before TTS or fal.ai spend)
python main.py phase0-test --topic "Your topic" --plan-only

# 2. Preview routes, billed settings, and full cost estimate ($0 fal.ai spend)
python main.py phase0-test --topic "Your topic" --run-id <run_id> --dry-run

# 3. Run full 3-model pilot or story-driven Short (stops at final_short.mp4 for review)
python main.py phase0-test --topic "Your topic" --run-id <run_id>
python main.py run --topic "Your topic" --facts-file facts.txt --plan-only

# 4. Clone an existing video with Nano Banana + Veo Fast (preview cost first)
python main.py clone --input path\to\original.mp4 --dry-run
python main.py clone --input path\to\original.mp4 --side-by-side
```
