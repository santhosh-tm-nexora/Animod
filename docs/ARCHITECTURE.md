# animod — Automated 3D Animation & Video Cloning Architecture

> **Target Architecture:** Unified `1080×1920` (9:16, 30 fps) AI-directed, code-assembled 3D animation engine supporting **Original Mode** (from a script/topic) and **Clone Mode** (recreating an existing video) using **Google Cloud Vertex AI (ADC)** + **ElevenLabs** + **local FFmpeg/Pillow**.

---

## 1. Tech Stack & Model IDs (`src/config.py`)

Runs on **local Google Cloud Vertex AI ADC** (`gcloud auth application-default login` + `VERTEX_PROJECT_ID`) for all Google generation and vision/QA calls, plus **`ELEVENLABS_API_KEY`** for narration, and local **Python + FFmpeg / FFprobe**.

| Layer | Configured Model / Tool | Role & Billing Basis |
| :--- | :--- | :--- |
| **CLI & Orchestrator** | `main.py` + `src/ledger.py` | Pipeline runner, `--plan-only`, `--dry-run`, `--approve`, `reconcile`, `report`; `$6.00` Google cap (`MAX_GOOGLE_RUN_COST_USD`) |
| **Director / Vision / QA** | **Vertex Gemini** (`VERTEX_VISION_MODEL`, default `gemini-2.5-flash` on `VERTEX_VISION_LOCATION`) | Shot/beat planning, keyframe layout & identity QA, 5-frame + dense action video QA (`check_vertex_access()` verifies model before use) |
| **Keyframes & Anchors** | **Nano Banana 3** (`VERTEX_NANO_BANANA_MODEL`, default `gemini-nano-banana-3` on `global`) | Text-to-image and multi-reference image editing with original-derived anchors (~$0.034 / 1K output + image input charges; `gemini-nano-banana-2.1` fallback only after explicit approval) |
| **Video Generation** | **Veo 3.1 Fast** (`VERTEX_VEO_MODEL`, default `veo-3.1-fast-generate-001` on `us-central1`) | Start-frame I2V and First+Last-Frame interpolation; explicit `720p`, `9:16`, `4/6/8s`, `generateAudio: false` (~$0.08/s) |
| **Narration & Word Timings** | **ElevenLabs** (`eleven_flash_v2_5`, `src/audio.py` / `src/clone_audio.py`) | English TTS + word-level timestamps (`provider="elevenlabs"`, tracked separately from the `$6.00` Google cap) |
| **Assembly, Overlays & Export** | **Local FFmpeg + Pillow** (`src/renderer.py` / `src/cloner.py`) | In-point trim (`-ss`/`-t`), `0.90–1.10x` retime cap, `.ass` word captions, SFX/music, side-by-side comparison ($0) |

---

## 2. Unified End-to-End Workflow Diagram

```mermaid
flowchart TD
    subgraph ModeA["Original Mode (Script / Topic)"]
        A1["Topic + Optional --facts-file"] --> A2["Beat-Sheet Planner (src/planner.py / Vertex Gemini)"]
        A2 --> A3["ElevenLabs TTS + Word Timings (src/audio.py)"]
        A3 --> A4["4/6/8s Take Windows"]
    end

    subgraph ModeB["Clone Mode (Reference Video)"]
        B1["Source MP4 + Optional --pilot"] --> B2["FFmpeg Probe + Real Transitions (source_edit)"]
        B2 --> B3["Shot & Camera-Journey Plan (generation_plan)"]
        B3 --> B4{"--plan-only?"}
        B4 -- "Yes" --> B5["Stop at pilot_manifest.json ($0 Paid Calls)"]
        B5 -. "Review & Resume" .-> P0
    end

    A4 --> P0["Preflight: check_vertex_access() + CostLedger Cap ($6.00 Google)"]
    B4 -- "No" --> P0

    P0 -- "Fail / Over Cap" --> P1["Abort Before Any Paid Call"]
    P0 -- "Pass" --> K1["Nano Banana 3 Keyframes (global) + Pre-Veo Vision QA"]
    K1 --> G1{"Approval Gate (--approve for Pilot)"}
    G1 -- "Approved" --> V1["Veo 3.1 Fast (us-central1): 720p, 9:16, 4/6/8s, generateAudio: false"]

    V1 --> Q1["5-Frame + Dense Action QA (0.3s Cue Tolerance)"]
    Q1 -- "Timing Offset" --> Q2["Shift Trim (-ss/-t) & Recheck ($0)"]
    Q2 --> Q1
    Q1 -- "Fail (Max 1 Diagnosed Retry)" --> V1
    Q1 -- "2nd Fail / Missing QA" --> Q3["Block Assembly & Flag for Review"]

    Q1 -- "Pass" --> R1["Trim / Capped Retime (0.90-1.10x) + Silent Veo Concat"]
    R1 --> R2["Silent Pilot Output OR ElevenLabs Narration + .ass Captions"]
    R2 --> R3["Export 1080x1920 MP4 + Optional Side-by-Side Comparison"]
```

---

## 3. Core Pipeline Guarantees

### A. Two-Record Clone Planning & `plan-only`

- **`source_edit`**: Records exact rational timebase (`30000/1001`), zero-based half-open `[start_frame, end_frame)` segments, and real transitions (`hard_cut`, `dissolve` with overlap range, `wipe`, `continuous_move`) validated for gaps and overlaps.
- **`generation_plan`**: Tracks Veo `4/6/8s` takes, retained frame ranges, `0.90–1.10x` playback-speed cap (`retained_source_dur / target_edit_dur`, failing rather than silently clamping), and QA criteria.
- **Zero-Spend `plan-only`**: Probes the source, extracts reference PNGs in one FFmpeg pass, cleans temporary `_strip_*`/`_tmp_*` files, and writes `pilot_manifest.json` with zero paid API calls.

### B. Pre-Spend Validation, Ledger & Reconciliation (`src/vertex_client.py`, `src/ledger.py`)

- **Zero-Spend ADC Check (`check_vertex_access`)**: `python -m src.vertex_client` verifies local ADC tokens, `VERTEX_PROJECT_ID`, `global` / `us-central1` endpoints, and model availability via `GET` requests only, marking unverified models rather than assuming they exist.
- **Payload Enforcement**: `validate_veo_payload()` enforces `resolution="720p"`, `aspectRatio="9:16"`, `durationSeconds` in `(4, 6, 8)`, and `generateAudio=False` before reservation or submission.
- **Idempotent Ledger**: Reserves estimated cost before calling Google, persists operation IDs immediately via `mark_submitted`, resumes polling on interrupted runs, marks timeouts/5xx as `UNKNOWN` for `python main.py reconcile`, and enforces `MAX_GOOGLE_RUN_COST_USD=6.00` (with ElevenLabs tracked separately).

### C. QA, Trim & Audio Assembly (`src/cloner.py`, `src/clone_audio.py`, `src/renderer.py`)

- **Fail-Closed QA**: Missing `'pass'` keys or failed/missing `keyframe_qa` / `video_qa` block assembly.
- **Trim-First & In-Point Search**: `find_best_in_point()` selects `-ss`/`-t` within the Veo clip to cover the action window before any retry.
- **Audio & Captions**: Pilot mode outputs silent video (`cloned_output_silent.mp4`, no source audio, no `-shortest`). Full narrated assembly uses `src/clone_audio.py` with ElevenLabs narration, `.ass` word-level captions, and cut-timing verification.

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
│   ├── config.py              # Swappable Google/ElevenLabs model IDs, unit costs, caps
│   ├── ledger.py              # CostLedger reservations, commits, UNKNOWN reconciliation
│   ├── vertex_client.py       # Vertex AI ADC client (Nano Banana 3, Veo 3.1 Fast, Vision QA, check_vertex_access)
│   ├── veo_client.py          # Veo payload validation, 0.90-1.10x bucket snap, Vertex routing
│   ├── planner.py             # Original Mode beat-sheet planner
│   ├── audio.py               # Original Mode ElevenLabs TTS + word timings
│   ├── keyframes.py           # Keyframe generation & Continuity QA
│   ├── clone_audio.py         # Clone Mode ElevenLabs TTS, .ass captions, cut-timing check & FFmpeg mux
│   ├── cloner.py              # Clone Mode pipeline (plan-only, pilot approval gate, Nano Banana/Veo, QA, assembly)
│   └── renderer.py            # FFmpeg assembly, timed overlays, captions, SFX/music, export
├── runs/                      # Per-run manifests, frames, audio, clips, ledger, outputs
└── main.py                    # CLI: phase0-test, run, clone, reconcile, report
```

---

## 5. Typical CLI Commands

```powershell
# 1. Verify Vertex AI ADC & model access ($0)
python -m src.vertex_client

# 2. Clone Mode: local plan-only pilot manifest ($0)
python main.py clone --input path\to\original.mp4 --pilot --plan-only

# 3. Clone Mode: run pilot keyframes -> pause at approval gate -> run approved Veo pilot
python main.py clone --input path\to\original.mp4 --run-id <run_id> --pilot
python main.py clone --input path\to\original.mp4 --run-id <run_id> --pilot --approve --side-by-side

# 4. Original Mode: script-driven Short
python main.py run --topic "Your topic" --facts-file facts.txt --plan-only
```
