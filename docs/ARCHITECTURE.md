# Automated 3D YouTube Shorts Architecture (Zack D.–Style Blueprint)

> **Design Target (To Benchmark in Phase 0):** Broad *"What-If / Science / Disasters / History"* 3D explainer Shorts (`30s–45s`, `1080×1920` vertical), engineered for **fast-cut stylized 3D visual quality**, **<3 minutes human review**, and **~$2.65–$3.50 per 30s video** when beats are merged cleanly (or **~$3.80–$4.50** without beat merging).

---

## 1. Clarification: Does "2.5D Fallback" Downgrade the Whole Video?

**No — never.**
* **Clip-level only:** 2.5D camera motion applies **only to individual 1.5–2.5s beats** (either planned emphasis/X-ray beats, or an isolated rescue if a single beat fails QA). It **never** converts the rest of the pipeline or the full video to 2.5D.
* **Still 3D visuals:** Every 2.5D beat uses a **full 3D Blender-style rendered image** (from FLUX 3 / Gemini Flash Image Edit) with fast camera push-in, impact shake, or glowing SVG arrow/X-ray callouts via FFmpeg/Remotion.
* **Your 3D proficiency remains intact:** The merged example budgets **~20 billed generation seconds before trims** across **Wan 2.7** + **Kling 2.6 Pro**, and we will measure the actual usable share in the finished Short.

---

## 2. Final Locked Tech Stack (Configurable Model IDs)

All model IDs are stored in `config.py` for one-line swaps. Runs on **3 API keys** (`Gemini API`, `fal.ai`, `ElevenLabs`) plus local compute (`Python` + `FFmpeg` + `Remotion`).

| Layer | Locked Choice | Verified Specs & Cost Driver |
| :--- | :--- | :--- |
| **Orchestrator & QA UI** | **Python (FastAPI + CLI)** + Web Grid | Runs pipeline, enforces cost caps, serves review grid ($0) |
| **Director / Script / Vision QA** | **Gemini Flash** (Gemini API) | Beat-sheet JSON, physics guardrail, dual-frame & 5-frame clip QA (~$0.01/video) |
| **Anchor 3D Renders** | **FLUX 3 Image** (`blackforestlabs/flux-3/text-to-image`) | Base stylized 3D scenes (~$0.048 per 1K image; FLUX 3 Klein ~$0.009) |
| **Shot-to-Shot Continuity** | **Gemini Flash Image Edit** (fal.ai) | Consecutive poses & matching end-frames from anchor pack (~$0.0398/image) |
| **3D Camera / Cutaway Video** | **Wan 2.7** (`fal-ai/wan/v2.7/image-to-video`) | **2–15s** integer `FLF2V` (720p: **$0.10/sec**, 1080p: $0.15/sec) |
| **Character / Dummy Action Video** | **Kling 2.6 Pro — Audio OFF** (`fal-ai/kling-video/v2.6/pro/image-to-video`) | Native **1080p** character physics at **$0.07/sec**, **5s ($0.35) or 10s ($0.70) min** |
| **Voiceover + Timestamps** | **ElevenLabs Flash / Turbo** | Fast narration + character-to-word alignment parser (~$0.04/1K chars → ~$0.02/30s) |
| **Overlays, Trimming & Export** | **FFmpeg + Remotion** + Local SFX | 2.5D camera motion, SVG arrows/labels, beat trimming, captions, SFX mix ($0) |

---

## 3. End-to-End Workflow Diagram

```mermaid
flowchart TD
    A["1. Topic Input & Hook Check"] --> B["2. Draft Beat-Sheet JSON + Physics Guardrail (Gemini Flash)"]
    B --> C["3. Voiceover + Char-to-Word Timestamps (ElevenLabs Flash/Turbo)"]
    C --> D["4. Timing Lock & Final 5s Beat-Merge Decision"]

    E0["Local 3D Anchor Pack (Cached Style/Character Sheets)"] --> F
    D --> E["5. Anchor Keyframe Gen (FLUX 3 Image)"]
    E --> F["6. Continuity & End-Frames <=30% Delta (Gemini Flash Image Edit)"]
    F --> G{"7. Dual-Frame QA Gate (Gemini Flash)"}
    G -- "Drift / Bad Limbs (Max 2 retries)" --> F
    G -- "Pass" --> H{"8. Cost-Aware Movement Router"}

    H -- "Emphasis / Diagram (~33%)" --> I1["Local 2.5D Motion on 3D Render (FFmpeg/Remotion - $0)"]
    H -- "2s-4s 3D Camera / Cutaway (~33%)" --> I2["Wan 2.7 FLF2V 720p (Integer 2-15s @ $0.10/s)"]
    H -- "Character Action - Merged 5s Slot (~33%)" --> I3["Kling 2.6 Pro generate_audio=false - 1st Gen (5s @ $0.35)"]

    I2 --> J{"9. 5-Frame Filmstrip QA (Initial Screen -> Gemini Flash)"}
    I3 --> J
    J -- "Fail (1 Regeneration / Max 1 retry)" --> H
    J -- "Pass" --> K["10. Clip-Grid QA UI (3-Min Human Check)"]
    I1 --> K

    K -- "1-Click Fix: 2.5D / Cross-Route / Hero" --> H
    K -- "Approve All Tiles" --> L["11. Trim Clips + SVG Arrows/Labels + Captions + SFX -> 1080x1920 .mp4"]
```

---

## 4. Critical Cost & Quality Rules (Addressing Real API Constraints)

### A. Solving Kling's 5-Second Minimum & Wan's Integer Duration
`Kling 2.6 Pro` only outputs **5s ($0.35)** or **10s ($0.70)**, and `Wan 2.7` only accepts **integer** durations (`2, 3, ... 15`s). To prevent wasted spend or API errors:
1. **Merge Consecutive Same-Scene Character Beats (After Stage 4):** Using actual word timestamps from ElevenLabs, pair two adjacent ~2.5s character beats in the same scene/angle into a single **5s Kling generation**, then trim/split at Stage 11.
2. **Explicit Silent Flag on Kling:** Always pass `"generate_audio": false` in the Kling 2.6 Pro payload to lock the `$0.07/s` silent rate.
3. **Integer-Second Rounding on Wan 2.7:** Use `math.ceil(beat_sec)` (minimum `2`s) when calling `fal-ai/wan/v2.7/image-to-video` (e.g., a `2.5s` beat requests `duration: 3` at 720p = `$0.30`), then trim to `2.5s` in FFmpeg.
4. **One Generation First (No Blind Parallelism):** Run **1 generation** on Kling first ($0.35). Trigger **1 regeneration** *only* if Stage 9 QA detects broken physics/morphing (Kling 2.6 Pro exposes no `seed` input).
5. **Verify Output Dimensions:** Check the downloaded Kling clip's actual resolution via `ffprobe` before labeling it 1080p; keep Wan 2.7 at 720p ($0.10/s vs $0.15/s).

### B. Anti-Fallback Rules (Stopping Failures Upfront)
1. **One Action + One Camera Rule:** Force Stage 2 JSON to **1 subject + 1 simple verb + 1 camera state** per beat.
2. **Small Delta Between Start & End Frames (≤30% Change):** Keep camera angle and lighting locked in **Gemini Flash Image Edit**, changing *only* pose/object position slightly so Wan `FLF2V` never has to hallucinate missing geometry.
3. **Banned Visuals List:** Never script **small readable text, multi-person crowds, complex interlocking gears, or tangled fingers**—rewrite into single-object close-ups or glowing **SVG overlay callouts** added cleanly in Stage 11.
4. **Reference-Guided Style Wrapper:** Default to **reference-guided semi-realistic 3D CGI** (`stylized semi-realistic 3D CGI render, soft studio lighting, clean materials; NO motion blur, NO text, NO extra limbs`), or toggle to `matte 3D clay` in `config.py` if you prefer mannequins.
5. **Dual-Frame Vision QA (Before Video Spend):** Gemini Flash inspects `[start_frame, end_frame]` side-by-side before calling Wan/Kling—catching drift on a $0.04 image instead of a $0.20–$0.35 clip.
6. **5-Frame Filmstrip QA:** Extract **5 evenly spaced frames** via FFmpeg from every generated video clip and send them in one Gemini Flash call to catch mid-clip morphing.

---

## 4. Stage 11: Trimming, SVG Overlays & Final Assembly

1. **Exact Beat Trimming:** Trims each 5s Kling or variable Wan clip cleanly to the exact `end_ms - start_ms` window from ElevenLabs timestamps.
2. **SVG / Vector Overlay Layer:** Renders crisp glowing red arrows, pulsing X-ray circles, stress highlights, and short callout labels (`"3000m"`, `"400 PSI"`) directly over the 3D video.
3. **Audio & SFX Sync:** Places local royalty-free SFX (`whoosh`, `crack`, `impact`, `heartbeat`) on beat cuts + subtle background tension bed.
4. **Caption Burn & Export:** Syncs high-contrast word-by-word captions and exports `1080×1920` `.mp4`.

---

## 5. Phase 0: Mandatory $1 Micro-Test & Milestone 1 (Before Building the Full UI)

Benchmark real output quality and pass rates with a **3-beat micro-test (~10s total, ~$0.85–$1.00)** before building the full QA UI:
1. **Beat 1 (`CAMERA_CUTAWAY`):** 1 FLUX 3 anchor + 1 Gemini Edit end-frame → **Wan 2.7 (`duration: 3` @ 720p = $0.30)**, trimmed to 2.5s
2. **Beat 2 (`CHARACTER_ACTION` — Merged 5s Test):** 1 Gemini Edit start frame → **Kling 2.6 Pro (`generate_audio: false`, 5s @ 1080p = $0.35)** covering **two consecutive 2.5s spoken actions**, reviewed at normal speed to verify both halves land on cue
3. **Beat 3 (`STATIC_25D`):** 1 FLUX 3 3D render → **FFmpeg/Remotion zoom + SVG glowing arrow ($0)**

**Milestone 1:** Produce **one complete 30-second Short**, logging actual API spend (including rejected clips) and hands-on review time before building the full web QA grid.

---

## 6. Implementation Blueprint

```text
animod/
├── assets/
│   ├── anchors/               # Cached 3D character/style sheets & studio rooms
│   └── sfx/                   # Royalty-free local whooshes, cracks, impacts, risers
├── docs/
│   └── ARCHITECTURE.md        # This architecture specification
├── src/
│   ├── config.py              # Model IDs (swappable), API keys, budget/retry caps, style prompt
│   ├── planner.py             # Stage 1-2: Gemini Flash script + physics guardrail + draft beats
│   ├── audio.py               # Stage 3-4: ElevenLabs Flash/Turbo + word timestamps
│   ├── keyframes.py           # Stage 5-7: FLUX 3 + Gemini Edit + Dual-Frame QA
│   ├── video_router.py        # Stage 8-9: Wan 2.7 / Kling 2.6 Pro (1-seed) + 5-frame strip QA
│   ├── qa_ui/                 # Stage 10: FastAPI + lightweight clip-grid review UI
│   └── renderer.py            # Stage 11: Trim clips, SVG arrows/labels, captions, SFX & 1080p export
├── runs/                      # Per-video outputs, beat JSONs, logs, cost ledger
└── main.py                    # End-to-end CLI + 3-beat test runner
```

---

## 7. Realistic Unit Economics (Per 30s Video)

| Component | Merged-Beat Hybrid *(Target)* | Unmerged Kling / Standard Retry |
| :--- | :--- | :--- |
| **Gemini Flash** (Script + Dual-Frame QA + 5-Frame QA) | ~$0.01 | ~$0.01 |
| **Keyframes** (FLUX 3 + Gemini Flash Edit, ~12 imgs w/ retries) | ~$0.50 | ~$0.55 |
| **Wan 2.7 720p** (~10s across 3–4 beats @ $0.10/s) | ~$1.00 | ~$1.25 |
| **Kling 2.6 Pro 1080p, Audio OFF** (2 merged 5s vs 4 separate 5s @ $0.35) | ~$0.70 | ~$1.40 |
| **Retry Buffer** (~25% on video clips) | ~$0.43 | ~$0.66 |
| **ElevenLabs Flash/Turbo** (~500 chars) | ~$0.02 | ~$0.02 |
| **FFmpeg / Remotion (2.5D, Trim, SVG Overlays, SFX)** | $0.00 | $0.00 |
| **Estimated Total Per 30s Short** | **~$2.65 – $3.15** | **~$3.85 – $4.50** |

> **Hard Cost Guardrail & Idempotency:** Enforce `MAX_IMAGE_RETRIES=2`, `MAX_VIDEO_RETRIES=1`, and `MAX_RUN_COST_USD=4.50` in `config.py`. **Reserve** the estimated charge before each paid API call, **save the provider job ID** to resume polling after a timeout, and if a submission times out *before* receiving a job ID, mark it **`UNKNOWN`** and reconcile before retrying so a rerun never double-buys the same clip.
