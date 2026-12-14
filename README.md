# animod — Automated 3D YouTube Shorts CLI Prototype

Phase 0 CLI prototype implementing [ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Setup

1. Copy `.env.example` to `.env`:
   - **Standard Explainer Mode (`phase0-test` / `run`):** fill in `GEMINI_API_KEY`, `FAL_KEY`, and `ELEVENLABS_API_KEY`.
   - **Clone Mode (`clone`):** uses local **Google Cloud Vertex AI Application Default Credentials (ADC)** — no `GEMINI_API_KEY` or `FAL_KEY` required (`fal` is disabled for Clone Mode). Run `gcloud auth application-default login` locally and set `VERTEX_PROJECT_ID` (or `GOOGLE_CLOUD_PROJECT`). Add `ELEVENLABS_API_KEY` when generating Clone Mode narration (`src/clone_audio.py`).
2. Verify zero-spend Vertex AI ADC, project ID, and model/endpoint access before any paid Clone Mode calls:
   ```powershell
   python -m src.vertex_client
   ```
3. Ensure `ffmpeg` and `ffprobe` are installed and on `PATH`.
4. Install Python dependencies (`pip install google-auth` recommended for Vertex ADC):
   ```powershell
   pip install -r requirements.txt
   ```

## Phase 0 (~10s 3-Beat Micro-Test)

```powershell
python main.py phase0-test --topic "What happens if a submarine window cracks at 3000 meters?"
```

### Temporary free visual generation

Use a Cloudflare **Workers Free** account and set `CLOUDFLARE_ACCOUNT_ID` and
`CLOUDFLARE_API_TOKEN` (use Cloudflare's Workers AI API Token template) in `.env`. The mode uses
[FLUX.1 Schnell](https://developers.cloudflare.com/workers-ai/models/flux-1-schnell/)
within the [Workers Free daily allocation](https://developers.cloudflare.com/workers-ai/platform/pricing/).
Gemini planning and ElevenLabs narration still use their respective quotas.

```powershell
python main.py phase0-test --topic "Why does a spinning wheel look like it turns backward?" --run-id free-wheel --free-visuals
```

Set `HF_TOKEN` in `.env` to enable automatic Wan 2.2 motion for action and
camera reveal beats up to five seconds. The mode uses the public Hugging Face
Space and its available GPU quota. If a motion request fails, the run summary
records the fallback to a keyframe. FFmpeg adds camera movement to the stills.
To supply a motion clip yourself, use a keyframe and the beat's action from
`runs/free-wheel/final_plan.json` in a
[Wan 2.2 image-to-video Space](https://huggingface.co/spaces/zerogpu-aoti/wan2-2-fp8da-aoti-faster),
subject to its GPU quota. Save each clip as `runs/free-wheel/videos/beat_<id>.mp4`
and rerun the same command to assemble it with the cached narration and timing.
Supply a portrait clip at least as long as the beat. For deliberate 2.5D beats
or manual continuity fixes, put a custom still at
`runs/free-wheel/keyframes/beat_<id>.png` (JPEG and WebP also work).
If every beat has a supplied clip or still, Cloudflare credentials are optional.

When fal.ai credits are available, omit `--free-visuals` and use a fresh run ID
to return to the paid image, continuity, motion, and QA stages.

### Clone Mode (Vertex AI ADC Only: `plan-only -> approval gate -> pilot`)

Clone Mode routes **exclusively** through Google Cloud Vertex AI via local ADC (`gemini-nano-banana-3` on `global`, `veo-3.1-fast-generate-001` on `us-central1` at `720p` / `9:16` / `4|6|8s` / `generateAudio: false`, and configurable `VERTEX_VISION_MODEL` for QA). `fal`, Kling, H3 Max, and LTX are removed from Clone Mode. Full-run Google spend is capped at `$6.00` (`MAX_GOOGLE_RUN_COST_USD`); ElevenLabs narration (`src/clone_audio.py`) is tracked separately.

1. **Zero-spend plan & reference extraction (`--plan-only`):**
   ```powershell
   python main.py clone --input "<source_video.mp4>" --pilot --plan-only
   ```
   Probes exact rational timebase, detects real transitions (`hard_cut` / `dissolve` / `wipe` / `continuous_move`), extracts reference PNGs (with `source_frame_index` and burned-in caption removal flags), and writes `runs/<run_id>/pilot_manifest.json` with zero paid calls.
2. **Review & Approval Gate -> Pilot Execution (`--pilot --approve`):**
   Review/edit prompts in `pilot_manifest.json`, then run `--pilot` (stops after keyframes + cost estimate for approval; pass `--approve` to authorize Veo 3.1 Fast generation and silent+narration assembly):
   ```powershell
   python main.py clone --input "<source_video.mp4>" --run-id <run_id> --pilot
   python main.py clone --input "<source_video.mp4>" --run-id <run_id> --pilot --approve --side-by-side
   ```

### Other Commands
- `python -m src.vertex_client` — Zero-spend check of local ADC credentials, GCP project ID, and Vertex AI endpoint/model availability.
- `python main.py clone --input <video.mp4> --dry-run` — Preview Clone Mode cost estimates without paid calls.
- `python main.py reconcile --run-id <run_id>` — Resume `SUBMITTED` Vertex/fal jobs or reconcile `UNKNOWN` entries before retrying.
- `python main.py report --run-id <run_id>` — Print per-request cost ledger, billed seconds, usable footage share, and timing summary.
