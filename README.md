# animod — Automated 3D YouTube Shorts CLI Prototype

Phase 0 CLI prototype implementing [ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Setup

1. Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY`, `FAL_KEY`, and `ELEVENLABS_API_KEY`.
2. Ensure `ffmpeg` and `ffprobe` are installed and on `PATH`.
3. Install Python dependencies:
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

### Other Commands
- `python main.py clone --input <video.mp4> --dry-run` — Segment a source video (`4s–8s` takes), analyze with Gemini Vision, and print Nano Banana + Veo Fast cost estimates.
- `python main.py clone --input <video.mp4> --side-by-side` — Clone a video using Google-only Nano Banana + Veo Fast (`veo-3.1-fast-generate-001`) and export `cloned_output.mp4` + `comparison_side_by_side.mp4`.
- `python main.py reconcile --run-id <run_id>` — Reconcile any `UNKNOWN` / `IN_PROGRESS` provider jobs before resuming.
- `python main.py report --run-id <run_id>` — Print per-request cost ledger, billed seconds, usable footage share, and timing summary.
