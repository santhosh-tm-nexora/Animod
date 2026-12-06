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

### Other Commands
- `python main.py reconcile --run-id <run_id>` — Reconcile any `UNKNOWN` / `IN_PROGRESS` provider jobs before resuming.
- `python main.py report --run-id <run_id>` — Print per-request cost ledger, billed seconds, usable footage share, and timing summary.
