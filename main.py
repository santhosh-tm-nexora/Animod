"""animod CLI entrypoint: Phase 0 micro-test, full 30s run, reconciliation, and cost reporting."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

from src.audio import generate_audio_and_finalize_beats
from src.config import RUNS_DIR, Settings
from src.fal_queue import FalQueueClient
from src.free_visuals import prepare_free_visuals
from src.gemini_client import GeminiFlashClient
from src.keyframes import generate_and_qa_keyframes
from src.ledger import CostLedger
from src.planner import generate_draft_plan
from src.renderer import render_final_short
from src.video_router import dry_run_video_routes, probe_video, route_and_generate_videos, validate_and_price_plan


def _new_run_id(prefix: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}"


def _generate_placeholder_keyframes(plan: dict, settings: Settings, run_dir: Path) -> dict:
    """Use local beat_<id> frames/videos if present, otherwise create 1080x1920 placeholders."""
    from PIL import Image, ImageDraw, ImageFont

    kf_dir = run_dir / "keyframes"
    vid_dir = run_dir / "videos"
    kf_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()

    for beat in plan["beats"]:
        bid = beat["id"]
        local_mp4 = vid_dir / f"beat_{bid}.mp4"
        if local_mp4.exists():
            beat["raw_video_path"] = str(local_mp4)
            beat["video_status"] = "LOCAL_VIDEO"
            beat["fallback_note"] = "Using local video clip (--skip-fal)"
            continue

        local_img = next((p for p in (kf_dir / f"beat_{bid}.png", kf_dir / f"beat_{bid}.jpg") if p.exists()), None)
        if local_img is not None:
            beat["start_frame_path"] = str(local_img)
            beat["video_status"] = "LOCAL_IMAGE_25D"
            beat["fallback_note"] = "Using local keyframe via 2.5D motion (--skip-fal)"
            continue

        frame_path = kf_dir / f"beat_{bid}_placeholder.png"
        img = Image.new("RGB", (settings.target_width, settings.target_height), (18, 22, 34))
        draw = ImageDraw.Draw(img)
        draw.rectangle(
            (60, 180, settings.target_width - 60, settings.target_height - 180),
            outline=(70, 130, 220),
            width=4,
        )
        text = f"BEAT {bid} ({beat.get('movement_class', '2.5D')})\n\n{beat.get('narration', '')[:140]}"
        draw.multiline_text((100, 320), text, fill=(235, 240, 250), font=font, spacing=10)
        img.save(frame_path)
        beat["start_frame_path"] = str(frame_path)
        beat["video_status"] = "SKIPPED_FAL_25D"
        beat["fallback_note"] = "Skipped fal.ai (--skip-fal); rendered via local 2.5D motion"
    return plan


def _execute_pipeline(
    *, topic: str, run_id: str, phase0: bool, skip_fal: bool = False, free_visuals: bool = False,
    review_script: bool = False, plan_only: bool = False, dry_run: bool = False, duration: int | None = None,
    facts_file: str = "",
) -> None:
    settings = Settings()
    use_fal = not (skip_fal or free_visuals or plan_only or dry_run)
    missing = settings.validate_keys(require_fal=use_fal)
    if missing:
        print(f"ERROR: Missing required API keys in .env: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)

    run_dir = RUNS_DIR / run_id
    ledger = CostLedger(run_dir, max_run_cost_usd=settings.max_run_cost_usd)
    gemini = GeminiFlashClient(settings, ledger)

    if use_fal:
        fal = FalQueueClient(settings, ledger)
        # Resume any pending SUBMITTED jobs before starting new work
        resumed = fal.resume_submitted()
        if resumed:
            print(f"Resumed {len(resumed)} pending fal.ai job(s): {resumed}")
    else:
        fal = None

    facts_text = Path(facts_file).read_text(encoding="utf-8") if facts_file else ""
    print(f"[1-2] Generating draft beat sheet -> {run_dir}")
    draft_plan = generate_draft_plan(
        topic=topic, settings=settings, gemini=gemini, run_dir=run_dir,
        phase0=phase0, target_duration_sec=10.0 if phase0 else (float(duration) if duration else None),
        facts_text=facts_text,
    )
    if plan_only:
        print(f"\n[PLAN-ONLY] Draft saved to: {run_dir / 'draft_plan.json'}")
        print(f"Review/edit the script, then continue with:\n  python main.py {'phase0-test' if phase0 else 'run'} --topic \"{topic}\" --run-id {run_id}")
        return

    print("[3-4] Generating narration + word timings + Stage 4 merge decisions...")
    final_plan = generate_audio_and_finalize_beats(
        draft_plan=draft_plan, settings=settings, ledger=ledger, run_dir=run_dir
    )
    if dry_run:
        validate_and_price_plan(final_plan, settings, ledger=ledger)
        return
    if review_script:
        print(f"Narration review: {final_plan['total_audio_sec']:.2f}s")
        print(f"Audio: {final_plan['audio_path']}")
        for beat in final_plan["beats"]:
            print(f"{beat['id']}. {beat['narration']}")
        print("Run the same command without --review-script after reviewing the narration.")
        return

    if free_visuals:
        print("[5-9] Preparing FLUX.1 Schnell keyframes and imported motion clips...")
        try:
            final_plan = prepare_free_visuals(final_plan, run_dir)
        except (ValueError, OSError) as exc:
            sys.exit(f"Free visuals failed: {exc}")
    elif skip_fal:
        print("[5-9] Skipping fal.ai image/video calls (--skip-fal); generating local 2.5D placeholder frames...")
        final_plan = _generate_placeholder_keyframes(final_plan, settings, run_dir)
    else:
        validate_and_price_plan(final_plan, settings, ledger=ledger)
        print("[5-7] Generating keyframes & Continuity Vision QA...")
        final_plan = generate_and_qa_keyframes(
            plan=final_plan, settings=settings, fal=fal, gemini=gemini, run_dir=run_dir
        )

        print("[8-9] Routing video generation (H3 Max / Kling 2.6 Pro / LTX-2.3) + 5-frame QA...")
        final_plan = route_and_generate_videos(
            plan=final_plan, settings=settings, fal=fal, gemini=gemini, run_dir=run_dir
        )

    print("[11] Trimming clips, rendering overlays/captions, and exporting 1080x1920 MP4...")
    render_stats = render_final_short(plan=final_plan, settings=settings, run_dir=run_dir)
    export_probe = probe_video(Path(render_stats["final_mp4"]))
    if export_probe["width"] != settings.target_width or export_probe["height"] != settings.target_height or export_probe["duration_sec"] <= 0:
        raise RuntimeError(f"Exported MP4 failed format check: {export_probe}")
    print(f"Verified export: {export_probe['width']}x{export_probe['height']}, {export_probe['duration_sec']:.2f}s")

    summary = {
        "run_id": run_id,
        "topic": topic,
        "phase0": phase0,
        "render_stats": render_stats,
        "total_committed_usd": round(ledger.committed_usd(), 4),
        "beats": [
            {
                "id": b["id"],
                "movement_class": b["movement_class"],
                "start_sec": b.get("start_sec"),
                "end_sec": b.get("end_sec"),
                "duration_sec": b.get("duration_sec"),
                "billed_video_sec": b.get("billed_video_sec", 0.0),
                "video_status": b.get("video_status"),
                "probed_video": b.get("probed_video"),
                "fallback_note": b.get("fallback_note", ""),
            }
            for b in final_plan["beats"]
        ],
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _print_report(run_dir, ledger, summary)


def _print_report(run_dir: Path, ledger: CostLedger, summary: dict | None = None) -> None:
    print("\n=== PER-REQUEST COST LEDGER ===")
    for row in ledger.summary_rows():
        print(
            f"{row['entry_id']} | {row['status']:15s} | {row['step_key']:26s} | "
            f"job={row['job_id']} | est=${row['est_usd']:.4f} | actual=${row['actual_usd']:.4f} | "
            f"sec={row['billed_sec']} ({row['units']})"
        )
    print(f"TOTAL COMMITTED SPEND: ${ledger.committed_usd():.4f} / CAP ${ledger.max_run_cost_usd:.2f}")

    if summary:
        rs = summary["render_stats"]
        print("\n=== DELIVERABLE & TIMING SUMMARY ===")
        print(f"Output MP4        : {rs['final_mp4']}")
        print(f"Final Duration    : {rs['total_final_sec']}s")
        print(
            f"Usable Generated  : {rs['usable_ai_video_sec']}s AI video + "
            f"{rs['usable_25d_sec']}s 2.5D ({rs['usable_ai_share_pct']}% AI footage)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="animod Automated 3D Shorts CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("phase0-test", help="Run Phase 0 ~10s 3-beat narrated micro-test")
    p0.add_argument("--topic", required=True, help="Short explainer topic")
    p0.add_argument("--run-id", default="", help="Optional existing run_id to resume")

    p_run = sub.add_parser("run", help="Run 30s (default) or 60s Short pipeline")
    p_run.add_argument("--topic", required=True)
    p_run.add_argument("--run-id", default="")
    p_run.add_argument("--duration", type=int, default=0, help="Optional target duration in seconds (0 = script-driven)")
    for command in (p0, p_run):
        command.add_argument("--facts-file", default="", help="Optional path to approved facts & source URLs")
        command.add_argument("--plan-only", action="store_true", help="Stop after draft_plan.json before ElevenLabs TTS")
        command.add_argument("--dry-run", action="store_true", help="Preview video routes, settings, and cost without fal.ai spend")
        command.add_argument("--review-script", action="store_true", help="Stop after narration for review")
        visuals = command.add_mutually_exclusive_group()
        visuals.add_argument("--skip-fal", action="store_true", help="Preview with local media or placeholders")
        visuals.add_argument("--free-visuals", action="store_true", help="Use FLUX.1 Schnell and optional local motion clips")

    p_rec = sub.add_parser("reconcile", help="Inspect or resolve UNKNOWN provider jobs")
    p_rec.add_argument("--run-id", required=True)
    p_rec.add_argument("--action", choices=["inspect", "attach-job-id", "confirm-not-charged"], default="inspect")
    p_rec.add_argument("--entry-id", default="")
    p_rec.add_argument("--job-id", default="")

    p_rep = sub.add_parser("report", help="Print cost ledger and run summary")
    p_rep.add_argument("--run-id", required=True)

    args = parser.parse_args()
    settings = Settings()

    if args.cmd in ("phase0-test", "run"):
        phase0 = args.cmd == "phase0-test"
        dur = 10 if phase0 else (args.duration or None)
        rid = args.run_id or _new_run_id("phase0" if phase0 else (f"short{dur}" if dur else "short"))
        _execute_pipeline(
            topic=args.topic, run_id=rid, phase0=phase0,
            skip_fal=args.skip_fal, free_visuals=args.free_visuals,
            review_script=args.review_script, plan_only=args.plan_only,
            dry_run=args.dry_run, duration=dur, facts_file=args.facts_file,
        )
    elif args.cmd == "reconcile":
        run_dir = RUNS_DIR / args.run_id
        ledger = CostLedger(run_dir, max_run_cost_usd=settings.max_run_cost_usd)
        fal = FalQueueClient(settings, ledger)
        resumed = fal.resume_submitted()
        out = fal.reconcile_unknown(action=args.action, job_id=args.job_id, entry_id=args.entry_id)
        print(json.dumps({"resumed_submitted": resumed, "unknown_reconcile": out}, indent=2))
    elif args.cmd == "report":
        run_dir = RUNS_DIR / args.run_id
        ledger = CostLedger(run_dir, max_run_cost_usd=settings.max_run_cost_usd)
        summary_path = run_dir / "run_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
        _print_report(run_dir, ledger, summary)


if __name__ == "__main__":
    main()
