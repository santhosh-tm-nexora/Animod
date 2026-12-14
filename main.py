"""animod CLI entrypoint: Phase 0 micro-test, full 30s run, reconciliation, and cost reporting."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

from src.audio import generate_audio_and_finalize_beats
from src.cloner import (
    _validate_source_video_path,
    analyze_shots_with_gemini,
    assemble_cloned_video,
    build_side_by_side_comparison,
    dry_run_clone_cost,
    execute_style_test,
    generate_clone_keyframes,
    generate_clone_videos,
    ingest_and_segment_video,
    pilot_manifest_to_run_manifest,
    plan_pilot_clone,
    plan_style_test,
)
from src.config import RUNS_DIR, Settings
from src.fal_queue import FalQueueClient
from src.free_visuals import prepare_free_visuals
from src.gemini_client import GeminiFlashClient
from src.keyframes import generate_and_qa_keyframes
from src.ledger import CostLedger
from src.planner import generate_draft_plan
from src.renderer import render_final_short
from src.veo_client import VeoClient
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


def _execute_clone_pipeline(
    *,
    source_video: Path,
    run_id: str,
    backend: str,
    style_key: str,
    scene_threshold: float,
    dry_run: bool,
    side_by_side: bool,
    keep_audio: bool,
    pilot: bool = False,
    plan_only: bool = False,
    approve: bool = False,
    compare_right: str = "",
    narration_script: str = "",
) -> None:
    if "manuoutput18mb.mp4" in str(source_video).lower():
        sys.exit("ERROR: Forbidden reference video: manuoutput18mb.mp4 must NEVER be read or used in Clone Mode.")
    if backend != "vertex":
        sys.exit(
            f"ERROR: Clone Mode routes ONLY through Vertex AI (got backend='{backend}'). "
            "fal, Kling, H3 Max, and LTX are disabled for Clone Mode."
        )
    if not source_video.exists():
        sys.exit(f"ERROR: Source video not found: {source_video}")

    run_dir = RUNS_DIR / run_id
    pilot_manifest_path = run_dir / "pilot_manifest.json"
    pilot_manifest: dict | None = None
    if pilot:
        if pilot_manifest_path.exists():
            print(f"[Clone Pilot] Loading existing reviewed manifest -> {pilot_manifest_path}")
            pilot_manifest = json.loads(pilot_manifest_path.read_text(encoding="utf-8"))
            recorded_src = pilot_manifest.get("source_video", {}).get("path", "")
            if not recorded_src:
                sys.exit(f"ERROR: Existing pilot manifest missing source_video.path: {pilot_manifest_path}")
            _validate_source_video_path(Path(recorded_src))
        else:
            print(f"[Clone Pilot] Probing & extracting reference PNGs from {source_video} -> {run_dir}")
            pilot_manifest = plan_pilot_clone(
                source_video=source_video,
                run_dir=run_dir,
                style_key=style_key,
            )

    if plan_only:
        if pilot and pilot_manifest is not None:
            src = pilot_manifest["source_video"]
            val = pilot_manifest["source_edit"]["validation"]
            trs = pilot_manifest["source_edit"].get("transitions", [])
            gp = pilot_manifest["generation_plan"]
            cs = gp["cost_summary_usd"]
            print(
                f"Source: {src['width']}x{src['height']} | timebase={src['timebase']} | "
                f"frames={src['total_frames']} | duration={src['duration_sec']:.3f}s"
            )
            print(
                f"source_edit: {val['segment_count']} contiguous segments, {len(trs)} detected real transition(s) "
                f"(gaps={len(val['gaps'])}, overlaps={len(val['overlaps'])})"
            )
            for take in gp["takes"]:
                ce = take["cost_estimate_usd"]
                print(
                    f"  {take['test_id']} ({take['label']}): ref={take['ref_window_sec']}s, "
                    f"frames=[{take['retained_frame_range'][0]}, {take['retained_frame_range'][1]}), "
                    f"veo={ce['veo_duration_sec']}s (${ce['veo_usd']:.2f}), "
                    f"stills={ce['nano_banana_stills_count']} (${ce['nano_banana_1k_output_usd']:.3f} + input), "
                    f"retime={take['retime_ratio']:.2f}x"
                )
            print(
                f"Estimated total: ${cs['total_est_usd']:.4f} "
                f"(Veo {cs['total_veo_duration_sec']}s=${cs['veo_subtotal_usd']:.2f} + "
                f"Nano Banana 3 stills={cs['nano_banana_stills_count']} "
                f"(${cs['nano_banana_stills_subtotal_usd']:.3f} + input); cap=${cs['cap_usd']:.2f})"
            )
            print(f"Paid calls executed: {pilot_manifest['paid_calls_executed']}")
            print(f"Pilot manifest saved: {pilot_manifest_path}")
            return

        print(f"[Clone --plan-only] Probing & segmenting {source_video} (zero paid calls) -> {run_dir}")
        manifest = ingest_and_segment_video(
            source_video=source_video, run_dir=run_dir, scene_threshold=scene_threshold
        )
        print(f"Detected {len(manifest['shots'])} take(s) -> {run_dir / 'clone_manifest.json'}")
        return

    settings = Settings()
    if dry_run:
        if pilot and pilot_manifest is not None:
            manifest = pilot_manifest_to_run_manifest(
                pilot_manifest, run_dir=run_dir, style_key=style_key
            )
        else:
            print(f"[Clone --dry-run] Detecting real transitions & takes in {source_video} (zero paid calls) -> {run_dir}")
            manifest = ingest_and_segment_video(
                source_video=source_video, run_dir=run_dir, scene_threshold=scene_threshold
            )
        dry_run_clone_cost(manifest, settings)
        return

    from src.vertex_client import VertexClient, check_vertex_access, google_exposure_usd

    need_elevenlabs = bool(narration_script and keep_audio)
    missing = settings.validate_keys(clone_mode=True, require_elevenlabs=need_elevenlabs)
    if missing:
        sys.exit(f"ERROR: Missing required API keys in .env: {', '.join(missing)}")

    ledger = CostLedger(run_dir, max_run_cost_usd=settings.max_run_cost_usd)
    vertex_client = VertexClient(settings, ledger)
    veo = VeoClient(settings, ledger, use_vertex=True)

    # Zero-spend preflight before any paid Vertex call (ADC, project ID, endpoints & model checks)
    access = check_vertex_access(settings)
    if not access.get("ok"):
        print(json.dumps(access, indent=2), file=sys.stderr)
        sys.exit(
            "ABORTED: Vertex AI preflight access check failed before any paid call: "
            + "; ".join(access.get("errors", []))
        )

    resumed = vertex_client.resume_submitted()
    if resumed:
        print(f"Resumed {len(resumed)} pending Vertex Veo job(s): {resumed}")

    if pilot and pilot_manifest is not None:
        print(f"[Clone Pilot 1-2] Building 3-shot execution manifest (T3, T5, T8) from {pilot_manifest_path}")
        manifest = pilot_manifest_to_run_manifest(
            pilot_manifest, run_dir=run_dir, style_key=style_key
        )
        print(f"Scoped pilot to {len(manifest['shots'])} shot(s): {[s['test_id'] for s in manifest['shots']]}")
    else:
        print(f"[Clone 1] Detecting real transitions & camera-journey takes in {source_video} -> {run_dir}")
        manifest = ingest_and_segment_video(
            source_video=source_video, run_dir=run_dir, scene_threshold=scene_threshold
        )
        print(f"Detected {len(manifest['shots'])} take(s) ({manifest['width']}x{manifest['height']}, {manifest['duration_sec']:.2f}s)")

        print("[Clone 2] Analyzing World Bible & per-shot motion via Vertex ADC vision...")
        manifest = analyze_shots_with_gemini(
            manifest=manifest, style_key=style_key, gemini=vertex_client, run_dir=run_dir, settings=settings
        )

    est = dry_run_clone_cost(manifest, settings)
    if google_exposure_usd(ledger) + est["total_est_usd"] > settings.max_google_run_cost_usd:
        sys.exit(
            f"ABORTED: Estimated Google clone cost (${est['total_est_usd']:.2f}) exceeds "
            f"MAX_GOOGLE_RUN_COST_USD (${settings.max_google_run_cost_usd:.2f})."
        )

    print("[Clone 3] Generating original-derived anchor & Nano Banana 3 keyframes (Vertex AI global)...")
    manifest = generate_clone_keyframes(
        manifest=manifest,
        backend="vertex",
        settings=settings,
        gemini=vertex_client,
        run_dir=run_dir,
        vertex_client=vertex_client,
    )

    # Approval gate after keyframes + estimate (required before any Veo spend in pilot mode)
    if pilot:
        print("\n=== KEYFRAME REVIEW & VEO APPROVAL GATE ===")
        if manifest.get("character_anchor_path"):
            print(f"  Anchor   : {manifest['character_anchor_path']}")
        for s in manifest["shots"]:
            print(
                f"  {s.get('test_id', s['id'])}: start_kf={s.get('clone_start')} "
                f"[{s.get('keyframe_qa_status', 'UNKNOWN')}] | Veo {s.get('veo_duration_sec', 4)}s"
            )
        print(f"  Remaining Veo estimate: ${est['vid_est_usd']:.4f} (Google cap=${settings.max_google_run_cost_usd:.2f})")
        if not approve:
            confirmed = False
            if sys.stdin.isatty():
                reply = input("Type 'approve' to proceed with Veo spend (or press Enter to pause for review): ")
                confirmed = reply.strip().lower() in {"approve", "y", "yes"}
            if not confirmed:
                print(
                    "\n[PAUSED BEFORE VEO SPEND] Review the keyframes above, then approve Veo execution with:\n"
                    f'  python main.py clone --input "{source_video}" --pilot --run-id {run_id} --approve'
                )
                return

    print("[Clone 4] Generating Veo 3.1 Fast shot videos & retained-window QA (Vertex AI us-central1)...")
    manifest = generate_clone_videos(
        manifest=manifest,
        backend="vertex",
        settings=settings,
        gemini=vertex_client,
        veo=veo,
        run_dir=run_dir,
        vertex_client=vertex_client,
    )

    compare_right_path = Path(compare_right) if compare_right else None
    print("[Clone 5] Applying in-point trim, validating 0.90-1.10x retime, and assembling silent video...")
    out = assemble_cloned_video(
        manifest=manifest,
        run_dir=run_dir,
        side_by_side=(side_by_side and not need_elevenlabs),
        keep_audio=False,
        compare_right_video=None if need_elevenlabs else compare_right_path,
    )

    if need_elevenlabs:
        from src.clone_audio import assemble_clone_with_narration, build_pacing_guide, generate_clone_narration

        script_text = narration_script
        if len(narration_script) <= 260 and "\n" not in narration_script:
            script_path = Path(narration_script)
            if script_path.is_file():
                script_text = script_path.read_text(encoding="utf-8")
        pacing_guide = build_pacing_guide(manifest["shots"])
        nar_meta = generate_clone_narration(
            script_text=script_text,
            settings=settings,
            ledger=ledger,
            run_dir=run_dir,
            pacing_guide=pacing_guide,
        )
        narrated_mp4 = run_dir / "cloned_output.mp4"
        audio_out = assemble_clone_with_narration(
            clip_paths=[Path(p) for p in out["clip_paths"]],
            cuts=pacing_guide["cuts"],
            narration_mp3=Path(nar_meta["audio_path"]),
            word_timings_path=Path(nar_meta["word_timings_path"]),
            out_mp4=narrated_mp4,
            run_dir=run_dir,
            ass_path=Path(nar_meta["ass_path"]),
            segment_timings=nar_meta.get("segment_timings"),
        )
        out["cloned_mp4"] = audio_out["out_mp4"]
        out["ass_path"] = audio_out["ass_path"]

        if side_by_side or compare_right_path is not None:
            sbs_info = build_side_by_side_comparison(
                manifest=manifest,
                run_dir=run_dir,
                right_panel_video=compare_right_path or Path(out["cloned_mp4"]),
            )
            out.update(sbs_info)

    print(f"\nCloned MP4      : {out['cloned_mp4']}")
    if "comparison_mp4" in out:
        print(f"Comparison MP4  : {out['comparison_mp4']}")
    _print_report(run_dir, ledger)


def _execute_style_test_pipeline(
    *,
    source_video: Path,
    run_id: str,
    compare_clone: str = "",
    plan_only: bool = False,
    approve: bool = False,
) -> None:
    _validate_source_video_path(source_video)
    if not source_video.exists():
        sys.exit(f"ERROR: Source video not found: {source_video}")

    compare_path = Path(compare_clone) if compare_clone else None
    if compare_path is not None and not compare_path.exists():
        sys.exit(f"ERROR: Comparison clone video not found: {compare_path}")

    run_dir = RUNS_DIR / run_id
    plan_path = run_dir / "style_test_plan.json"
    if plan_path.exists() and not plan_only:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        recorded_src = plan.get("source_video", {}).get("path", "")
        if recorded_src:
            _validate_source_video_path(Path(recorded_src))
    else:
        print(f"[Style Test] Probing & extracting f468 (T5) + f253 (T3) -> {run_dir}")
        plan = plan_style_test(
            source_video=source_video,
            run_dir=run_dir,
            compare_clone=compare_path,
        )

    cs = plan["cost_summary_usd"]
    print(f"Style variants : {', '.join(plan['style_keys'])} (ZERO Veo calls)")
    for f_entry in plan["frames"]:
        fc = f_entry["cost_estimate_usd"]
        print(
            f"  {f_entry['frame_id']} (t={f_entry['timestamp_sec']:.2f}s): "
            f"{fc['variants_count']} variants (${fc['nano_banana_1k_output_usd']:.3f} + input) "
            f"<- {f_entry['original_frame_path']}"
        )
    print(
        f"Estimated total: ${cs['total_est_usd']:.4f} "
        f"(${cs['per_frame_output_usd']:.3f}/frame + input; total output=${cs['total_output_usd']:.3f} + "
        f"input=${cs['total_input_usd']:.3f}; Veo calls={cs['veo_calls']}; cap=${cs['cap_usd']:.2f})"
    )

    if plan_only:
        print(f"Paid calls executed: {plan['paid_calls_executed']}")
        print(f"Style test plan saved: {plan_path}")
        return

    if not approve:
        confirmed = False
        if sys.stdin.isatty():
            reply = input("Type 'approve' to generate 6 Nano Banana 3 style stills (ZERO Veo calls): ")
            confirmed = reply.strip().lower() in {"approve", "y", "yes"}
        if not confirmed:
            cmp_flag = f' --compare-clone "{compare_clone}"' if compare_clone else ""
            print(
                "\n[PAUSED BEFORE NANO BANANA SPEND] Review style_test_plan.json, then approve with:\n"
                f'  python main.py style-test --input "{source_video}" --run-id {run_id}{cmp_flag} --approve'
            )
            return

    settings = Settings()
    missing = settings.validate_keys(clone_mode=True, require_elevenlabs=False)
    if missing:
        sys.exit(f"ERROR: Missing required API keys in .env: {', '.join(missing)}")

    from src.vertex_client import VertexClient, check_vertex_access

    ledger = CostLedger(run_dir, max_run_cost_usd=settings.max_run_cost_usd)
    vertex_client = VertexClient(settings, ledger)
    access = check_vertex_access(settings)
    if not access.get("ok"):
        print(json.dumps(access, indent=2), file=sys.stderr)
        sys.exit(
            "ABORTED: Vertex AI preflight access check failed before any paid call: "
            + "; ".join(access.get("errors", []))
        )

    res = execute_style_test(
        plan=plan,
        settings=settings,
        run_dir=run_dir,
        vertex_client=vertex_client,
        ledger=ledger,
        compare_clone=compare_path,
    )
    print("\n=== STYLE TEST CONTACT SHEETS (ZERO VEO CALLS) ===")
    for sheet in res["contact_sheets"]:
        print(f"  Contact sheet: {sheet}")
    _print_report(run_dir, ledger)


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

    p_clone = sub.add_parser("clone", help="Clone an existing video using Vertex AI Nano Banana 3 + Veo 3.1 Fast")
    p_clone.add_argument("--input", required=True, help="Path to source MP4 video to clone")
    p_clone.add_argument("--run-id", default="", help="Optional existing run_id to resume")
    p_clone.add_argument(
        "--backend",
        choices=["vertex"],
        default="vertex",
        help="Clone Mode routes ONLY through Vertex AI ('vertex')",
    )
    p_clone.add_argument(
        "--style",
        default="zackd_clone",
        help="Target style key (default: zackd_clone; e.g. zackd_clone, semi_realistic_cgi, or clone_photoreal [live-action experiment, not the target look])",
    )
    p_clone.add_argument("--scene-threshold", type=float, default=0.30, help="FFmpeg scene cut threshold (0.15-0.50)")
    p_clone.add_argument("--pilot", action="store_true", help="Scope Clone Mode to the 3-shot tornado pilot (T3, T5, T8)")
    p_clone.add_argument("--plan-only", action="store_true", help="Zero-spend local planning: probe source, extract exact reference PNGs, and build manifest")
    p_clone.add_argument("--approve", action="store_true", help="Approve Veo 3.1 Fast spend after reviewing pilot manifest and keyframes")
    p_clone.add_argument("--dry-run", action="store_true", help="Segment and analyze shots, then print Nano Banana 3 + Veo 3.1 Fast cost estimate")
    p_clone.add_argument("--side-by-side", action="store_true", help="Also render ORIGINAL (MATCHED) | AI CLONE side-by-side comparison MP4")
    p_clone.add_argument("--compare-right", default="", help="Optional comparison-only right-panel MP4 path for side-by-side (never a generation input)")
    p_clone.add_argument("--narration-script", default="", help="Optional ElevenLabs narration script text or file path for Clone Mode")
    p_clone.add_argument("--no-audio", action="store_true", help="Keep Clone Mode output silent (no ElevenLabs narration)")

    p_style = sub.add_parser("style-test", help="Zero-Veo Nano Banana 3 style comparison on f468 (T5) and f253 (T3)")
    p_style.add_argument("--input", required=True, help="Path to source MP4 video")
    p_style.add_argument("--run-id", default="", help="Optional existing run_id to resume")
    p_style.add_argument(
        "--compare-clone",
        default="",
        help="Optional evaluation-only AI-clone MP4 path for rightmost contact-sheet panel (NEVER a generation input)",
    )
    p_style.add_argument("--plan-only", action="store_true", help="Zero-spend planning: extract PNGs and write style_test_plan.json")
    p_style.add_argument("--approve", action="store_true", help="Approve Nano Banana 3 spend (~$0.204 + input charges; ZERO Veo calls)")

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
        from src.vertex_client import VertexClient, is_google_provider

        run_dir = RUNS_DIR / args.run_id
        ledger = CostLedger(run_dir, max_run_cost_usd=settings.max_run_cost_usd)
        pending = ledger.get_pending_submitted()
        unknowns = ledger.get_unknown_entries()
        has_vertex = any(is_google_provider(e.provider) for e in pending + unknowns)
        has_fal = any(not is_google_provider(e.provider) for e in pending + unknowns)

        vertex_resumed: list[str] = []
        vertex_out: list[dict] = []
        if has_vertex:
            vclient = VertexClient(settings, ledger)
            vertex_resumed = vclient.resume_submitted()
            vertex_out = vclient.reconcile_unknown(
                action=args.action, job_id=args.job_id, entry_id=args.entry_id
            )

        fal_resumed: list[str] = []
        fal_out: list[dict] = []
        if has_fal:
            fal_pending_or_polling = any(not is_google_provider(e.provider) for e in pending) or (
                args.action == "attach-job-id"
                and any(not is_google_provider(e.provider) for e in unknowns)
            )
            if fal_pending_or_polling and not settings.fal_key:
                sys.exit("ERROR: FAL_KEY is required in .env to poll/reconcile fal.ai jobs.")
            fal = FalQueueClient(settings, ledger)
            fal_resumed = fal.resume_submitted() if any(not is_google_provider(e.provider) for e in pending) else []
            fal_out = fal.reconcile_unknown(action=args.action, job_id=args.job_id, entry_id=args.entry_id)

        print(
            json.dumps(
                {
                    "vertex_resumed_submitted": vertex_resumed,
                    "vertex_unknown_reconcile": vertex_out,
                    "fal_resumed_submitted": fal_resumed,
                    "fal_unknown_reconcile": fal_out,
                },
                indent=2,
            )
        )
    elif args.cmd == "report":
        run_dir = RUNS_DIR / args.run_id
        ledger = CostLedger(run_dir, max_run_cost_usd=settings.max_run_cost_usd)
        summary_path = run_dir / "run_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
        _print_report(run_dir, ledger, summary)
    elif args.cmd == "clone":
        _execute_clone_pipeline(
            source_video=Path(args.input),
            run_id=args.run_id or _new_run_id("clone_pilot" if args.pilot else "clone"),
            backend=args.backend or "vertex",
            style_key=args.style,
            scene_threshold=args.scene_threshold,
            dry_run=args.dry_run,
            side_by_side=args.side_by_side,
            keep_audio=not args.no_audio,
            pilot=args.pilot,
            plan_only=args.plan_only,
            approve=args.approve,
            compare_right=args.compare_right,
            narration_script=args.narration_script,
        )
    elif args.cmd == "style-test":
        _execute_style_test_pipeline(
            source_video=Path(args.input),
            run_id=args.run_id or _new_run_id("style_test"),
            compare_clone=args.compare_clone,
            plan_only=args.plan_only,
            approve=args.approve,
        )


if __name__ == "__main__":
    main()
