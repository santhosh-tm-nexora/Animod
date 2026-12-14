"""Offline tests for Clone Mode retime bounds, fail-closed QA gating, zero-network plan-only, and clone_audio."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import main
from src import cloner
from src.clone_audio import validate_clone_audio_caption_cut_timing, write_clone_ass_captions
from src.veo_client import validate_retime_ratio


def _valid_shot(tmp_path: Path, *, duration_sec: float = 4.0, raw_dur: float = 4.0, win_dur: float = 4.0) -> dict[str, Any]:
    raw_mp4 = tmp_path / "shot_001_raw.mp4"
    raw_mp4.write_bytes(b"fake-mp4")
    return {
        "id": 1,
        "duration_sec": duration_sec,
        "start_sec": 0.0,
        "raw_video_path": str(raw_mp4),
        "probed_video": {"duration_sec": raw_dur},
        "clone_end": None,
        "in_point_search": {"trim_start_sec": 0.0, "window_dur_sec": win_dur},
        "keyframe_qa": {"pass": True, "reason": "ok"},
        "video_qa": {"pass": True, "reason": "ok"},
        "needs_review": False,
    }


def _base_manifest(tmp_path: Path, shot: dict[str, Any]) -> dict[str, Any]:
    src = tmp_path / "source.mp4"
    src.write_bytes(b"fake-src")
    return {
        "source_video": str(src),
        "width": 1080,
        "height": 1920,
        "fps": 30.0,
        "shots": [shot],
    }


def test_retime_outside_090_110_fails_without_clamping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    high = validate_retime_ratio(4.50, 4.00)
    assert high["retime_ratio"] == pytest.approx(1.125)
    assert high["within_cap"] is False

    low = validate_retime_ratio(3.50, 4.00)
    assert low["retime_ratio"] == pytest.approx(0.875)
    assert low["within_cap"] is False

    ok = validate_retime_ratio(4.17, 4.00)
    assert ok["retime_ratio"] == pytest.approx(1.0425)
    assert ok["within_cap"] is True

    # Assemble must raise ValueError and flag needs_review=True when window_dur / target_dur > 1.10
    shot = _valid_shot(tmp_path, duration_sec=4.0, raw_dur=6.0, win_dur=4.60)
    manifest = _base_manifest(tmp_path, shot)
    monkeypatch.setattr(
        "src.cloner.subprocess.run",
        lambda *a, **kw: pytest.fail("ffmpeg must not run when retime is outside 0.90-1.10x"),
    )

    with pytest.raises(ValueError, match="outside"):
        cloner.assemble_cloned_video(manifest=manifest, run_dir=tmp_path / "run", side_by_side=False)
    assert shot["needs_review"] is True


@pytest.mark.parametrize(
    "mutator",
    [
        lambda s: s.pop("keyframe_qa"),
        lambda s: s.__setitem__("keyframe_qa", {"reason": "missing pass key"}),
        lambda s: s.__setitem__("keyframe_qa", {"pass": False, "reason": "bad layout"}),
        lambda s: s.pop("video_qa"),
        lambda s: s.__setitem__("video_qa", {"reason": "missing pass key"}),
        lambda s: s.__setitem__("video_qa", {"pass": False, "reason": "motion drift"}),
        lambda s: s.__setitem__("needs_review", True),
    ],
)
def test_missing_or_failed_qa_blocks_assembly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutator: Any
) -> None:
    shot = _valid_shot(tmp_path)
    mutator(shot)
    manifest = _base_manifest(tmp_path, shot)

    monkeypatch.setattr(
        "src.cloner.subprocess.run",
        lambda *a, **kw: pytest.fail("ffmpeg must not run when QA blocks assembly"),
    )

    with pytest.raises(ValueError, match="BLOCKED"):
        cloner.assemble_cloned_video(manifest=manifest, run_dir=tmp_path / "run", side_by_side=False)


def test_plan_only_makes_zero_network_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Block all network requests unconditionally
    def no_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("plan-only must make ZERO network calls")

    monkeypatch.setattr("requests.get", no_network)
    monkeypatch.setattr("requests.post", no_network)
    monkeypatch.setattr("requests.request", no_network)
    monkeypatch.setattr(urllib.request, "urlopen", no_network)

    src_video = tmp_path / "What Makes Tornadoes So Dangerous 😱_1080p.mp4"
    src_video.write_bytes(b"dummy-video")
    run_dir = tmp_path / "runs" / "pilot_test"

    monkeypatch.setattr(
        cloner,
        "probe_video_exact",
        lambda _p: {
            "width": 1080,
            "height": 1920,
            "fps_num": 30000,
            "fps_den": 1001,
            "fps": 30000 / 1001,
            "r_frame_rate": "30000/1001",
            "stream_time_base": "1/30000",
            "total_frames": 900,
            "duration_sec": 900 * 1001 / 30000,
        },
    )
    monkeypatch.setattr(
        cloner,
        "detect_real_transitions",
        lambda _src, _probe: {
            "segments": [
                {
                    "segment_id": 1,
                    "start_frame": 0,
                    "end_frame": 900,
                    "start_sec": 0.0,
                    "end_sec": round(900 * 1001 / 30000, 4),
                    "transition_in": "hard_cut",
                    "transition_out": "hard_cut",
                }
            ],
            "transitions": [],
        },
    )
    monkeypatch.setattr(
        cloner,
        "_extract_frames_single_pass",
        lambda _src, indices, _dir: {idx: Image.new("RGB", (64, 64), (10, 20, 30)) for idx in indices},
    )
    if hasattr(cloner, "analyze_window_camera_motion"):
        monkeypatch.setattr(
            cloner,
            "analyze_window_camera_motion",
            lambda *_a, **_kw: {"dominant_motion": "tilt_up", "speed_px_per_sec": 12.0},
        )

    monkeypatch.setattr(main, "RUNS_DIR", tmp_path / "runs")
    main._execute_clone_pipeline(
        source_video=src_video,
        run_id="pilot_test",
        backend="vertex",
        style_key="zackd_clone",
        scene_threshold=0.30,
        dry_run=False,
        side_by_side=False,
        keep_audio=False,
        pilot=True,
        plan_only=True,
    )

    manifest_path = run_dir / "pilot_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["paid_calls_executed"] == 0
    assert manifest["source_edit"]["validation"]["valid"] is True
    assert manifest["source_edit"]["validation"]["gaps"] == []
    assert manifest["source_edit"]["validation"]["overlaps"] == []
    assert [t["test_id"] for t in manifest["generation_plan"]["takes"]] == ["T3", "T5", "T8"]


def test_clone_audio_ass_and_timing_agreement_rejects_oversized_narration(tmp_path: Path) -> None:
    words_path = tmp_path / "word_timings.json"
    ass_path = tmp_path / "captions.ass"
    words = [
        {"word": "Watch", "start_sec": 0.10, "end_sec": 0.55},
        {"word": "the", "start_sec": 0.60, "end_sec": 0.85},
        {"word": "bottle", "start_sec": 0.90, "end_sec": 1.45},
    ]
    words_path.write_text(json.dumps(words), encoding="utf-8")
    write_clone_ass_captions(words_path, ass_path)

    cuts = [{"id": 1, "duration_sec": 2.0}]
    ok_report = validate_clone_audio_caption_cut_timing(
        cuts=cuts,
        word_timings=words,
        ass_path=ass_path,
        audio_duration_sec=1.60,
        video_duration_sec=2.00,
    )
    assert ok_report["ok"] is True

    # Narration exceeding video duration must FAIL rather than relying on -shortest
    bad_report = validate_clone_audio_caption_cut_timing(
        cuts=cuts,
        word_timings=words,
        ass_path=ass_path,
        audio_duration_sec=3.10,
        video_duration_sec=2.00,
    )
    assert bad_report["ok"] is False
    assert any("-shortest" in issue for issue in bad_report["issues"])


def test_full_clone_dry_run_makes_zero_network_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("--dry-run must make ZERO network calls")

    monkeypatch.setattr("requests.get", no_network)
    monkeypatch.setattr("requests.post", no_network)
    monkeypatch.setattr("requests.request", no_network)
    monkeypatch.setattr(urllib.request, "urlopen", no_network)

    src_video = tmp_path / "source.mp4"
    src_video.write_bytes(b"dummy-video")
    run_dir = tmp_path / "runs" / "full_dry_run"

    monkeypatch.setattr(
        cloner,
        "probe_video_exact",
        lambda _p: {
            "width": 1080,
            "height": 1920,
            "fps_num": 30000,
            "fps_den": 1001,
            "fps": 30000 / 1001,
            "r_frame_rate": "30000/1001",
            "stream_time_base": "1/30000",
            "total_frames": 300,
            "duration_sec": 300 * 1001 / 30000,
            "aspect_ratio": "9:16",
        },
    )
    monkeypatch.setattr(
        cloner,
        "detect_real_transitions",
        lambda _src, _probe: {
            "segments": [
                {
                    "segment_id": 1,
                    "start_frame": 0,
                    "end_frame": 300,
                    "start_sec": 0.0,
                    "end_sec": 10.01,
                    "transition_in": "hard_cut",
                    "transition_out": "hard_cut",
                }
            ],
            "transitions": [],
        },
    )
    monkeypatch.setattr(
        cloner,
        "build_camera_journey_takes",
        lambda _src, _probe, _det: [
            {
                "id": 1,
                "start_frame": 0,
                "end_frame": 120,
                "start_sec": 0.0,
                "end_sec": 4.004,
                "duration_sec": 4.004,
                "transition_in": "hard_cut",
                "transition_out": "hard_cut",
            }
        ],
    )
    monkeypatch.setattr(
        cloner,
        "_extract_frames_single_pass",
        lambda _src, indices, _dir: {idx: Image.new("RGB", (64, 64), (10, 20, 30)) for idx in indices},
    )
    monkeypatch.setattr(
        cloner,
        "analyze_window_camera_motion",
        lambda *_a, **_kw: {"status": "OK", "dominant_motion": "tilt_up", "motion_summary": "tilt up"},
    )
    monkeypatch.setattr(
        cloner,
        "analyze_shots_with_gemini",
        lambda *a, **kw: pytest.fail("Full Clone --dry-run must NOT call paid analyze_shots_with_gemini()"),
    )

    monkeypatch.setattr(main, "RUNS_DIR", tmp_path / "runs")
    main._execute_clone_pipeline(
        source_video=src_video,
        run_id="full_dry_run",
        backend="vertex",
        style_key="zackd_clone",
        scene_threshold=0.30,
        dry_run=True,
        side_by_side=False,
        keep_audio=False,
        pilot=False,
        plan_only=False,
    )
    assert (run_dir / "clone_manifest.json").exists()


def test_cloner_fingerprint_invalidation_on_prompt_or_image_bytes(tmp_path: Path) -> None:
    from src.config import Settings

    run_dir = tmp_path / "run"
    orig_start = tmp_path / "orig_start.png"
    Image.new("RGB", (16, 16), (100, 110, 120)).save(orig_start)

    settings = Settings(vertex_project_id="proj-test")

    class FakeVertex:
        def __init__(self) -> None:
            self.image_calls = 0

        def generate_image(self, *, out_path: Path, **kwargs: Any) -> Path:
            self.image_calls += 1
            out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), (self.image_calls * 20, 0, 0)).save(out_path)
            return out_path

        def generate_json(self, **kwargs: Any) -> dict[str, Any]:
            return {"pass": True, "reason": "ok"}

    def _make_manifest(prompt_text: str) -> dict[str, Any]:
        return {
            "aspect_ratio": "9:16",
            "style_key": "zackd_clone",
            "style_desc": "polished 3D CGI render",
            "world_bible": {"main_subject": "man", "best_anchor_shot_id": 1},
            "shots": [
                {
                    "id": 1,
                    "duration_sec": 4.0,
                    "orig_start": str(orig_start),
                    "analysis": {
                        "attach_character_anchor": False,
                        "use_end_frame": False,
                        "start_frame_edit_prompt": prompt_text,
                    },
                }
            ],
        }

    vx = FakeVertex()
    m1 = cloner.generate_clone_keyframes(
        manifest=_make_manifest("Prompt A"),
        backend="vertex",
        settings=settings,
        gemini=vx,
        run_dir=run_dir,
        vertex_client=vx,
    )
    p1 = m1["shots"][0]["clone_start"]
    fp1 = m1["shots"][0]["start_keyframe_fingerprint"]
    assert vx.image_calls == 1

    # Changing prompt MUST produce a new fingerprinted filename and regenerate
    m2 = cloner.generate_clone_keyframes(
        manifest=_make_manifest("Prompt B"),
        backend="vertex",
        settings=settings,
        gemini=vx,
        run_dir=run_dir,
        vertex_client=vx,
    )
    p2 = m2["shots"][0]["clone_start"]
    fp2 = m2["shots"][0]["start_keyframe_fingerprint"]
    assert fp2 != fp1
    assert p2 != p1
    assert vx.image_calls == 2

    # Mutating input image bytes at the SAME orig_start path MUST also invalidate fingerprint
    Image.new("RGB", (16, 16), (250, 20, 10)).save(orig_start)
    m3 = cloner.generate_clone_keyframes(
        manifest=_make_manifest("Prompt B"),
        backend="vertex",
        settings=settings,
        gemini=vx,
        run_dir=run_dir,
        vertex_client=vx,
    )
    p3 = m3["shots"][0]["clone_start"]
    fp3 = m3["shots"][0]["start_keyframe_fingerprint"]
    assert fp3 != fp2
    assert p3 != p2
    assert vx.image_calls == 3


def test_camera_motion_decode_failure_returns_unavailable_never_static(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    src_video = tmp_path / "broken.mp4"
    src_video.write_bytes(b"not-a-real-mp4")

    def raise_decode(*args: Any, **kwargs: Any) -> dict[int, Any]:
        raise RuntimeError("ffmpeg failed (rc=1)")

    monkeypatch.setattr(cloner, "_decode_frames_rgb_small", raise_decode)
    res_err = cloner.analyze_window_camera_motion(src_video, 0, 60, 30, 1)
    assert res_err["status"] == "UNAVAILABLE"
    assert res_err.get("dominant_motion") != "static"

    # Also < 2 decoded frames must return UNAVAILABLE, never "static"
    monkeypatch.setattr(
        cloner,
        "_decode_frames_rgb_small",
        lambda *a, **kw: {0: np.zeros((160, 90, 3), dtype=np.float32)},
    )
    res_few = cloner.analyze_window_camera_motion(src_video, 0, 60, 30, 1)
    assert res_few["status"] == "UNAVAILABLE"
    assert res_few.get("dominant_motion") != "static"
