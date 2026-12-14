"""Offline tests for ZackD 3D CGI style defaults, Veo prompt conciseness, style QA blocking, and style-test --plan-only."""

from __future__ import annotations

import inspect
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import main
from src import cloner
from src.config import STYLE_WRAPPERS, Settings


def test_zackd_clone_style_wrapper_and_defaults() -> None:
    assert "zackd_clone" in STYLE_WRAPPERS
    assert "clone_photoreal" in STYLE_WRAPPERS
    assert "3D CGI render" in STYLE_WRAPPERS["zackd_clone"]
    assert "NO live-action photography" in STYLE_WRAPPERS["zackd_clone"]

    assert cloner.DEFAULT_CLONE_STYLE_KEY == "zackd_clone"
    assert cloner._resolve_style_desc("nonexistent_style") == STYLE_WRAPPERS["zackd_clone"]

    for fn in (cloner.plan_pilot_clone, cloner.pilot_manifest_to_run_manifest, cloner.analyze_shots_with_gemini):
        sig = inspect.signature(fn)
        assert sig.parameters["style_key"].default == "zackd_clone"

    # Verify main.py clone --style defaults to zackd_clone
    main_src = Path(main.__file__).read_text(encoding="utf-8")
    assert re.search(r'"--style",\s*default="zackd_clone"', main_src) is not None


def test_pilot_prompts_have_no_live_action_photoreal_or_hardcoded_style() -> None:
    forbidden = ("live-action", "photoreal", "photorealistic", "cinema")

    for field_name, val in cloner.PILOT_WORLD_BIBLE.items():
        low = str(val).lower()
        for word in forbidden:
            assert word not in low, f"PILOT_WORLD_BIBLE[{field_name}] unexpectedly contains {word!r}"

    for spec in cloner.PILOT_SHOT_SPECS:
        tid = spec["test_id"]
        edit_prompt = str(spec["start_frame_edit_prompt"])
        assert "re-render image 1 in" not in edit_prompt.lower(), (
            f"{tid} start_frame_edit_prompt must not hard-code 'Re-render Image 1 in ...'"
        )
        for key in ("camera_motion", "action_prompt", "start_frame_edit_prompt"):
            low = str(spec[key]).lower()
            for word in forbidden:
                assert word not in low, f"{tid}.{key} unexpectedly contains {word!r}"
        for c_key, c_val in spec.get("cinematography", {}).items():
            low = str(c_val).lower()
            for word in forbidden:
                assert word not in low, f"{tid}.cinematography[{c_key}] unexpectedly contains {word!r}"


def test_veo_prompt_uses_short_3d_cgi_sentence_instead_of_full_style_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    kf_dir = run_dir / "clone_keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    start_png = kf_dir / "shot_001_start.png"
    orig_strip = tmp_path / "orig_strip.png"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(start_png)
    Image.new("RGB", (160, 32), (10, 20, 30)).save(orig_strip)

    captured_prompts: list[str] = []

    class FakeVeo:
        def generate_video(self, *, prompt: str, out_path: Path, **kwargs: Any) -> Path:
            captured_prompts.append(prompt)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"fake-veo-mp4")
            return out_path

    class FakeVision:
        def generate_json(self, **kwargs: Any) -> dict[str, Any]:
            return {"pass": True, "style_pass": True, "diagnosis": "ok", "reason": "ok"}

    monkeypatch.setattr(cloner, "probe_video", lambda *_a, **_kw: {"duration_sec": 4.0, "width": 720, "height": 1280})
    monkeypatch.setattr(
        cloner,
        "find_best_in_point",
        lambda *_a, **_kw: {"trim_start_sec": 0.0, "window_dur_sec": 4.0, "raw_duration_sec": 4.0, "score": 0.9},
    )
    monkeypatch.setattr(
        cloner,
        "_run_retained_window_qa",
        lambda *_a, **_kw: {"pass": True, "style_pass": True, "passed": True, "diagnosis": "ok", "reason": "ok"},
    )

    manifest: dict[str, Any] = {
        "source_video": str(tmp_path / "src.mp4"),
        "aspect_ratio": "9:16",
        "fps": 30.0,
        "style_key": "zackd_clone",
        "style_desc": STYLE_WRAPPERS["zackd_clone"],
        "shots": [
            {
                "id": 1,
                "test_id": "T3",
                "duration_sec": 4.0,
                "retained_source_dur_sec": 4.0,
                "veo_duration_sec": 4,
                "clone_start": str(start_png),
                "clone_end": None,
                "orig_strip": str(orig_strip),
                "keyframe_qa": {"pass": True, "style_pass": True, "reason": "ok"},
                "analysis": {
                    "action_prompt": "Camera rises and tilts up.",
                    "camera_motion": "Smooth upward tilt.",
                    "use_end_frame": False,
                },
            }
        ],
    }

    cloner.generate_clone_videos(
        manifest=manifest,
        backend="vertex",
        settings=Settings(vertex_project_id="proj-test"),
        gemini=FakeVision(),
        veo=FakeVeo(),  # type: ignore[arg-type]
        run_dir=run_dir,
    )

    assert len(captured_prompts) == 1
    veo_prompt = captured_prompts[0]
    assert STYLE_WRAPPERS["zackd_clone"] not in veo_prompt
    assert "Keep the same polished 3D CGI look as the start frame; do not turn photoreal." in veo_prompt


@pytest.mark.parametrize(
    "field,qa_val",
    [
        ("keyframe_qa", {"pass": True, "style_pass": False, "reason": "style drift from 3D CGI"}),
        ("keyframe_qa", {"pass": False, "style_pass": True, "reason": "layout drift"}),
        ("video_qa", {"pass": True, "style_pass": False, "reason": "style drift from 3D CGI"}),
        ("video_qa", {"pass": False, "style_pass": True, "reason": "motion drift"}),
    ],
)
def test_style_qa_failure_blocks_assembly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, qa_val: dict[str, Any]
) -> None:
    raw_mp4 = tmp_path / "shot_001_raw.mp4"
    raw_mp4.write_bytes(b"fake-mp4")
    src = tmp_path / "src.mp4"
    src.write_bytes(b"fake-src")

    shot: dict[str, Any] = {
        "id": 1,
        "duration_sec": 4.0,
        "start_sec": 0.0,
        "raw_video_path": str(raw_mp4),
        "probed_video": {"duration_sec": 4.0},
        "clone_end": None,
        "in_point_search": {"trim_start_sec": 0.0, "window_dur_sec": 4.0},
        "keyframe_qa": {"pass": True, "style_pass": True, "reason": "ok"},
        "video_qa": {"pass": True, "style_pass": True, "reason": "ok"},
        "needs_review": False,
    }
    shot[field] = qa_val

    manifest = {
        "source_video": str(src),
        "width": 1080,
        "height": 1920,
        "fps": 30.0,
        "shots": [shot],
    }

    monkeypatch.setattr(
        "src.cloner.subprocess.run",
        lambda *a, **kw: pytest.fail("ffmpeg must not run when style QA fails"),
    )

    with pytest.raises(ValueError, match="BLOCKED"):
        cloner.assemble_cloned_video(manifest=manifest, run_dir=tmp_path / "run", side_by_side=False)


def test_style_test_plan_only_makes_zero_paid_calls_and_plans_3_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("style-test --plan-only must make ZERO network calls")

    monkeypatch.setattr("requests.get", no_network)
    monkeypatch.setattr("requests.post", no_network)
    monkeypatch.setattr("requests.request", no_network)
    monkeypatch.setattr(urllib.request, "urlopen", no_network)

    src_video = tmp_path / "What Makes Tornadoes So Dangerous 😱_1080p.mp4"
    src_video.write_bytes(b"dummy-video")
    run_dir = tmp_path / "runs" / "style_test_run"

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
            "aspect_ratio": "9:16",
        },
    )
    monkeypatch.setattr(
        cloner,
        "_extract_frames_single_pass",
        lambda _src, indices, _dir: {idx: Image.new("RGB", (64, 64), (10, 20, 30)) for idx in indices},
    )

    monkeypatch.setattr(main, "RUNS_DIR", tmp_path / "runs")
    main._execute_style_test_pipeline(
        source_video=src_video,
        run_id="style_test_run",
        plan_only=True,
        approve=False,
    )

    plan_path = run_dir / "style_test_plan.json"
    assert plan_path.exists()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["paid_calls_executed"] == 0
    assert plan["style_keys"] == ["zackd_clone", "semi_realistic_cgi", "clone_photoreal"]
    assert plan["cost_summary_usd"]["veo_calls"] == 0
    assert plan["cost_summary_usd"]["per_frame_output_usd"] == pytest.approx(0.102)
    assert plan["cost_summary_usd"]["total_output_usd"] == pytest.approx(0.204)

    frame_ids = [f["frame_index"] for f in plan["frames"]]
    assert frame_ids == [468, 253]
    for f_entry in plan["frames"]:
        assert [v["style_key"] for v in f_entry["variants"]] == [
            "zackd_clone",
            "semi_realistic_cgi",
            "clone_photoreal",
        ]
        for v in f_entry["variants"]:
            assert v["image_paths"] == [f_entry["original_frame_path"]]
