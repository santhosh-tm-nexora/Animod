"""Offline tests for Vertex AI / Veo payload validation, duration bucketing, ADC, and access checks."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest
import requests

from src.config import Settings
from src.ledger import CostLedger
from src.veo_client import VeoClient, build_veo_payload, choose_veo_duration_bucket, snap_veo_duration
from src.vertex_client import (
    NANO_BANANA_2_1_MODEL,
    ModelUnavailableError,
    VertexAuthError,
    VertexClient,
    check_vertex_access,
    validate_veo_payload,
)


def _make_png(path: Path) -> Path:
    # Minimal 1x1 PNG bytes
    png_b64 = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
        "/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
    )
    path.write_bytes(base64.b64decode(png_b64))
    return path


class _DummyResponse:
    def __init__(self, status_code: int, payload: dict[str, Any] | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text or ""

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def test_validate_veo_payload_enforces_720p_916_duration_and_silent(tmp_path: Path) -> None:
    img = _make_png(tmp_path / "start.png")
    for dur in (4, 6, 8):
        payload = build_veo_payload(
            prompt="One continuous shot, no cuts.",
            start_image_path=img,
            aspect_ratio="9:16",
            duration_sec=dur,
            resolution="720p",
            generate_audio=False,
        )
        assert payload["parameters"]["resolution"] == "720p"
        assert payload["parameters"]["aspectRatio"] == "9:16"
        assert payload["parameters"]["durationSeconds"] == dur
        assert payload["parameters"]["generateAudio"] is False

    bad_cases = [
        {"resolution": "1080p"},
        {"aspect_ratio": "16:9"},
        {"duration_sec": 5},
        {"duration_sec": True},  # type: ignore[dict-item]
        {"generate_audio": True},
    ]
    for overrides in bad_cases:
        kwargs: dict[str, Any] = {
            "prompt": "One continuous shot, no cuts.",
            "start_image_path": img,
            "aspect_ratio": "9:16",
            "duration_sec": 4,
            "resolution": "720p",
            "generate_audio": False,
            **overrides,
        }
        with pytest.raises(ValueError):
            build_veo_payload(**kwargs)

    # Also validate direct validate_veo_payload on missing generateAudio
    with pytest.raises(ValueError):
        validate_veo_payload(
            {
                "instances": [{"prompt": "x", "image": {"bytesBase64Encoded": "AA==", "mimeType": "image/png"}}],
                "parameters": {"resolution": "720p", "aspectRatio": "9:16", "durationSeconds": 4},
            }
        )


def test_veo_submission_always_sends_720p_916_silent_4_6_8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img = _make_png(tmp_path / "start.png")
    settings = Settings(vertex_project_id="proj-test", clone_backend="vertex", poll_interval_sec=0)
    ledger = CostLedger(tmp_path / "run", max_run_cost_usd=6.00)
    client = VeoClient(settings, ledger, use_vertex=True)

    monkeypatch.setattr(
        "src.vertex_client.get_vertex_credentials",
        lambda _cfg=None: ("fake-token", "proj-test", "mock-adc"),
    )

    submitted_payloads: list[dict[str, Any]] = []

    def fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: Any) -> _DummyResponse:
        if url.endswith(":predictLongRunning"):
            submitted_payloads.append(json)
            return _DummyResponse(200, {"name": "projects/proj-test/locations/us-central1/operations/op-1"})
        if url.endswith(":fetchPredictOperation"):
            return _DummyResponse(
                200,
                {
                    "done": True,
                    "response": {
                        "videos": [{"bytesBase64Encoded": base64.b64encode(b"fake-mp4-bytes").decode("ascii")}]
                    },
                },
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("src.vertex_client.requests.post", fake_post)

    out = client.generate_video(
        step_key="t3_veo",
        stage="Stage 4",
        prompt="One continuous shot, no cuts. Camera rises and tilts up.",
        start_image_path=img,
        out_path=tmp_path / "out.mp4",
        aspect_ratio="9:16",
        duration_sec=4.17,
    )
    assert out.read_bytes() == b"fake-mp4-bytes"
    assert len(submitted_payloads) == 1
    params = submitted_payloads[0]["parameters"]
    assert params["resolution"] == "720p"
    assert params["aspectRatio"] == "9:16"
    assert params["durationSeconds"] == 4
    assert params["generateAudio"] is False


def test_veo_rejects_invalid_aspect_ratio_before_reserve_or_post(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img = _make_png(tmp_path / "start.png")
    settings = Settings(vertex_project_id="proj-test", clone_backend="vertex")
    ledger = CostLedger(tmp_path / "run", max_run_cost_usd=6.00)
    client = VeoClient(settings, ledger, use_vertex=True)

    called = False

    def fail_post(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("requests.post must not be called on invalid payload")

    monkeypatch.setattr("src.vertex_client.requests.post", fail_post)

    with pytest.raises(ValueError):
        client.generate_video(
            step_key="bad_aspect",
            stage="Stage 4",
            prompt="One continuous shot, no cuts.",
            start_image_path=img,
            out_path=tmp_path / "bad.mp4",
            aspect_ratio="16:9",
            duration_sec=4.0,
        )
    assert not called
    assert ledger.entries == []


def test_snap_veo_duration_with_090_110_tolerance() -> None:
    # 4.17 / 4 = 1.0425 -> within [0.90, 1.10], picks 4s
    b1 = choose_veo_duration_bucket(4.17)
    assert b1["bucket_sec"] == 4
    assert b1["in_retime_tolerance"] is True
    assert snap_veo_duration(4.17) == 4

    assert snap_veo_duration(3.75) == 4
    assert snap_veo_duration(5.60) == 6
    assert snap_veo_duration(7.40) == 8

    # Outside [0.90, 1.10]: picks smallest bucket >= target and flags trim/in-point search
    b2 = choose_veo_duration_bucket(1.95)
    assert b2["bucket_sec"] == 4
    assert b2["in_retime_tolerance"] is False
    assert b2["requires_trim_or_inpoint_search"] is True

    b3 = choose_veo_duration_bucket(4.80)
    assert b3["bucket_sec"] == 6
    assert b3["in_retime_tolerance"] is False
    assert b3["requires_trim_or_inpoint_search"] is True


def test_auth_failure_before_reserve_leaves_no_stale_reserved_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img = _make_png(tmp_path / "start.png")
    settings = Settings(vertex_project_id="proj-test", clone_backend="vertex")
    ledger = CostLedger(tmp_path / "run", max_run_cost_usd=6.00)
    client = VertexClient(settings, ledger)

    def raise_auth(_cfg: Any = None) -> tuple[str, str, str]:
        raise VertexAuthError("no local ADC")

    monkeypatch.setattr("src.vertex_client.get_vertex_credentials", raise_auth)

    with pytest.raises(VertexAuthError):
        client.generate_json(step_key="qa_1", stage="QA", prompt="Check", image_paths=[img])
    assert ledger.entries == []

    with pytest.raises(VertexAuthError):
        client.generate_image(step_key="img_1", stage="Img", prompt="Restyle", out_path=tmp_path / "o.png")
    assert ledger.entries == []

    with pytest.raises(VertexAuthError):
        client.generate_video(
            step_key="vid_1",
            stage="Vid",
            prompt="One continuous shot",
            start_image_path=img,
            out_path=tmp_path / "v.mp4",
        )
    assert ledger.entries == []


def test_generate_json_rejects_non_dict_and_releases_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img = _make_png(tmp_path / "start.png")
    settings = Settings(vertex_project_id="proj-test", clone_backend="vertex")
    ledger = CostLedger(tmp_path / "run", max_run_cost_usd=6.00)
    client = VertexClient(settings, ledger)

    monkeypatch.setattr(
        "src.vertex_client.get_vertex_credentials",
        lambda _cfg=None: ("fake-token", "proj-test", "mock-adc"),
    )
    monkeypatch.setattr(
        "src.vertex_client.requests.post",
        lambda *a, **kw: _DummyResponse(
            200,
            {"candidates": [{"content": {"parts": [{"text": '["not", "a", "dict"]'}]}}]},
        ),
    )

    with pytest.raises(RuntimeError, match="non-object JSON"):
        client.generate_json(step_key="qa_list", stage="QA", prompt="Check", image_paths=[img])

    assert len(ledger.entries) == 1
    assert ledger.entries[0].status == "FAILED_RELEASED"


def test_nano_banana_fallback_requires_approval_and_check_access_is_zero_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(vertex_project_id="proj-test", clone_backend="vertex", allow_nano_banana_fallback=False)
    ledger = CostLedger(tmp_path / "run", max_run_cost_usd=6.00)
    client = VertexClient(settings, ledger)

    with pytest.raises(ModelUnavailableError, match="explicitly approved"):
        client.generate_image(
            step_key="kf_1",
            stage="KF",
            prompt="Restyle",
            out_path=tmp_path / "kf.png",
            model_id=NANO_BANANA_2_1_MODEL,
        )

    monkeypatch.setattr(
        "src.vertex_client.get_vertex_credentials",
        lambda _cfg=None: ("fake-token", "proj-test", "mock-adc"),
    )
    monkeypatch.setattr(
        "src.vertex_client.requests.post",
        lambda *a, **kw: pytest.fail("check_vertex_access must never POST"),
    )

    def fake_get(url: str, headers: dict[str, str], timeout: Any) -> _DummyResponse:
        if "gemini-nano-banana-3" in url:
            return _DummyResponse(404, text="model not found")
        return _DummyResponse(200, {"name": url})

    monkeypatch.setattr("src.vertex_client.requests.get", fake_get)

    report = check_vertex_access(settings)
    assert report["zero_spend"] is True
    assert report["ok"] is False
    assert "gemini-nano-banana-3" in report["unverified_models"]
    assert report["models"]["nano_banana_3"]["status"] == "UNVERIFIED"
    assert report["models"]["veo_3_1_fast"]["status"] == "VERIFIED"
