"""Offline tests for CostLedger reservation, resume polling, UNKNOWN reconciliation, and $6.00 Google cap."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
import requests

from src.config import Settings
from src.ledger import BudgetExceededError, CostLedger, ReconciliationRequiredError
from src.vertex_client import VertexClient, google_exposure_usd


def _make_png(path: Path) -> Path:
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


def test_ledger_reserve_before_submit_and_immediate_op_id_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    img = _make_png(tmp_path / "start.png")
    settings = Settings(vertex_project_id="proj-test", poll_interval_sec=0)
    ledger = CostLedger(run_dir, max_run_cost_usd=6.00)
    client = VertexClient(settings, ledger)

    monkeypatch.setattr(
        "src.vertex_client.get_vertex_credentials",
        lambda _cfg=None: ("fake-token", "proj-test", "mock-adc"),
    )

    observed_statuses_on_disk: list[str] = []

    def fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: Any) -> _DummyResponse:
        disk = globals()["json"].loads((run_dir / "cost_ledger.json").read_text(encoding="utf-8"))
        observed_statuses_on_disk.append(disk["entries"][0]["status"])
        if url.endswith(":predictLongRunning"):
            return _DummyResponse(200, {"name": "projects/proj-test/locations/us-central1/operations/op-123"})
        if url.endswith(":fetchPredictOperation"):
            # Operation ID must already be persisted as SUBMITTED before polling starts
            assert disk["entries"][0]["provider_job_id"] == "projects/proj-test/locations/us-central1/operations/op-123"
            return _DummyResponse(
                200,
                {"done": True, "response": {"videos": [{"bytesBase64Encoded": base64.b64encode(b"mp4").decode("ascii")}]}},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("src.vertex_client.requests.post", fake_post)

    client.generate_video(
        step_key="shot_1_veo",
        stage="Stage 4",
        prompt="One continuous shot, no cuts.",
        start_image_path=img,
        out_path=run_dir / "shot_1.mp4",
        duration_sec=4.0,
    )
    assert observed_statuses_on_disk == ["SUBMITTING", "SUBMITTED"]
    assert ledger.entries[0].status == "COMPLETED"
    assert ledger.committed_usd() == pytest.approx(0.32)


def test_resume_polling_without_duplicate_billing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    out_mp4 = run_dir / "clone_videos" / "shot_1.mp4"
    settings = Settings(vertex_project_id="proj-test", poll_interval_sec=0)
    ledger = CostLedger(run_dir, max_run_cost_usd=6.00)

    entry = ledger.reserve(
        step_key="shot_1_veo",
        stage="Stage 4",
        provider="vertex_veo",
        model_id="veo-3.1-fast-generate-001",
        payload_hash="abc123",
        estimated_usd=0.32,
    )
    ledger.mark_submitted(
        entry,
        provider_job_id="projects/proj-test/locations/us-central1/operations/op-resume",
        status_url="https://us-central1-aiplatform.googleapis.com/v1/projects/proj-test/locations/us-central1/publishers/google/models/veo-3.1-fast-generate-001:fetchPredictOperation",
        response_url=str(out_mp4),
    )

    client = VertexClient(settings, CostLedger(run_dir, max_run_cost_usd=6.00))
    monkeypatch.setattr(
        "src.vertex_client.get_vertex_credentials",
        lambda _cfg=None: ("fake-token", "proj-test", "mock-adc"),
    )

    called_urls: list[str] = []

    def fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: Any) -> _DummyResponse:
        called_urls.append(url)
        assert url.endswith(":fetchPredictOperation"), "Must resume polling, never re-submit :predictLongRunning"
        return _DummyResponse(
            200,
            {"done": True, "response": {"videos": [{"bytesBase64Encoded": base64.b64encode(b"resumed-mp4").decode("ascii")}]}},
        )

    monkeypatch.setattr("src.vertex_client.requests.post", fake_post)

    resumed_ids = client.resume_submitted()
    assert resumed_ids == [entry.entry_id]
    assert out_mp4.read_bytes() == b"resumed-mp4"
    assert len(called_urls) == 1
    assert client.ledger.committed_usd() == pytest.approx(0.32)


def test_unknown_must_be_reconciled_before_resubmit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    img = _make_png(tmp_path / "start.png")
    settings = Settings(vertex_project_id="proj-test", poll_interval_sec=0)
    ledger = CostLedger(run_dir, max_run_cost_usd=6.00)
    client = VertexClient(settings, ledger)

    monkeypatch.setattr(
        "src.vertex_client.get_vertex_credentials",
        lambda _cfg=None: ("fake-token", "proj-test", "mock-adc"),
    )

    def timeout_post(*args: Any, **kwargs: Any) -> _DummyResponse:
        raise requests.Timeout("submit timed out")

    monkeypatch.setattr("src.vertex_client.requests.post", timeout_post)

    with pytest.raises(ReconciliationRequiredError):
        client.generate_video(
            step_key="shot_timeout",
            stage="Stage 4",
            prompt="One continuous shot, no cuts.",
            start_image_path=img,
            out_path=run_dir / "shot.mp4",
            duration_sec=4.0,
        )
    assert ledger.entries[0].status == "UNKNOWN"

    # Retrying without reconciliation MUST fail with ReconciliationRequiredError and make zero POSTs
    monkeypatch.setattr(
        "src.vertex_client.requests.post",
        lambda *a, **kw: pytest.fail("Cannot resubmit while UNKNOWN exists"),
    )
    with pytest.raises(ReconciliationRequiredError):
        client.generate_video(
            step_key="shot_timeout",
            stage="Stage 4",
            prompt="One continuous shot, no cuts.",
            start_image_path=img,
            out_path=run_dir / "shot.mp4",
            duration_sec=4.0,
        )

    # Confirm-not-charged releases UNKNOWN -> FAILED_RELEASED, allowing retry
    report = client.reconcile_unknown(action="confirm-not-charged")
    assert report[0]["resolved_as"] == "FAILED_RELEASED"
    assert ledger.entries[0].status == "FAILED_RELEASED"

    # Also verify non-LRO entries cannot attach-job-id
    nb_entry = ledger.reserve(
        step_key="nb_unknown",
        stage="Stage 3",
        provider="vertex_nano_banana",
        model_id="gemini-nano-banana-3",
        payload_hash="nb1",
        estimated_usd=0.036,
    )
    ledger.mark_unknown(nb_entry, "503")
    nb_report = client.reconcile_unknown(action="attach-job-id", job_id="op-x", entry_id=nb_entry.entry_id)
    assert nb_report[0]["resolved_as"] == "SKIPPED_NON_LRO"


def test_payload_hash_mismatch_on_completed_reserves_fresh_entry_under_cap(tmp_path: Path) -> None:
    ledger = CostLedger(tmp_path / "run", max_run_cost_usd=6.00)
    e1 = ledger.reserve(
        step_key="shot_1_start",
        stage="KF",
        provider="vertex_nano_banana",
        model_id="gemini-nano-banana-3",
        payload_hash="hash_v1",
        estimated_usd=0.036,
    )
    ledger.commit(e1, actual_usd=0.036)

    # Same hash returns cached COMPLETED entry
    same = ledger.reserve(
        step_key="shot_1_start",
        stage="KF",
        provider="vertex_nano_banana",
        model_id="gemini-nano-banana-3",
        payload_hash="hash_v1",
        estimated_usd=0.036,
    )
    assert same.entry_id == e1.entry_id

    # Changed payload_hash (edited prompt) reserves new attempt while preserving prior spend
    e2 = ledger.reserve(
        step_key="shot_1_start",
        stage="KF",
        provider="vertex_nano_banana",
        model_id="gemini-nano-banana-3",
        payload_hash="hash_v2",
        estimated_usd=0.036,
    )
    assert e2.entry_id != e1.entry_id
    assert e2.status == "RESERVED"
    assert ledger.committed_usd() == pytest.approx(0.036)
    assert ledger.total_exposure_usd() == pytest.approx(0.072)


def test_google_cap_enforces_6_usd_and_tracks_elevenlabs_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    img = _make_png(tmp_path / "start.png")
    settings = Settings(vertex_project_id="proj-test", max_run_cost_usd=7.50, max_google_run_cost_usd=6.00)
    ledger = CostLedger(run_dir, max_run_cost_usd=settings.max_run_cost_usd)

    # Commit $1.00 of ElevenLabs spend + $5.80 of Google spend
    el = ledger.reserve(
        step_key="clone_tts",
        stage="Audio",
        provider="elevenlabs",
        model_id="eleven_flash_v2_5",
        payload_hash="tts1",
        estimated_usd=1.00,
    )
    ledger.commit(el, actual_usd=1.00)

    g1 = ledger.reserve(
        step_key="veo_prev",
        stage="Veo",
        provider="vertex_veo",
        model_id="veo-3.1-fast-generate-001",
        payload_hash="g1",
        estimated_usd=5.80,
    )
    ledger.commit(g1, actual_usd=5.80)

    assert google_exposure_usd(ledger) == pytest.approx(5.80)

    # Next $0.32 Veo call fits under total $7.50, but exceeds $6.00 Google cap -> must raise BudgetExceededError
    client = VertexClient(settings, ledger)
    monkeypatch.setattr(
        "src.vertex_client.get_vertex_credentials",
        lambda _cfg=None: ("fake-token", "proj-test", "mock-adc"),
    )
    with pytest.raises(BudgetExceededError, match="MAX_GOOGLE_RUN_COST_USD"):
        client.generate_video(
            step_key="veo_over_cap",
            stage="Veo",
            prompt="One continuous shot, no cuts.",
            start_image_path=img,
            out_path=run_dir / "over.mp4",
            duration_sec=4.0,
        )


def test_edited_retry_with_changed_payload_hash_is_capped_by_google_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    img = _make_png(tmp_path / "start.png")
    settings = Settings(vertex_project_id="proj-test", max_run_cost_usd=7.50, max_google_run_cost_usd=6.00)
    ledger = CostLedger(run_dir, max_run_cost_usd=settings.max_run_cost_usd)

    # Prior completed spend of $5.80 on same step_key with old hash
    prev = ledger.reserve(
        step_key="shot_1_veo",
        stage="Veo",
        provider="vertex_veo",
        model_id="veo-3.1-fast-generate-001",
        payload_hash="old_hash",
        estimated_usd=5.80,
    )
    ledger.commit(prev, actual_usd=5.80)

    client = VertexClient(settings, ledger)
    monkeypatch.setattr(
        "src.vertex_client.get_vertex_credentials",
        lambda _cfg=None: ("fake-token", "proj-test", "mock-adc"),
    )
    # Edited prompt produces a new payload_hash on the same step_key ($5.80 + $0.32 = $6.12 > $6.00)
    with pytest.raises(BudgetExceededError, match="MAX_GOOGLE_RUN_COST_USD"):
        client.generate_video(
            step_key="shot_1_veo",
            stage="Veo",
            prompt="Edited prompt: One continuous shot, no cuts.",
            start_image_path=img,
            out_path=run_dir / "shot_1.mp4",
            duration_sec=4.0,
        )


def test_interruption_before_op_id_persisted_blocks_duplicate_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    img = _make_png(tmp_path / "start.png")
    settings = Settings(vertex_project_id="proj-test", poll_interval_sec=0)
    ledger = CostLedger(run_dir, max_run_cost_usd=6.00)
    client = VertexClient(settings, ledger)

    monkeypatch.setattr(
        "src.vertex_client.get_vertex_credentials",
        lambda _cfg=None: ("fake-token", "proj-test", "mock-adc"),
    )

    def simulate_crash_mid_post(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt("process interrupted mid-POST before op ID returned")

    monkeypatch.setattr("src.vertex_client.requests.post", simulate_crash_mid_post)

    with pytest.raises(KeyboardInterrupt):
        client.generate_video(
            step_key="shot_crash_veo",
            stage="Veo",
            prompt="One continuous shot, no cuts.",
            start_image_path=img,
            out_path=run_dir / "crash.mp4",
            duration_sec=4.0,
        )

    # Reload fresh ledger from disk: status MUST be SUBMITTING and block duplicate submission
    reloaded = CostLedger(run_dir, max_run_cost_usd=6.00)
    assert reloaded.entries[0].status == "SUBMITTING"
    assert reloaded.entries[0].provider_job_id == ""
    assert len(reloaded.get_unknown_entries()) == 1

    reloaded_client = VertexClient(settings, reloaded)
    monkeypatch.setattr(
        "src.vertex_client.requests.post",
        lambda *a, **kw: pytest.fail("Must NOT resubmit while entry is in SUBMITTING state"),
    )
    with pytest.raises(ReconciliationRequiredError, match="SUBMITTING"):
        reloaded_client.generate_video(
            step_key="shot_crash_veo",
            stage="Veo",
            prompt="One continuous shot, no cuts.",
            start_image_path=img,
            out_path=run_dir / "crash.mp4",
            duration_sec=4.0,
        )


def test_completed_entry_missing_output_raises_reconciliation_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    img = _make_png(tmp_path / "start.png")
    out_img = run_dir / "kf.png"
    out_vid = run_dir / "vid.mp4"
    settings = Settings(vertex_project_id="proj-test", poll_interval_sec=0)
    ledger = CostLedger(run_dir, max_run_cost_usd=6.00)
    client = VertexClient(settings, ledger)

    monkeypatch.setattr(
        "src.vertex_client.get_vertex_credentials",
        lambda _cfg=None: ("fake-token", "proj-test", "mock-adc"),
    )

    def fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: Any) -> _DummyResponse:
        if url.endswith(":generateContent"):
            b64_img = base64.b64encode(img.read_bytes()).decode("ascii")
            return _DummyResponse(
                200,
                {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": b64_img}}]}}]},
            )
        if url.endswith(":predictLongRunning"):
            return _DummyResponse(200, {"name": "projects/proj-test/locations/us-central1/operations/op-done"})
        if url.endswith(":fetchPredictOperation"):
            return _DummyResponse(
                200,
                {"done": True, "response": {"videos": [{"bytesBase64Encoded": base64.b64encode(b"mp4").decode("ascii")}]}},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("src.vertex_client.requests.post", fake_post)

    client.generate_image(
        step_key="kf_1",
        stage="KF",
        prompt="Restyle",
        out_path=out_img,
        image_paths=[img],
    )
    client.generate_video(
        step_key="vid_1",
        stage="Veo",
        prompt="One continuous shot, no cuts.",
        start_image_path=img,
        out_path=out_vid,
        duration_sec=4.0,
    )

    # Delete both paid artifacts on disk and forbid any further HTTP POSTs
    out_img.unlink()
    out_vid.unlink()
    monkeypatch.setattr(
        "src.vertex_client.requests.post",
        lambda *a, **kw: pytest.fail("Must NOT re-submit paid job when COMPLETED artifact is missing"),
    )

    with pytest.raises(ReconciliationRequiredError, match="missing on disk"):
        client.generate_image(
            step_key="kf_1",
            stage="KF",
            prompt="Restyle",
            out_path=out_img,
            image_paths=[img],
        )
    with pytest.raises(ReconciliationRequiredError, match="missing on disk"):
        client.generate_video(
            step_key="vid_1",
            stage="Veo",
            prompt="One continuous shot, no cuts.",
            start_image_path=img,
            out_path=out_vid,
            duration_sec=4.0,
        )


def test_resuming_submitted_generate_video_polls_saved_op_id_without_resubmitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    img = _make_png(tmp_path / "start.png")
    out_vid = run_dir / "resumed.mp4"
    settings = Settings(vertex_project_id="proj-test", poll_interval_sec=0)
    ledger = CostLedger(run_dir, max_run_cost_usd=6.00)
    client = VertexClient(settings, ledger)

    monkeypatch.setattr(
        "src.vertex_client.get_vertex_credentials",
        lambda _cfg=None: ("fake-token", "proj-test", "mock-adc"),
    )

    # First run submits, persists op_id, then times out polling
    def submit_then_poll_timeout(url: str, headers: dict[str, str], json: dict[str, Any], timeout: Any) -> _DummyResponse:
        if url.endswith(":predictLongRunning"):
            return _DummyResponse(200, {"name": "projects/proj-test/locations/us-central1/operations/op-saved"})
        if url.endswith(":fetchPredictOperation"):
            return _DummyResponse(200, {"done": False})
        raise AssertionError(f"Unexpected URL: {url}")

    # Trigger immediate poll timeout by setting poll_max_wait_sec = -1 after submit
    monkeypatch.setattr("src.vertex_client.requests.post", submit_then_poll_timeout)
    settings_timeout = Settings(vertex_project_id="proj-test", poll_interval_sec=0, poll_max_wait_sec=-1)
    client_timeout = VertexClient(settings_timeout, ledger)

    with pytest.raises(TimeoutError):
        client_timeout.generate_video(
            step_key="vid_resume",
            stage="Veo",
            prompt="One continuous shot, no cuts.",
            start_image_path=img,
            out_path=out_vid,
            duration_sec=4.0,
        )
    # Note: mark_unknown sets UNKNOWN on poll timeout; simulate process restart while still SUBMITTED
    entry = ledger.entries[0]
    ledger.mark_submitted(
        entry,
        provider_job_id="projects/proj-test/locations/us-central1/operations/op-saved",
        status_url=entry.status_url,
        response_url=str(out_vid),
    )

    # Next call with same step_key must poll op-saved directly and NEVER call :predictLongRunning
    polled_ops: list[str] = []

    def poll_only(url: str, headers: dict[str, str], json: dict[str, Any], timeout: Any) -> _DummyResponse:
        assert url.endswith(":fetchPredictOperation"), "Must poll saved operation, not resubmit"
        polled_ops.append(json["operationName"])
        return _DummyResponse(
            200,
            {"done": True, "response": {"videos": [{"bytesBase64Encoded": base64.b64encode(b"ok-mp4").decode("ascii")}]}},
        )

    monkeypatch.setattr("src.vertex_client.requests.post", poll_only)
    res = client.generate_video(
        step_key="vid_resume",
        stage="Veo",
        prompt="One continuous shot, no cuts.",
        start_image_path=img,
        out_path=out_vid,
        duration_sec=4.0,
    )
    assert res == out_vid
    assert out_vid.read_bytes() == b"ok-mp4"
    assert polled_ops == ["projects/proj-test/locations/us-central1/operations/op-saved"]


def test_input_image_bytes_or_prompt_change_invalidates_payload_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    img = _make_png(tmp_path / "same_name.png")
    out_img = run_dir / "kf.png"
    settings = Settings(vertex_project_id="proj-test", poll_interval_sec=0)
    ledger = CostLedger(run_dir, max_run_cost_usd=6.00)
    client = VertexClient(settings, ledger)

    monkeypatch.setattr(
        "src.vertex_client.get_vertex_credentials",
        lambda _cfg=None: ("fake-token", "proj-test", "mock-adc"),
    )

    calls = 0

    def fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: Any) -> _DummyResponse:
        nonlocal calls
        calls += 1
        b64_img = base64.b64encode(f"out-{calls}".encode("ascii")).decode("ascii")
        return _DummyResponse(
            200,
            {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": b64_img}}]}}]},
        )

    monkeypatch.setattr("src.vertex_client.requests.post", fake_post)

    client.generate_image(
        step_key="kf_hash",
        stage="KF",
        prompt="Prompt v1",
        out_path=out_img,
        image_paths=[img],
    )
    assert calls == 1

    # Mutate input image bytes in-place at the exact same file path
    img.write_bytes(b"different-png-bytes-at-same-path")
    client.generate_image(
        step_key="kf_hash",
        stage="KF",
        prompt="Prompt v1",
        out_path=out_img,
        image_paths=[img],
    )
    assert calls == 2
    assert ledger.entries[0].payload_hash != ledger.entries[1].payload_hash

    # Mutate prompt only -> also invalidates payload_hash
    client.generate_image(
        step_key="kf_hash",
        stage="KF",
        prompt="Prompt v2",
        out_path=out_img,
        image_paths=[img],
    )
    assert calls == 3
    assert ledger.entries[1].payload_hash != ledger.entries[2].payload_hash
