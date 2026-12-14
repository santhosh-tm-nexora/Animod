"""Google Veo REST client supporting Vertex AI (ADC, us-central1) and Gemini API fallback."""

from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path
from typing import Any

import requests

from src.config import Settings
from src.ledger import CostLedger, LedgerEntry, ReconciliationRequiredError, hash_payload
from src.vertex_client import (
    REQUIRED_VEO_ASPECT_RATIO,
    REQUIRED_VEO_RESOLUTION,
    VEO_RETIME_MAX,
    VEO_RETIME_MIN,
    VertexClient,
    choose_veo_duration_bucket,
    enforce_google_cap,
    hash_file_ref,
    snap_veo_duration,
    validate_retime_ratio,
    validate_veo_payload,
)

__all__ = [
    "VeoClient",
    "build_veo_payload",
    "choose_veo_duration_bucket",
    "snap_veo_duration",
    "validate_retime_ratio",
    "validate_veo_payload",
    "VEO_RETIME_MIN",
    "VEO_RETIME_MAX",
]

GEMINI_V1BETA_BASE = "https://generativelanguage.googleapis.com/v1beta"


def _encode_image_obj(path: Path) -> dict[str, str]:
    mime, _ = mimetypes.guess_type(str(path))
    return {
        "bytesBase64Encoded": base64.b64encode(path.read_bytes()).decode("ascii"),
        "mimeType": mime or "image/png",
    }


def build_veo_payload(
    *,
    prompt: str,
    start_image_path: Path,
    end_image_path: Path | None = None,
    aspect_ratio: str = REQUIRED_VEO_ASPECT_RATIO,
    duration_sec: int = 4,
    resolution: str = REQUIRED_VEO_RESOLUTION,
    generate_audio: bool = False,
    model_id: str = "veo-3.1-fast-generate-001",
) -> dict[str, Any]:
    """Build and validate a Veo request payload (720p, 9:16, 4/6/8s, generateAudio=false)."""
    instance: dict[str, Any] = {
        "prompt": prompt,
        "image": _encode_image_obj(start_image_path),
    }
    if end_image_path is not None:
        instance["lastFrame"] = _encode_image_obj(end_image_path)

    payload: dict[str, Any] = {
        "instances": [instance],
        "parameters": {
            "aspectRatio": aspect_ratio,
            "durationSeconds": duration_sec,
            "resolution": resolution,
            "generateAudio": generate_audio,
            "sampleCount": 1,
        },
    }
    validate_veo_payload(payload, model_id=model_id)
    return payload


class VeoClient:
    """Calls Google Veo long-running video generation API with CostLedger tracking.

    Routes via Vertex AI ADC (`us-central1`, `veo-3.1-fast-generate-001`) by default when
    `use_vertex=True` or `settings.clone_backend == "vertex"`.
    """

    def __init__(
        self,
        settings: Settings,
        ledger: CostLedger,
        *,
        use_vertex: bool | None = None,
    ) -> None:
        self.settings = settings
        self.ledger = ledger
        if use_vertex is None:
            self.use_vertex = (settings.clone_backend == "vertex") or (not settings.gemini_api_key)
        else:
            self.use_vertex = use_vertex
        self._vertex = VertexClient(settings, ledger) if self.use_vertex else None

    def generate_video(
        self,
        *,
        step_key: str,
        stage: str,
        prompt: str,
        start_image_path: Path,
        out_path: Path,
        end_image_path: Path | None = None,
        aspect_ratio: str = REQUIRED_VEO_ASPECT_RATIO,
        duration_sec: float = 4.0,
        model_id: str | None = None,
    ) -> Path:
        """Generate a silent 720p 9:16 video clip with Veo and save MP4 to out_path."""
        if self._vertex is not None:
            return self._vertex.generate_video(
                step_key=step_key,
                stage=stage,
                prompt=prompt,
                start_image_path=start_image_path,
                out_path=out_path,
                end_image_path=end_image_path,
                aspect_ratio=aspect_ratio,
                duration_sec=duration_sec,
                model_id=model_id,
            )

        model = model_id or self.settings.veo_model
        veo_dur = snap_veo_duration(duration_sec, model)
        payload = build_veo_payload(
            prompt=prompt,
            start_image_path=start_image_path,
            end_image_path=end_image_path,
            aspect_ratio=aspect_ratio,
            duration_sec=veo_dur,
            resolution=REQUIRED_VEO_RESOLUTION,
            generate_audio=False,
            model_id=model,
        )

        p_hash = hash_payload(
            {
                "provider": "gemini_veo",
                "model": model,
                "prompt": prompt,
                "start": hash_file_ref(start_image_path),
                "end": hash_file_ref(end_image_path) if end_image_path else None,
                "parameters": payload["parameters"],
            }
        )
        est_usd = round(veo_dur * self.settings.cost_veo_per_sec, 4)
        existing = self.ledger.find_by_step_key(step_key)
        if existing is not None and existing.status == "COMPLETED" and existing.payload_hash == p_hash:
            if out_path.exists():
                return out_path
            raise ReconciliationRequiredError(
                f"Step '{step_key}' already COMPLETED (entry={existing.entry_id}) with matching payload_hash={p_hash}, "
                f"but expected output file is missing on disk: {out_path}."
            )

        enforce_google_cap(
            self.ledger,
            self.settings,
            step_key=step_key,
            estimated_usd=est_usd,
            payload_hash=p_hash,
        )
        entry = self.ledger.reserve(
            step_key=step_key,
            stage=stage,
            provider="gemini_veo",
            model_id=model,
            payload_hash=p_hash,
            estimated_usd=est_usd,
        )
        if entry.status == "COMPLETED":
            if out_path.exists():
                return out_path
            raise ReconciliationRequiredError(
                f"Step '{step_key}' already COMPLETED (entry={entry.entry_id}) with matching payload_hash={p_hash}, "
                f"but expected output file is missing on disk: {out_path}."
            )

        headers = {
            "Content-Type": "application/json",
            "X-goog-api-key": self.settings.gemini_api_key,
        }

        if entry.status != "SUBMITTED" or not entry.provider_job_id:
            submit_url = f"{GEMINI_V1BETA_BASE}/models/{model}:predictLongRunning"
            self.ledger.mark_submitting(
                entry,
                f"Submitting paid Veo request ({step_key}) — reconcile if interrupted before operation ID is persisted",
            )
            try:
                resp = requests.post(
                    submit_url,
                    headers=headers,
                    json=payload,
                    timeout=self.settings.submit_timeout_sec,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                self.ledger.mark_unknown(entry, f"Veo submit error: {exc}")
                raise ReconciliationRequiredError(
                    f"Timeout/connection loss submitting '{step_key}' to Veo. Marked UNKNOWN (entry={entry.entry_id})."
                ) from exc

            if 400 <= resp.status_code < 500:
                self.ledger.release(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
                resp.raise_for_status()
            if resp.status_code >= 500:
                self.ledger.mark_unknown(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
                raise ReconciliationRequiredError(
                    f"Veo 5xx submitting '{step_key}'. Marked UNKNOWN (entry={entry.entry_id})."
                )

            op_name = resp.json().get("name", "")
            if not op_name:
                self.ledger.mark_unknown(entry, f"Veo returned no operation name: {resp.text[:300]}")
                raise ReconciliationRequiredError(
                    f"Veo returned no operation name for '{step_key}'. Marked UNKNOWN."
                )
            self.ledger.mark_submitted(
                entry,
                provider_job_id=op_name,
                status_url=f"{GEMINI_V1BETA_BASE}/{op_name}",
                response_url=str(out_path),
            )

        op_data = self._poll_gemini_operation(entry)
        self._save_and_commit_gemini(entry=entry, op_data=op_data, out_path=out_path, veo_dur=veo_dur, est_usd=est_usd)
        return out_path

    def _poll_gemini_operation(self, entry: LedgerEntry) -> dict[str, Any]:
        op_name = entry.provider_job_id
        poll_url = entry.status_url or f"{GEMINI_V1BETA_BASE}/{op_name}"
        deadline = time.monotonic() + self.settings.poll_max_wait_sec

        while True:
            if time.monotonic() > deadline:
                self.ledger.mark_unknown(entry, f"Veo poll timeout after {self.settings.poll_max_wait_sec}s")
                raise TimeoutError(f"Veo operation {op_name} timed out")
            time.sleep(self.settings.poll_interval_sec)
            r = requests.get(poll_url, headers={"X-goog-api-key": self.settings.gemini_api_key}, timeout=30)
            if r.status_code in (429, 502, 503, 504):
                continue
            r.raise_for_status()
            op_data = r.json()
            if op_data.get("done"):
                return op_data

    def _save_and_commit_gemini(
        self,
        *,
        entry: LedgerEntry,
        op_data: dict[str, Any],
        out_path: Path,
        veo_dur: int,
        est_usd: float,
    ) -> None:
        if "error" in op_data:
            err_msg = str(op_data["error"])[:300]
            self.ledger.release(entry, f"Veo operation failed: {err_msg}")
            raise RuntimeError(f"Veo operation failed: {err_msg}")

        video_uri = _extract_video_uri(op_data)
        if not video_uri:
            self.ledger.release(entry, f"Veo response missing video URI: {str(op_data)[:300]}")
            raise RuntimeError(f"Veo response missing video URI for {entry.step_key}")

        dl = requests.get(
            video_uri,
            headers={"X-goog-api-key": self.settings.gemini_api_key},
            allow_redirects=True,
            timeout=120,
        )
        dl.raise_for_status()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(dl.content)

        self.ledger.commit(
            entry,
            actual_usd=est_usd,
            billed_units=f"{veo_dur}s",
            billed_seconds=float(veo_dur),
            output_meta={"out_path": str(out_path), "operation": entry.provider_job_id},
        )

    def resume_submitted(self, out_dir: Path | None = None) -> list[str]:
        """Resume polling for any SUBMITTED Veo jobs in CostLedger."""
        if self._vertex is not None:
            return self._vertex.resume_submitted(out_dir=out_dir)
        resumed: list[str] = []
        for entry in self.ledger.get_pending_submitted():
            if entry.provider != "gemini_veo":
                continue
            target_str = entry.response_url or entry.output_meta.get("out_path", "")
            out_path = Path(target_str) if target_str else (
                (out_dir or (self.ledger.run_dir / "clone_videos")) / f"{entry.step_key}.mp4"
            )
            op_data = self._poll_gemini_operation(entry)
            veo_dur = int(round(entry.billed_seconds or (entry.estimated_usd / max(self.settings.cost_veo_per_sec, 1e-6))))
            self._save_and_commit_gemini(
                entry=entry,
                op_data=op_data,
                out_path=out_path,
                veo_dur=veo_dur,
                est_usd=entry.estimated_usd,
            )
            resumed.append(entry.entry_id)
        return resumed

    def reconcile_unknown(
        self,
        action: str = "inspect",
        job_id: str = "",
        entry_id: str = "",
        out_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        """Inspect or resolve UNKNOWN Veo entries before retrying."""
        if self._vertex is not None:
            return self._vertex.reconcile_unknown(action=action, job_id=job_id, entry_id=entry_id, out_path=out_path)
        unknowns = [e for e in self.ledger.get_unknown_entries() if e.provider == "gemini_veo"]
        report: list[dict[str, Any]] = []
        for entry in unknowns:
            if entry_id and entry.entry_id != entry_id:
                continue
            if action == "attach-job-id" and job_id:
                target = out_path or Path(entry.response_url or (self.ledger.run_dir / "clone_videos" / f"{entry.step_key}.mp4"))
                self.ledger.mark_submitted(
                    entry,
                    provider_job_id=job_id,
                    status_url=f"{GEMINI_V1BETA_BASE}/{job_id}",
                    response_url=str(target),
                )
                op_data = self._poll_gemini_operation(entry)
                veo_dur = int(round(entry.billed_seconds or (entry.estimated_usd / max(self.settings.cost_veo_per_sec, 1e-6))))
                self._save_and_commit_gemini(
                    entry=entry,
                    op_data=op_data,
                    out_path=target,
                    veo_dur=veo_dur,
                    est_usd=entry.estimated_usd,
                )
                report.append({"entry_id": entry.entry_id, "resolved_as": "COMPLETED", "job_id": job_id})
            elif action == "confirm-not-charged":
                self.ledger.release(entry, "Confirmed with provider that timed-out submission was not charged.")
                report.append({"entry_id": entry.entry_id, "resolved_as": "FAILED_RELEASED"})
            else:
                report.append(
                    {
                        "entry_id": entry.entry_id,
                        "step_key": entry.step_key,
                        "model_id": entry.model_id,
                        "reserved_usd": entry.estimated_usd,
                        "error": entry.error,
                    }
                )
        return report


def _extract_video_uri(op_data: dict[str, Any]) -> str | None:
    resp = op_data.get("response", {})
    gen_resp = resp.get("generateVideoResponse", {})
    samples = gen_resp.get("generatedSamples", [])
    if samples and isinstance(samples, list):
        uri = samples[0].get("video", {}).get("uri")
        if uri:
            return uri
    gen_vids = resp.get("generatedVideos", [])
    if gen_vids and isinstance(gen_vids, list):
        uri = gen_vids[0].get("video", {}).get("uri")
        if uri:
            return uri
    return None
