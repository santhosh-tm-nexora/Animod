"""fal.ai Queue REST client with job-ID persistence, timeout->UNKNOWN protection, and resume polling."""

from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path
from typing import Any

import requests

from src.config import Settings
from src.ledger import CostLedger, LedgerEntry, ReconciliationRequiredError, hash_payload

FAL_QUEUE_BASE = "https://queue.fal.run"


def file_to_data_uri(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def download_file(url: str, dest: Path, timeout_sec: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=timeout_sec, stream=True)
    resp.raise_for_status()
    with dest.open("wb") as fh:
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                fh.write(chunk)
    return dest


class FalQueueClient:
    """Submits jobs to queue.fal.run, persists request_id immediately, and reconciles timeouts."""

    def __init__(self, settings: Settings, ledger: CostLedger) -> None:
        self.settings = settings
        self.ledger = ledger

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Key {self.settings.fal_key}",
            "Content-Type": "application/json",
        }

    def run_job(
        self,
        *,
        step_key: str,
        stage: str,
        model_id: str,
        payload: dict[str, Any],
        estimated_usd: float,
        billed_seconds: float = 0.0,
        billed_units: str = "",
    ) -> dict[str, Any]:
        """Reserve budget, submit (or resume) a fal.ai queue job, poll to completion, and commit."""
        p_hash = hash_payload({"model": model_id, "payload": payload})
        entry = self.ledger.reserve(
            step_key=step_key,
            stage=stage,
            provider="fal.ai",
            model_id=model_id,
            payload_hash=p_hash,
            estimated_usd=estimated_usd,
        )

        if entry.status == "COMPLETED":
            return entry.output_meta.get("result", {})

        if entry.status == "RESERVED":
            self._submit(entry, model_id, payload)

        if entry.status == "SUBMITTED":
            result = self._poll_until_done(entry)
            self.ledger.commit(
                entry,
                actual_usd=estimated_usd,
                billed_seconds=billed_seconds,
                billed_units=billed_units,
                output_meta={"result": result},
            )
            return result

        raise ReconciliationRequiredError(
            f"Unexpected entry status '{entry.status}' for step '{step_key}'."
        )

    def _submit(self, entry: LedgerEntry, model_id: str, payload: dict[str, Any]) -> None:
        url = f"{FAL_QUEUE_BASE}/{model_id}"
        try:
            resp = requests.post(
                url,
                headers=self._headers(),
                json=payload,
                timeout=self.settings.submit_timeout_sec,
            )
        except (requests.Timeout, requests.ConnectionError) as exc:
            # Submission response was lost before receiving request_id:
            # Mark UNKNOWN so a rerun never blindly submits a duplicate billable job.
            self.ledger.mark_unknown(entry, f"Submission timeout/connection loss: {exc}")
            raise ReconciliationRequiredError(
                f"Timeout submitting '{entry.step_key}' to {model_id}. "
                f"Marked UNKNOWN (entry={entry.entry_id}). Run `reconcile` before retrying."
            ) from exc

        if 400 <= resp.status_code < 500:
            self.ledger.release(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
            resp.raise_for_status()

        if resp.status_code >= 500:
            self.ledger.mark_unknown(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
            raise ReconciliationRequiredError(
                f"Server 5xx submitting '{entry.step_key}'. Marked UNKNOWN (entry={entry.entry_id})."
            )

        data = resp.json()
        request_id = data.get("request_id", "")
        if not request_id:
            self.ledger.mark_unknown(entry, f"Missing request_id in response: {data}")
            raise ReconciliationRequiredError(
                f"Missing request_id for '{entry.step_key}'. Marked UNKNOWN."
            )

        self.ledger.mark_submitted(
            entry,
            provider_job_id=request_id,
            status_url=data.get(
                "status_url", f"{FAL_QUEUE_BASE}/{model_id}/requests/{request_id}/status"
            ),
            response_url=data.get(
                "response_url", f"{FAL_QUEUE_BASE}/{model_id}/requests/{request_id}"
            ),
        )

    def _poll_until_done(self, entry: LedgerEntry) -> dict[str, Any]:
        status_url = (
            entry.status_url
            or f"{FAL_QUEUE_BASE}/{entry.model_id}/requests/{entry.provider_job_id}/status"
        )
        response_url = (
            entry.response_url
            or f"{FAL_QUEUE_BASE}/{entry.model_id}/requests/{entry.provider_job_id}"
        )

        deadline = time.monotonic() + self.settings.poll_max_wait_sec
        while time.monotonic() < deadline:
            resp = requests.get(status_url, headers=self._headers(), timeout=30)
            resp.raise_for_status()
            state = resp.json()
            status = state.get("status", "")
            if status == "COMPLETED":
                res_resp = requests.get(response_url, headers=self._headers(), timeout=60)
                res_resp.raise_for_status()
                return res_resp.json()
            if status in {"FAILED", "CANCELLED"}:
                err_msg = f"fal.ai job {entry.provider_job_id} ended with status={status}: {state}"
                self.ledger.release(entry, err_msg)
                raise RuntimeError(err_msg)
            time.sleep(self.settings.poll_interval_sec)

        raise TimeoutError(
            f"Polling timed out for job {entry.provider_job_id}. "
            "Job ID is saved in cost_ledger.json; rerun to resume polling without re-submitting."
        )

    def resume_submitted(self) -> list[str]:
        """Resume polling for any SUBMITTED jobs that already have a provider_job_id."""
        resumed = []
        for entry in self.ledger.get_pending_submitted():
            result = self._poll_until_done(entry)
            self.ledger.commit(
                entry,
                actual_usd=entry.estimated_usd,
                billed_seconds=entry.billed_seconds,
                billed_units=entry.billed_units,
                output_meta={"result": result},
            )
            resumed.append(entry.entry_id)
        return resumed

    def reconcile_unknown(self, action: str = "inspect", job_id: str = "", entry_id: str = "") -> list[dict[str, Any]]:
        """Inspect or manually resolve UNKNOWN entries against fal.ai before retrying."""
        unknowns = self.ledger.get_unknown_entries()
        report: list[dict[str, Any]] = []
        for entry in unknowns:
            if entry_id and entry.entry_id != entry_id:
                continue
            if action == "attach-job-id" and job_id:
                self.ledger.mark_submitted(entry, provider_job_id=job_id)
                result = self._poll_until_done(entry)
                self.ledger.commit(
                    entry,
                    actual_usd=entry.estimated_usd,
                    billed_seconds=entry.billed_seconds,
                    billed_units=entry.billed_units,
                    output_meta={"result": result},
                )
                report.append({"entry_id": entry.entry_id, "resolved_as": "COMPLETED", "job_id": job_id})
            elif action == "confirm-not-charged":
                self.ledger.release(entry, "Confirmed with provider that timed-out submission was not accepted.")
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
