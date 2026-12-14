"""Persistent per-run cost ledger with pre-call reservation, job-ID resume, and UNKNOWN reconciliation."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class BudgetExceededError(RuntimeError):
    """Raised when reserving a paid call would exceed MAX_RUN_COST_USD."""


class ReconciliationRequiredError(RuntimeError):
    """Raised when an UNKNOWN submission must be reconciled before retrying."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_payload(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass
class LedgerEntry:
    entry_id: str
    step_key: str
    stage: str
    provider: str
    model_id: str
    payload_hash: str
    estimated_usd: float
    actual_usd: float = 0.0
    billed_seconds: float = 0.0
    billed_units: str = ""
    status: str = "RESERVED"  # RESERVED | SUBMITTING | SUBMITTED | UNKNOWN | COMPLETED | FAILED_RELEASED
    provider_job_id: str = ""
    status_url: str = ""
    response_url: str = ""
    error: str = ""
    output_meta: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)


class CostLedger:
    """Thread-safe / crash-safe JSON cost ledger per run directory."""

    def __init__(self, run_dir: Path, max_run_cost_usd: float) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "cost_ledger.json"
        self.max_run_cost_usd = max_run_cost_usd
        self.entries: list[LedgerEntry] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.entries = [LedgerEntry(**item) for item in raw.get("entries", [])]

    def _save(self) -> None:
        payload = {
            "max_run_cost_usd": self.max_run_cost_usd,
            "committed_usd": round(self.committed_usd(), 4),
            "reserved_or_unknown_usd": round(self.reserved_or_unknown_usd(), 4),
            "total_exposure_usd": round(self.total_exposure_usd(), 4),
            "entries": [asdict(e) for e in self.entries],
        }
        tmp_path = self.path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.path)

    def committed_usd(self) -> float:
        return sum(e.actual_usd for e in self.entries if e.status == "COMPLETED")

    def reserved_or_unknown_usd(self) -> float:
        return sum(
            e.estimated_usd
            for e in self.entries
            if e.status in {"RESERVED", "SUBMITTING", "SUBMITTED", "UNKNOWN"}
        )

    def total_exposure_usd(self) -> float:
        return self.committed_usd() + self.reserved_or_unknown_usd()

    def find_by_step_key(self, step_key: str) -> LedgerEntry | None:
        for entry in reversed(self.entries):
            if entry.step_key == step_key and entry.status != "FAILED_RELEASED":
                return entry
        return None

    def get_unknown_entries(self) -> list[LedgerEntry]:
        return [e for e in self.entries if e.status in {"UNKNOWN", "SUBMITTING"}]

    def get_pending_submitted(self) -> list[LedgerEntry]:
        return [e for e in self.entries if e.status == "SUBMITTED" and e.provider_job_id]

    def reserve(
        self,
        *,
        step_key: str,
        stage: str,
        provider: str,
        model_id: str,
        payload_hash: str,
        estimated_usd: float,
    ) -> LedgerEntry:
        existing = self.find_by_step_key(step_key)
        if existing is not None:
            if existing.status in {"UNKNOWN", "SUBMITTING"}:
                raise ReconciliationRequiredError(
                    f"Step '{step_key}' is in {existing.status} state (entry={existing.entry_id}). "
                    "Run `python main.py reconcile` before retrying to prevent duplicate billing."
                )
            if existing.status == "COMPLETED" and existing.payload_hash != payload_hash:
                # Prompt/parameters changed (e.g., edited manifest): keep prior spend committed
                # and fall through to reserve a fresh attempt for the new payload_hash.
                existing = None
            elif existing.status == "RESERVED" and existing.payload_hash != payload_hash:
                self.release(existing, "Superseded by updated payload before submission.")
                existing = None
            else:
                return existing

        projected = self.total_exposure_usd() + estimated_usd
        if projected > self.max_run_cost_usd + 1e-9:
            raise BudgetExceededError(
                f"Projected spend ${projected:.4f} exceeds MAX_RUN_COST_USD=${self.max_run_cost_usd:.2f} "
                f"(attempting step='{step_key}', est=${estimated_usd:.4f})."
            )

        entry = LedgerEntry(
            entry_id=uuid.uuid4().hex[:12],
            step_key=step_key,
            stage=stage,
            provider=provider,
            model_id=model_id,
            payload_hash=payload_hash,
            estimated_usd=round(estimated_usd, 4),
        )
        self.entries.append(entry)
        self._save()
        return entry

    def mark_submitting(
        self,
        entry: LedgerEntry,
        note: str = "Submitting paid request — reconcile if interrupted before response",
    ) -> None:
        entry.status = "SUBMITTING"
        entry.error = note
        entry.updated_at = _now_iso()
        self._save()

    def mark_submitted(
        self,
        entry: LedgerEntry,
        *,
        provider_job_id: str,
        status_url: str = "",
        response_url: str = "",
    ) -> None:
        entry.status = "SUBMITTED"
        entry.provider_job_id = provider_job_id
        entry.status_url = status_url
        entry.response_url = response_url
        entry.updated_at = _now_iso()
        self._save()

    def mark_unknown(self, entry: LedgerEntry, error: str) -> None:
        entry.status = "UNKNOWN"
        entry.error = error
        entry.updated_at = _now_iso()
        self._save()

    def commit(
        self,
        entry: LedgerEntry,
        *,
        actual_usd: float,
        billed_seconds: float = 0.0,
        billed_units: str = "",
        output_meta: dict[str, Any] | None = None,
    ) -> None:
        entry.status = "COMPLETED"
        entry.actual_usd = round(actual_usd, 4)
        entry.billed_seconds = billed_seconds
        entry.billed_units = billed_units
        if output_meta is not None:
            entry.output_meta = output_meta
        entry.error = ""
        entry.updated_at = _now_iso()
        self._save()

    def release(self, entry: LedgerEntry, error: str) -> None:
        entry.status = "FAILED_RELEASED"
        entry.error = error
        entry.updated_at = _now_iso()
        self._save()

    def summary_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "entry_id": e.entry_id,
                "step_key": e.step_key,
                "stage": e.stage,
                "model_id": e.model_id,
                "status": e.status,
                "job_id": e.provider_job_id or "-",
                "est_usd": e.estimated_usd,
                "actual_usd": e.actual_usd,
                "billed_sec": e.billed_seconds,
                "units": e.billed_units,
            }
            for e in self.entries
        ]
