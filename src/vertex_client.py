"""Google Cloud Vertex AI client using local Application Default Credentials (ADC).

Supports:
- Nano Banana 3 (`gemini-nano-banana-3`) on the `global` Vertex AI endpoint.
- Veo 3.1 Fast (`veo-3.1-fast-generate-001`) on the `us-central1` Vertex AI endpoint.
- Zero-spend `check_vertex_access()` helper for ADC, project ID, and endpoint/model checks.
- CostLedger integration with pre-call reservation, operation-ID persistence, resume polling,
  UNKNOWN reconciliation, and a $6.00 USD full-run Google spend cap (ElevenLabs tracked separately).
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

from src.config import Settings
from src.ledger import (
    BudgetExceededError,
    CostLedger,
    LedgerEntry,
    ReconciliationRequiredError,
    hash_payload,
)

VERTEX_GLOBAL_HOST = "https://aiplatform.googleapis.com/v1"
VERTEX_REGIONAL_HOST_TEMPLATE = "https://{location}-aiplatform.googleapis.com/v1"

NANO_BANANA_3_MODEL = "gemini-nano-banana-3"
NANO_BANANA_2_1_MODEL = "gemini-nano-banana-2.1"
VEO_3_1_FAST_MODEL = "veo-3.1-fast-generate-001"

VALID_VEO_DURATIONS = (4, 6, 8)
REQUIRED_VEO_RESOLUTION = "720p"
REQUIRED_VEO_ASPECT_RATIO = "9:16"
VEO_RETIME_MIN = 0.90
VEO_RETIME_MAX = 1.10


class VertexAuthError(RuntimeError):
    """Raised when local Application Default Credentials (ADC) or project ID are missing/invalid."""


class ModelUnavailableError(RuntimeError):
    """Raised when a required Vertex AI model (e.g. gemini-nano-banana-3) is unavailable."""


def vertex_base_url(location: str) -> str:
    loc = (location or "global").strip()
    if loc == "global":
        return VERTEX_GLOBAL_HOST
    return VERTEX_REGIONAL_HOST_TEMPLATE.format(location=loc)


def vertex_model_url(project_id: str, location: str, model_id: str, action: str = "") -> str:
    base = vertex_base_url(location)
    url = f"{base}/projects/{project_id}/locations/{location}/publishers/google/models/{model_id}"
    return f"{url}:{action}" if action else url


def vertex_publisher_model_url(location: str, model_id: str) -> str:
    return f"{vertex_base_url(location)}/publishers/google/models/{model_id}"


def is_google_provider(provider: str) -> bool:
    """Return True for Google/Vertex providers; excludes ElevenLabs and fal.ai."""
    p = (provider or "").lower()
    return p.startswith("vertex") or p.startswith("gemini")


def google_exposure_usd(ledger: CostLedger) -> float:
    """Total committed + reserved/submitted/unknown USD across Google providers only."""
    committed = sum(
        e.actual_usd for e in ledger.entries if is_google_provider(e.provider) and e.status == "COMPLETED"
    )
    pending = sum(
        e.estimated_usd
        for e in ledger.entries
        if is_google_provider(e.provider) and e.status in {"RESERVED", "SUBMITTING", "SUBMITTED", "UNKNOWN"}
    )
    return committed + pending


def enforce_google_cap(
    ledger: CostLedger,
    settings: Settings,
    *,
    step_key: str,
    estimated_usd: float,
    payload_hash: str | None = None,
) -> None:
    """Enforce the full-run Google USD cap ($6.00 default), tracking ElevenLabs separately."""
    existing = ledger.find_by_step_key(step_key)
    net_delta = estimated_usd
    if existing is not None:
        if existing.status in {"UNKNOWN", "SUBMITTING", "SUBMITTED"}:
            return
        if existing.status == "COMPLETED" and (payload_hash is None or existing.payload_hash == payload_hash):
            return
        if existing.status == "RESERVED":
            if payload_hash is None or existing.payload_hash == payload_hash:
                return
            if is_google_provider(existing.provider):
                net_delta = estimated_usd - existing.estimated_usd
    projected = google_exposure_usd(ledger) + net_delta
    if projected > settings.max_google_run_cost_usd + 1e-9:
        raise BudgetExceededError(
            f"Projected Google spend ${projected:.4f} exceeds MAX_GOOGLE_RUN_COST_USD="
            f"${settings.max_google_run_cost_usd:.2f} (attempting step='{step_key}', est=${estimated_usd:.4f}; "
            "ElevenLabs tracked separately)."
        )


def valid_veo_durations(model_id: str = VEO_3_1_FAST_MODEL) -> tuple[int, ...]:
    """Return supported integer duration buckets for a Veo model."""
    if "veo-2" in model_id:
        return (5, 6, 7, 8)
    return VALID_VEO_DURATIONS


def validate_retime_ratio(
    retained_source_dur: float,
    target_edit_dur: float,
    *,
    min_ratio: float = VEO_RETIME_MIN,
    max_ratio: float = VEO_RETIME_MAX,
) -> dict[str, Any]:
    """Compute retained_source_dur / target_edit_dur and verify 0.90-1.10x retime compliance."""
    if target_edit_dur <= 0:
        raise ValueError(f"target_edit_dur must be > 0, got {target_edit_dur!r}")
    if retained_source_dur <= 0:
        raise ValueError(f"retained_source_dur must be > 0, got {retained_source_dur!r}")
    ratio = retained_source_dur / target_edit_dur
    ok = (min_ratio - 1e-9) <= ratio <= (max_ratio + 1e-9)
    return {
        "retained_source_dur": round(retained_source_dur, 4),
        "target_edit_dur": round(target_edit_dur, 4),
        "retime_ratio": round(ratio, 4),
        "within_cap": ok,
        "cap_min": min_ratio,
        "cap_max": max_ratio,
    }


def choose_veo_duration_bucket(
    duration_sec: float,
    model_id: str = VEO_3_1_FAST_MODEL,
    *,
    min_ratio: float = VEO_RETIME_MIN,
    max_ratio: float = VEO_RETIME_MAX,
) -> dict[str, Any]:
    """Select the Veo duration bucket (4/6/8s) using 0.90-1.10x target/bucket tolerance.

    If one or more buckets yield target_sec / bucket in [0.90, 1.10] (e.g. 4.17s -> 4s
    because 4.17/4 = 1.0425), picks the bucket closest to 1.0 (ties favor smaller bucket).
    Otherwise picks the smallest bucket >= duration_sec (or max bucket if longer) and
    flags requires_trim_or_inpoint_search=True so the caller trims via -ss/-t rather than
    silently stretching outside 0.90-1.10x.
    """
    buckets = valid_veo_durations(model_id)
    target = max(0.0, float(duration_sec))
    in_range = [
        (abs((target / b) - 1.0), b)
        for b in buckets
        if (min_ratio - 1e-9) <= (target / b) <= (max_ratio + 1e-9)
    ]
    if in_range:
        in_range.sort(key=lambda item: (round(item[0], 9), item[1]))
        bucket = in_range[0][1]
        return {
            "target_sec": round(target, 4),
            "bucket_sec": bucket,
            "ratio": round(target / bucket, 4),
            "in_retime_tolerance": True,
            "requires_trim_or_inpoint_search": False,
            "valid_buckets": buckets,
        }

    covering = [b for b in buckets if b >= target - 1e-9]
    bucket = covering[0] if covering else buckets[-1]
    return {
        "target_sec": round(target, 4),
        "bucket_sec": bucket,
        "ratio": round(target / bucket, 4) if bucket else 0.0,
        "in_retime_tolerance": False,
        "requires_trim_or_inpoint_search": True,
        "valid_buckets": buckets,
    }


def snap_veo_duration(duration_sec: float, model_id: str = VEO_3_1_FAST_MODEL) -> int:
    """Snap target duration to valid Veo bucket (4/6/8s for Veo 3.x) with 0.90-1.10x tolerance."""
    return int(choose_veo_duration_bucket(duration_sec, model_id)["bucket_sec"])


def validate_veo_payload(payload: dict[str, Any], *, model_id: str = VEO_3_1_FAST_MODEL) -> None:
    """Validate the actual Veo request payload before reservation or submission."""
    instances = payload.get("instances")
    if not isinstance(instances, list) or not instances:
        raise ValueError("Veo payload must contain a non-empty 'instances' list.")
    first = instances[0]
    if not isinstance(first, dict) or not first.get("prompt") or not isinstance(first.get("image"), dict):
        raise ValueError("Veo payload instance[0] must include 'prompt' and 'image'.")

    params = payload.get("parameters")
    if not isinstance(params, dict):
        raise ValueError("Veo payload must contain a 'parameters' dict.")

    resolution = params.get("resolution")
    if resolution != REQUIRED_VEO_RESOLUTION:
        raise ValueError(
            f"Veo payload parameters.resolution must be '{REQUIRED_VEO_RESOLUTION}', got {resolution!r}."
        )

    aspect_ratio = params.get("aspectRatio")
    if aspect_ratio != REQUIRED_VEO_ASPECT_RATIO:
        raise ValueError(
            f"Veo payload parameters.aspectRatio must be '{REQUIRED_VEO_ASPECT_RATIO}', got {aspect_ratio!r}."
        )

    allowed_durations = valid_veo_durations(model_id)
    duration = params.get("durationSeconds")
    if isinstance(duration, bool) or not isinstance(duration, int) or duration not in allowed_durations:
        raise ValueError(
            f"Veo payload parameters.durationSeconds must be one of {allowed_durations}, got {duration!r}."
        )

    if params.get("generateAudio") is not False:
        raise ValueError(
            f"Veo payload parameters.generateAudio must be explicitly False, got {params.get('generateAudio')!r}."
        )


def hash_file_ref(path: Path) -> str:
    """Return a stable content fingerprint for an input file path."""
    if path.exists() and path.is_file():
        return f"{path}:{hashlib.sha256(path.read_bytes()).hexdigest()[:16]}"
    return str(path)


def _encode_image_b64(path: Path) -> tuple[str, str]:
    mime, _ = mimetypes.guess_type(str(path))
    return (mime or "image/png"), base64.b64encode(path.read_bytes()).decode("ascii")


def _encode_veo_image_obj(path: Path) -> dict[str, str]:
    mime, b64 = _encode_image_b64(path)
    return {"bytesBase64Encoded": b64, "mimeType": mime}


def _encode_gemini_image_part(path: Path) -> dict[str, Any]:
    mime, b64 = _encode_image_b64(path)
    return {"inlineData": {"mimeType": mime, "data": b64}}


def get_vertex_credentials(settings: Settings | None = None) -> tuple[str, str, str]:
    """Resolve local ADC access token and GCP project ID without persisting credentials.

    Returns:
        (access_token, project_id, auth_method)
    """
    cfg = settings or Settings()
    configured_project = (
        cfg.vertex_project_id
        or os.getenv("VERTEX_PROJECT_ID", "")
        or os.getenv("GOOGLE_CLOUD_PROJECT", "")
        or os.getenv("GCP_PROJECT", "")
        or os.getenv("GCLOUD_PROJECT", "")
    ).strip()

    # Primary: google-auth ADC
    try:
        import google.auth
        from google.auth.transport.requests import Request as GoogleAuthRequest

        creds, adc_project = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        if not creds.valid or not creds.token:
            creds.refresh(GoogleAuthRequest())
        token = getattr(creds, "token", None)
        project_id = configured_project or (adc_project or "").strip()
        if not token:
            raise VertexAuthError("ADC credentials did not yield an access token.")
        if not project_id:
            raise VertexAuthError(
                "No GCP project ID found. Set VERTEX_PROJECT_ID or GOOGLE_CLOUD_PROJECT, "
                "or run `gcloud config set project <PROJECT_ID>`."
            )
        return token, project_id, "google-auth-adc"
    except ImportError:
        pass
    except Exception as exc:
        raise VertexAuthError(
            f"Application Default Credentials (ADC) failed: {exc}. "
            "Run `gcloud auth application-default login` or set GOOGLE_APPLICATION_CREDENTIALS locally."
        ) from exc

    # Fallback: gcloud CLI ADC if google-auth is not installed
    try:
        tok_proc = subprocess.run(
            ["gcloud", "auth", "application-default", "print-access-token"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        token = tok_proc.stdout.strip()
        if tok_proc.returncode != 0 or not token:
            err = (tok_proc.stderr or tok_proc.stdout or "").strip()
            raise VertexAuthError(
                f"Local ADC not available ({err or 'gcloud ADC failed'}). "
                "Run `gcloud auth application-default login` and `pip install google-auth`."
            )
        project_id = configured_project
        if not project_id:
            proj_proc = subprocess.run(
                ["gcloud", "config", "get-value", "project"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
            val = proj_proc.stdout.strip()
            if val and val != "(unset)":
                project_id = val
        if not project_id:
            raise VertexAuthError(
                "No GCP project ID found. Set VERTEX_PROJECT_ID or GOOGLE_CLOUD_PROJECT, "
                "or run `gcloud config set project <PROJECT_ID>`."
            )
        return token, project_id, "gcloud-cli-adc"
    except FileNotFoundError as exc:
        raise VertexAuthError(
            "Neither `google-auth` nor `gcloud` CLI is available for ADC. "
            "Install `google-auth` (`pip install google-auth`) and run `gcloud auth application-default login`."
        ) from exc


def _probe_model_get(
    *,
    token: str,
    project_id: str,
    location: str,
    model_id: str,
    timeout_sec: int = 15,
) -> dict[str, Any]:
    """Zero-spend GET check for Vertex AI publisher model availability."""
    headers = {"Authorization": f"Bearer {token}"}
    v1_base = vertex_base_url(location)
    v1beta1_base = v1_base[:-3] + "/v1beta1" if v1_base.endswith("/v1") else v1_base
    urls = [
        vertex_model_url(project_id, location, model_id),
        vertex_publisher_model_url(location, model_id),
        f"{v1beta1_base}/publishers/google/models/{model_id}",
    ]
    last_status = 0
    last_detail = ""
    for url in urls:
        try:
            resp = requests.get(url, headers=headers, timeout=timeout_sec)
        except requests.RequestException as exc:
            last_detail = str(exc)
            continue
        last_status = resp.status_code
        if resp.status_code == 200:
            data = resp.json()
            return {
                "model": model_id,
                "location": location,
                "available": True,
                "verified": True,
                "status": "VERIFIED",
                "http_status": 200,
                "checked_url": url,
                "resource_name": data.get("name", ""),
            }
        last_detail = resp.text[:240]
        if resp.status_code in (401, 403):
            break
    return {
        "model": model_id,
        "location": location,
        "available": False,
        "verified": False,
        "status": "UNVERIFIED",
        "http_status": last_status,
        "checked_url": urls[-1],
        "error": last_detail,
    }


def check_vertex_access(
    settings: Settings | None = None,
    *,
    check_models: bool = True,
    timeout_sec: int = 15,
) -> dict[str, Any]:
    """Zero-spend check of local ADC credentials, project ID, and Vertex endpoint/model availability.

    Performs GET metadata requests only and never submits any paid generation job.
    Explicitly verifies configured models (including vision QA model) and flags unverified
    models rather than assuming any model ID exists.
    """
    cfg = settings or Settings()
    result: dict[str, Any] = {
        "ok": False,
        "zero_spend": True,
        "adc_ok": False,
        "project_id_ok": False,
        "project_id": "",
        "auth_method": "",
        "endpoints": {},
        "models": {},
        "unverified_models": [],
        "errors": [],
    }

    try:
        token, project_id, auth_method = get_vertex_credentials(cfg)
    except VertexAuthError as exc:
        result["errors"].append(str(exc))
        return result

    result["adc_ok"] = True
    result["project_id_ok"] = bool(project_id)
    result["project_id"] = project_id
    result["auth_method"] = auth_method
    headers = {"Authorization": f"Bearer {token}"}

    # Verify regional us-central1 Vertex AI endpoint reachability & IAM (GET location)
    veo_loc = cfg.vertex_veo_location
    loc_url = f"{vertex_base_url(veo_loc)}/projects/{project_id}/locations/{veo_loc}"
    try:
        loc_resp = requests.get(loc_url, headers=headers, timeout=timeout_sec)
        result["endpoints"][veo_loc] = {
            "reachable": loc_resp.status_code == 200,
            "http_status": loc_resp.status_code,
            "url": loc_url,
        }
        if loc_resp.status_code != 200:
            result["errors"].append(
                f"Vertex endpoint {veo_loc} returned HTTP {loc_resp.status_code}: {loc_resp.text[:200]}"
            )
    except requests.RequestException as exc:
        result["endpoints"][veo_loc] = {"reachable": False, "error": str(exc), "url": loc_url}
        result["errors"].append(f"Vertex endpoint {veo_loc} request failed: {exc}")

    # Verify vision location if different from veo_loc and global
    vision_loc = cfg.vertex_vision_location
    if vision_loc not in (veo_loc, cfg.vertex_global_location):
        vis_url = f"{vertex_base_url(vision_loc)}/projects/{project_id}/locations/{vision_loc}"
        try:
            v_resp = requests.get(vis_url, headers=headers, timeout=timeout_sec)
            result["endpoints"][vision_loc] = {
                "reachable": v_resp.status_code == 200,
                "http_status": v_resp.status_code,
                "url": vis_url,
            }
            if v_resp.status_code != 200:
                result["errors"].append(
                    f"Vertex endpoint {vision_loc} returned HTTP {v_resp.status_code}: {v_resp.text[:200]}"
                )
        except requests.RequestException as exc:
            result["endpoints"][vision_loc] = {"reachable": False, "error": str(exc), "url": vis_url}
            result["errors"].append(f"Vertex endpoint {vision_loc} request failed: {exc}")

    # Verify global Vertex AI endpoint reachability
    global_loc = cfg.vertex_global_location
    global_url = f"{vertex_base_url(global_loc)}/projects/{project_id}/locations/{global_loc}"
    try:
        g_resp = requests.get(global_url, headers=headers, timeout=timeout_sec)
        # Note: global location resource may return 200 or 404 on some APIs while publisher models work.
        result["endpoints"][global_loc] = {
            "reachable": g_resp.status_code in (200, 404),
            "http_status": g_resp.status_code,
            "url": global_url,
        }
        if g_resp.status_code in (401, 403):
            result["errors"].append(
                f"Vertex global endpoint auth/IAM error HTTP {g_resp.status_code}: {g_resp.text[:200]}"
            )
    except requests.RequestException as exc:
        result["endpoints"][global_loc] = {"reachable": False, "error": str(exc), "url": global_url}
        result["errors"].append(f"Vertex endpoint {global_loc} request failed: {exc}")

    if check_models:
        nano_info = _probe_model_get(
            token=token,
            project_id=project_id,
            location=cfg.vertex_global_location,
            model_id=cfg.vertex_nano_banana_model,
            timeout_sec=timeout_sec,
        )
        result["models"]["nano_banana_3"] = nano_info
        if not nano_info["available"]:
            result["unverified_models"].append(cfg.vertex_nano_banana_model)
            result["errors"].append(
                f"Model '{cfg.vertex_nano_banana_model}' is unverified/unavailable on Vertex '{cfg.vertex_global_location}' "
                f"(HTTP {nano_info.get('http_status')}). Stop and report; fallback "
                f"'{cfg.vertex_nano_banana_fallback_model}' requires explicit user approval."
            )

        veo_info = _probe_model_get(
            token=token,
            project_id=project_id,
            location=cfg.vertex_veo_location,
            model_id=cfg.vertex_veo_model,
            timeout_sec=timeout_sec,
        )
        result["models"]["veo_3_1_fast"] = veo_info
        if not veo_info["available"]:
            result["unverified_models"].append(cfg.vertex_veo_model)
            result["errors"].append(
                f"Model '{cfg.vertex_veo_model}' is unverified/unavailable on Vertex '{cfg.vertex_veo_location}' "
                f"(HTTP {veo_info.get('http_status')})."
            )

        vision_info = _probe_model_get(
            token=token,
            project_id=project_id,
            location=cfg.vertex_vision_location,
            model_id=cfg.vertex_vision_model,
            timeout_sec=timeout_sec,
        )
        result["models"]["vision"] = vision_info
        if not vision_info["available"]:
            result["unverified_models"].append(cfg.vertex_vision_model)
            result["errors"].append(
                f"Vision/QA model '{cfg.vertex_vision_model}' is unverified/unavailable on Vertex "
                f"'{cfg.vertex_vision_location}' (HTTP {vision_info.get('http_status')}). "
                "Set VERTEX_VISION_MODEL to a verified model ID."
            )

    result["ok"] = len(result["errors"]) == 0
    return result


class VertexClient:
    """Vertex AI client for Nano Banana 3 (global) and Veo 3.1 Fast (us-central1) with CostLedger."""

    def __init__(self, settings: Settings, ledger: CostLedger) -> None:
        self.settings = settings
        self.ledger = ledger

    def check_access(self, *, check_models: bool = True, timeout_sec: int = 15) -> dict[str, Any]:
        """Zero-spend check of ADC, project ID, and configured Vertex endpoints/models."""
        return check_vertex_access(
            self.settings,
            check_models=check_models,
            timeout_sec=timeout_sec,
        )

    def check_vertex_access(self, *, check_models: bool = True, timeout_sec: int = 15) -> dict[str, Any]:
        """Alias for `check_access()` matching module-level `check_vertex_access()`."""
        return self.check_access(check_models=check_models, timeout_sec=timeout_sec)

    def _auth_headers(self) -> tuple[dict[str, str], str]:
        token, project_id, _ = get_vertex_credentials(self.settings)
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }, project_id

    def generate_json(
        self,
        *,
        step_key: str,
        stage: str,
        prompt: str,
        image_paths: list[Path] | None = None,
        temperature: float = 0.2,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        """Run multimodal Vision/JSON analysis or QA via Vertex AI using ADC (no API key)."""
        model = model_id or self.settings.vertex_vision_model
        location = self.settings.vertex_vision_location
        refs = image_paths or []
        parts: list[dict[str, Any]] = [{"text": prompt}]
        for img_path in refs:
            parts.append(_encode_gemini_image_part(img_path))

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        p_hash = hash_payload(
            {
                "provider": "vertex_gemini",
                "location": location,
                "model": model,
                "prompt": prompt,
                "images": [hash_file_ref(p) for p in refs],
            }
        )
        est_usd = self.settings.cost_gemini_flash_estimate_per_call
        existing = self.ledger.find_by_step_key(step_key)
        if existing is not None and existing.status == "COMPLETED" and existing.payload_hash == p_hash:
            if "parsed" in existing.output_meta:
                return existing.output_meta["parsed"]
            raise ReconciliationRequiredError(
                f"Step '{step_key}' already COMPLETED (entry={existing.entry_id}) with matching payload_hash={p_hash}, "
                "but cached parsed output is missing. Reconcile before re-submitting a duplicate paid request."
            )

        headers, project_id = self._auth_headers()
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
            provider="vertex_gemini",
            model_id=model,
            payload_hash=p_hash,
            estimated_usd=est_usd,
        )
        if entry.status == "COMPLETED":
            if "parsed" in entry.output_meta:
                return entry.output_meta["parsed"]
            raise ReconciliationRequiredError(
                f"Step '{step_key}' already COMPLETED (entry={entry.entry_id}) with matching payload_hash={p_hash}, "
                "but cached parsed output is missing. Reconcile before re-submitting a duplicate paid request."
            )

        url = vertex_model_url(project_id, location, model, action="generateContent")
        self.ledger.mark_submitting(
            entry,
            f"Submitting paid Vertex vision request ({step_key}) — reconcile if interrupted before response",
        )
        try:
            resp = None
            for attempt in range(3):
                resp = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=(self.settings.submit_timeout_sec, 600),
                )
                if resp.status_code in (429, 503) and attempt < 2:
                    time.sleep(5 * (attempt + 1))
                    continue
                break
            assert resp is not None

            if resp.status_code == 404:
                self.ledger.release(entry, f"HTTP 404 model unverified/unavailable: {resp.text[:300]}")
                raise ModelUnavailableError(
                    f"Vertex vision/QA model '{model}' is unverified/unavailable at '{location}' (HTTP 404). "
                    "Set VERTEX_VISION_MODEL to a verified model ID."
                )
            if 400 <= resp.status_code < 500:
                self.ledger.release(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
                resp.raise_for_status()
            if resp.status_code >= 500:
                self.ledger.mark_unknown(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
                raise ReconciliationRequiredError(
                    f"Vertex 5xx on '{step_key}'. Marked UNKNOWN (entry={entry.entry_id})."
                )
        except (requests.Timeout, requests.ConnectionError) as exc:
            self.ledger.mark_unknown(entry, f"Vertex vision request error: {exc}")
            raise ReconciliationRequiredError(
                f"Network/timeout error on '{step_key}'. Marked UNKNOWN (entry={entry.entry_id})."
            ) from exc

        data = resp.json()
        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 0) or 0)
        out_tok = int(usage.get("candidatesTokenCount", 0) or 0)
        actual_usd = max((in_tok * 0.75 + out_tok * 3.75) / 1_000_000, 0.0001)

        raw_text = ""
        for cand in data.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                if "text" in part and part["text"]:
                    raw_text += str(part["text"])
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            self.ledger.release(entry, f"Vertex vision returned invalid JSON: {cleaned[:240]}")
            raise RuntimeError(f"Vertex vision returned invalid JSON for {step_key}: {exc}") from exc

        if not isinstance(parsed, dict):
            self.ledger.release(
                entry,
                f"Vertex vision returned non-object JSON ({type(parsed).__name__}): {cleaned[:240]}",
            )
            raise RuntimeError(
                f"Vertex vision returned non-object JSON ({type(parsed).__name__}) for {step_key}; expected JSON object."
            )

        self.ledger.commit(
            entry,
            actual_usd=actual_usd,
            billed_units=f"{in_tok}in/{out_tok}out tok",
            output_meta={"parsed": parsed, "usage": usage, "location": location},
        )
        return parsed

    def generate_image(
        self,
        *,
        step_key: str,
        stage: str,
        prompt: str,
        out_path: Path,
        image_paths: list[Path] | None = None,
        aspect_ratio: str = "9:16",
        model_id: str | None = None,
    ) -> Path:
        """Generate/edit an image using Nano Banana 3 on Vertex AI `global` endpoint."""
        model = model_id or self.settings.vertex_nano_banana_model
        if model == NANO_BANANA_2_1_MODEL and not self.settings.allow_nano_banana_fallback:
            raise ModelUnavailableError(
                f"Fallback model '{NANO_BANANA_2_1_MODEL}' is blocked until explicitly approved by the user "
                "(set ALLOW_NANO_BANANA_FALLBACK=true after user approval)."
            )

        refs = image_paths or []
        parts: list[dict[str, Any]] = [{"text": prompt}]
        for img_path in refs:
            parts.append(_encode_gemini_image_part(img_path))

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {"aspectRatio": aspect_ratio},
            },
        }
        p_hash = hash_payload(
            {
                "provider": "vertex_nano_banana",
                "location": self.settings.vertex_global_location,
                "model": model,
                "prompt": prompt,
                "aspect_ratio": aspect_ratio,
                "images": [hash_file_ref(p) for p in refs],
            }
        )
        est_usd = round(
            self.settings.cost_nano_banana_3_output
            + len(refs) * self.settings.cost_nano_banana_image_input,
            4,
        )

        existing = self.ledger.find_by_step_key(step_key)
        if existing is not None and existing.status == "COMPLETED" and existing.payload_hash == p_hash:
            if out_path.exists():
                return out_path
            raise ReconciliationRequiredError(
                f"Step '{step_key}' already COMPLETED (entry={existing.entry_id}) with matching payload_hash={p_hash}, "
                f"but expected output file is missing on disk: {out_path}. "
                "Restore/reconcile the paid artifact instead of re-submitting a duplicate paid request."
            )

        headers, project_id = self._auth_headers()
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
            provider="vertex_nano_banana",
            model_id=model,
            payload_hash=p_hash,
            estimated_usd=est_usd,
        )
        if entry.status == "COMPLETED":
            if out_path.exists():
                return out_path
            raise ReconciliationRequiredError(
                f"Step '{step_key}' already COMPLETED (entry={entry.entry_id}) with matching payload_hash={p_hash}, "
                f"but expected output file is missing on disk: {out_path}. "
                "Restore/reconcile the paid artifact instead of re-submitting a duplicate paid request."
            )

        url = vertex_model_url(
            project_id,
            self.settings.vertex_global_location,
            model,
            action="generateContent",
        )

        self.ledger.mark_submitting(
            entry,
            f"Submitting paid Vertex Nano Banana request ({step_key}) — reconcile if interrupted before response",
        )
        try:
            resp = None
            for attempt in range(3):
                resp = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=(self.settings.submit_timeout_sec, 300),
                )
                if resp.status_code in (429, 503) and attempt < 2:
                    time.sleep(5 * (attempt + 1))
                    continue
                break
            assert resp is not None

            if resp.status_code == 404:
                self.ledger.release(entry, f"HTTP 404 model unavailable: {resp.text[:300]}")
                raise ModelUnavailableError(
                    f"Model '{model}' is unavailable on Vertex AI '{self.settings.vertex_global_location}' "
                    f"endpoint (HTTP 404). Stop and report; fallback '{NANO_BANANA_2_1_MODEL}' "
                    "requires explicit user approval."
                )
            if 400 <= resp.status_code < 500:
                self.ledger.release(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
                resp.raise_for_status()
            if resp.status_code >= 500:
                self.ledger.mark_unknown(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
                raise ReconciliationRequiredError(
                    f"Vertex 5xx on '{step_key}'. Marked UNKNOWN (entry={entry.entry_id})."
                )
        except (requests.Timeout, requests.ConnectionError) as exc:
            self.ledger.mark_unknown(entry, f"Vertex Nano Banana request error: {exc}")
            raise ReconciliationRequiredError(
                f"Network/timeout error on '{step_key}'. Marked UNKNOWN (entry={entry.entry_id})."
            ) from exc

        data = resp.json()
        img_bytes = _extract_image_bytes(data)
        if not img_bytes:
            self.ledger.release(entry, f"Nano Banana response missing image bytes: {str(data)[:300]}")
            raise RuntimeError(f"Vertex Nano Banana response missing image data for {step_key}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(img_bytes)

        usage = data.get("usageMetadata", {})
        self.ledger.commit(
            entry,
            actual_usd=est_usd,
            billed_units="1_image",
            output_meta={"out_path": str(out_path), "usage": usage, "location": self.settings.vertex_global_location},
        )
        return out_path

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
        """Generate a silent 720p 9:16 video clip with Veo 3.1 Fast on Vertex AI `us-central1`."""
        model = model_id or self.settings.vertex_veo_model
        veo_dur = snap_veo_duration(duration_sec, model)

        instance: dict[str, Any] = {
            "prompt": prompt,
            "image": _encode_veo_image_obj(start_image_path),
        }
        if end_image_path is not None:
            instance["lastFrame"] = _encode_veo_image_obj(end_image_path)

        payload: dict[str, Any] = {
            "instances": [instance],
            "parameters": {
                "aspectRatio": aspect_ratio,
                "durationSeconds": veo_dur,
                "resolution": REQUIRED_VEO_RESOLUTION,
                "generateAudio": False,
                "sampleCount": 1,
            },
        }
        # Validate actual payload before reserving or calling Google
        validate_veo_payload(payload, model_id=model)

        p_hash = hash_payload(
            {
                "provider": "vertex_veo",
                "location": self.settings.vertex_veo_location,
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
                f"Step '{step_key}' already COMPLETED (entry={existing.entry_id}, "
                f"job_id={existing.provider_job_id or '-'}) with matching payload_hash={p_hash}, "
                f"but expected output file is missing on disk: {out_path}. "
                "Restore/reconcile the paid artifact instead of re-submitting a duplicate paid request."
            )

        headers, project_id = self._auth_headers()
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
            provider="vertex_veo",
            model_id=model,
            payload_hash=p_hash,
            estimated_usd=est_usd,
        )
        if entry.status == "COMPLETED":
            if out_path.exists():
                return out_path
            raise ReconciliationRequiredError(
                f"Step '{step_key}' already COMPLETED (entry={entry.entry_id}, "
                f"job_id={entry.provider_job_id or '-'}) with matching payload_hash={p_hash}, "
                f"but expected output file is missing on disk: {out_path}. "
                "Restore/reconcile the paid artifact instead of re-submitting a duplicate paid request."
            )

        location = self.settings.vertex_veo_location
        fetch_op_url = vertex_model_url(project_id, location, model, action="fetchPredictOperation")

        if entry.status != "SUBMITTED" or not entry.provider_job_id:
            submit_url = vertex_model_url(project_id, location, model, action="predictLongRunning")
            self.ledger.mark_submitting(
                entry,
                f"Submitting paid Vertex Veo request ({step_key}) — reconcile if interrupted before operation ID is persisted",
            )
            try:
                resp = requests.post(
                    submit_url,
                    headers=headers,
                    json=payload,
                    timeout=self.settings.submit_timeout_sec,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                self.ledger.mark_unknown(entry, f"Vertex Veo submit error: {exc}")
                raise ReconciliationRequiredError(
                    f"Timeout/network error submitting '{step_key}' to Vertex Veo. "
                    f"Marked UNKNOWN (entry={entry.entry_id}). Reconcile before retrying."
                ) from exc

            if 400 <= resp.status_code < 500:
                self.ledger.release(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
                resp.raise_for_status()
            if resp.status_code >= 500:
                self.ledger.mark_unknown(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
                raise ReconciliationRequiredError(
                    f"Vertex Veo 5xx submitting '{step_key}'. Marked UNKNOWN (entry={entry.entry_id})."
                )

            op_name = resp.json().get("name", "")
            if not op_name:
                self.ledger.mark_unknown(entry, f"Vertex Veo returned no operation name: {resp.text[:300]}")
                raise ReconciliationRequiredError(
                    f"Vertex Veo returned no operation name for '{step_key}'. Marked UNKNOWN."
                )
            self.ledger.mark_submitted(
                entry,
                provider_job_id=op_name,
                status_url=fetch_op_url,
                response_url=str(out_path),
            )

        op_data = self._poll_operation(entry)
        self._save_and_commit_video(entry=entry, op_data=op_data, out_path=out_path, veo_dur=veo_dur, est_usd=est_usd)
        return out_path

    def _poll_operation(self, entry: LedgerEntry) -> dict[str, Any]:
        op_name = entry.provider_job_id
        deadline = time.monotonic() + self.settings.poll_max_wait_sec

        while True:
            if time.monotonic() > deadline:
                self.ledger.mark_unknown(
                    entry,
                    f"Vertex Veo poll timeout after {self.settings.poll_max_wait_sec}s (op={op_name})",
                )
                raise TimeoutError(
                    f"Vertex Veo operation {op_name} timed out. Operation ID is persisted; rerun to resume polling."
                )
            time.sleep(self.settings.poll_interval_sec)
            headers, project_id = self._auth_headers()
            poll_url = entry.status_url or vertex_model_url(
                project_id,
                self.settings.vertex_veo_location,
                entry.model_id,
                action="fetchPredictOperation",
            )
            r = requests.post(
                poll_url,
                headers=headers,
                json={"operationName": op_name},
                timeout=30,
            )
            if r.status_code in (429, 502, 503, 504):
                continue
            r.raise_for_status()
            op_data = r.json()
            if op_data.get("done"):
                return op_data

    def _save_and_commit_video(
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
            self.ledger.release(entry, f"Vertex Veo operation failed: {err_msg}")
            raise RuntimeError(f"Vertex Veo operation failed: {err_msg}")

        video_bytes, video_uri = _extract_video_payload(op_data)
        if video_bytes is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(video_bytes)
        elif video_uri:
            headers, _ = self._auth_headers()
            dl_url = _gcs_to_https(video_uri) if video_uri.startswith("gs://") else video_uri
            dl = requests.get(dl_url, headers={"Authorization": headers["Authorization"]}, allow_redirects=True, timeout=120)
            dl.raise_for_status()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(dl.content)
        else:
            self.ledger.release(entry, f"Vertex Veo response missing video data: {str(op_data)[:300]}")
            raise RuntimeError(f"Vertex Veo response missing video data for {entry.step_key}")

        self.ledger.commit(
            entry,
            actual_usd=est_usd,
            billed_units=f"{veo_dur}s",
            billed_seconds=float(veo_dur),
            output_meta={
                "out_path": str(out_path),
                "operation": entry.provider_job_id,
                "location": self.settings.vertex_veo_location,
            },
        )

    def resume_submitted(self, out_dir: Path | None = None) -> list[str]:
        """Resume polling for any SUBMITTED Vertex Veo operations in CostLedger."""
        resumed: list[str] = []
        for entry in self.ledger.get_pending_submitted():
            if entry.provider != "vertex_veo":
                continue
            target_str = entry.response_url or entry.output_meta.get("out_path", "")
            if target_str:
                out_path = Path(target_str)
            elif out_dir is not None:
                out_path = out_dir / f"{entry.step_key}.mp4"
            else:
                out_path = self.ledger.run_dir / "clone_videos" / f"{entry.step_key}.mp4"
            op_data = self._poll_operation(entry)
            veo_dur = int(round(entry.billed_seconds or (entry.estimated_usd / max(self.settings.cost_veo_per_sec, 1e-6))))
            self._save_and_commit_video(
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
        """Inspect or resolve UNKNOWN Vertex entries before retrying."""
        unknowns = [e for e in self.ledger.get_unknown_entries() if is_google_provider(e.provider)]
        report: list[dict[str, Any]] = []
        for entry in unknowns:
            if entry_id and entry.entry_id != entry_id:
                continue
            if action == "attach-job-id" and job_id:
                if entry.provider != "vertex_veo":
                    report.append(
                        {
                            "entry_id": entry.entry_id,
                            "step_key": entry.step_key,
                            "provider": entry.provider,
                            "resolved_as": "SKIPPED_NON_LRO",
                            "error": (
                                f"Provider '{entry.provider}' is synchronous and does not support attach-job-id; "
                                "use action='confirm-not-charged' if confirmed unbilled."
                            ),
                        }
                    )
                    continue
                _, project_id = self._auth_headers()
                fetch_url = vertex_model_url(
                    project_id,
                    self.settings.vertex_veo_location,
                    entry.model_id,
                    action="fetchPredictOperation",
                )
                target = out_path or Path(entry.response_url or (self.ledger.run_dir / "clone_videos" / f"{entry.step_key}.mp4"))
                self.ledger.mark_submitted(
                    entry,
                    provider_job_id=job_id,
                    status_url=fetch_url,
                    response_url=str(target),
                )
                op_data = self._poll_operation(entry)
                veo_dur = int(round(entry.billed_seconds or (entry.estimated_usd / max(self.settings.cost_veo_per_sec, 1e-6))))
                self._save_and_commit_video(
                    entry=entry,
                    op_data=op_data,
                    out_path=target,
                    veo_dur=veo_dur,
                    est_usd=entry.estimated_usd,
                )
                report.append({"entry_id": entry.entry_id, "resolved_as": "COMPLETED", "job_id": job_id})
            elif action == "confirm-not-charged":
                self.ledger.release(entry, "Confirmed with Vertex AI that timed-out submission was not charged.")
                report.append({"entry_id": entry.entry_id, "resolved_as": "FAILED_RELEASED"})
            else:
                report.append(
                    {
                        "entry_id": entry.entry_id,
                        "step_key": entry.step_key,
                        "provider": entry.provider,
                        "model_id": entry.model_id,
                        "reserved_usd": entry.estimated_usd,
                        "error": entry.error,
                    }
                )
        return report


def _extract_image_bytes(data: dict[str, Any]) -> bytes | None:
    for cand in data.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                return base64.b64decode(inline["data"])
    return None


def _extract_video_payload(op_data: dict[str, Any]) -> tuple[bytes | None, str | None]:
    resp = op_data.get("response", {})

    # Vertex AI Veo predictLongRunning response format: response.videos[0]
    videos = resp.get("videos", [])
    if isinstance(videos, list) and videos:
        v0 = videos[0]
        if isinstance(v0, dict):
            if v0.get("bytesBase64Encoded"):
                return base64.b64decode(v0["bytesBase64Encoded"]), None
            if v0.get("gcsUri"):
                return None, v0["gcsUri"]
            if v0.get("uri"):
                return None, v0["uri"]

    # Alternate generateVideoResponse / generatedVideos format
    gen_resp = resp.get("generateVideoResponse", {})
    samples = gen_resp.get("generatedSamples", [])
    if isinstance(samples, list) and samples:
        vid = samples[0].get("video", {})
        if vid.get("bytesBase64Encoded"):
            return base64.b64decode(vid["bytesBase64Encoded"]), None
        if vid.get("uri"):
            return None, vid["uri"]

    gen_vids = resp.get("generatedVideos", [])
    if isinstance(gen_vids, list) and gen_vids:
        vid = gen_vids[0].get("video", {})
        if vid.get("bytesBase64Encoded"):
            return base64.b64decode(vid["bytesBase64Encoded"]), None
        if vid.get("uri"):
            return None, vid["uri"]

    return None, None


def _gcs_to_https(gcs_uri: str) -> str:
    without_scheme = gcs_uri[len("gs://"):]
    bucket, _, obj = without_scheme.partition("/")
    return f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{quote(obj, safe='')}?alt=media"


if __name__ == "__main__":
    _report = check_vertex_access()
    print(json.dumps(_report, indent=2))
    sys.exit(0 if _report.get("ok") else 1)
