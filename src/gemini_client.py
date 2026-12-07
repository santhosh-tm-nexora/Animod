"""Shared Gemini Flash REST client for text JSON planning and multimodal Vision QA."""

from __future__ import annotations

import base64
import json
import mimetypes
import time
from pathlib import Path
from typing import Any

import requests

from src.config import Settings
from src.ledger import CostLedger, hash_payload

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def _image_part(path: Path) -> dict[str, Any]:
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"inline_data": {"mime_type": mime, "data": b64}}


class GeminiFlashClient:
    """Calls Gemini Flash via REST and logs token/cost metadata into CostLedger."""

    def __init__(self, settings: Settings, ledger: CostLedger) -> None:
        self.settings = settings
        self.ledger = ledger

    def generate_json(
        self,
        *,
        step_key: str,
        stage: str,
        prompt: str,
        image_paths: list[Path] | None = None,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        parts: list[dict[str, Any]] = [{"text": prompt}]
        for img_path in image_paths or []:
            parts.append(_image_part(img_path))

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        p_hash = hash_payload(
            {
                "model": self.settings.gemini_flash_model,
                "prompt": prompt,
                "images": [str(p) for p in (image_paths or [])],
            }
        )
        entry = self.ledger.reserve(
            step_key=step_key,
            stage=stage,
            provider="gemini",
            model_id=self.settings.gemini_flash_model,
            payload_hash=p_hash,
            estimated_usd=self.settings.cost_gemini_flash_estimate_per_call,
        )
        if entry.status == "COMPLETED":
            return entry.output_meta.get("parsed", {})

        url = f"{GEMINI_API_BASE}/{self.settings.gemini_flash_model}:generateContent"
        try:
            resp = None
            for attempt in range(3):
                resp = requests.post(
                    url,
                    headers={
                        "Content-Type": "application/json",
                        "X-goog-api-key": self.settings.gemini_api_key,
                    },
                    json=payload,
                    timeout=(30, 600),
                )
                if resp.status_code in (429, 503) and attempt < 2:
                    time.sleep(5 * (attempt + 1))
                    continue
                break
            assert resp is not None
            if 400 <= resp.status_code < 500:
                self.ledger.release(entry, f"HTTP {resp.status_code}: {resp.text[:300]}")
                resp.raise_for_status()
            resp.raise_for_status()
        except requests.RequestException as exc:
            self.ledger.mark_unknown(entry, f"Gemini request error: {exc}")
            raise

        data = resp.json()
        usage = data.get("usageMetadata", {})
        in_tok = usage.get("promptTokenCount", 0)
        out_tok = usage.get("candidatesTokenCount", 0)
        # Conservative Gemini Flash rate estimate ($0.75/1M in, $3.75/1M out)
        actual_usd = (in_tok * 0.75 + out_tok * 3.75) / 1_000_000

        text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        self.ledger.commit(
            entry,
            actual_usd=max(actual_usd, 0.0001),
            billed_units=f"{in_tok}in/{out_tok}out tok",
            output_meta={"parsed": parsed, "usage": usage},
        )
        return parsed
