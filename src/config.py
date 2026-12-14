"""Central configuration, swappable model IDs, style wrappers, and cost guardrails."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

ASSETS_DIR = ROOT_DIR / "assets"
ANCHORS_DIR = ASSETS_DIR / "anchors"
SFX_DIR = ASSETS_DIR / "sfx"
RUNS_DIR = ROOT_DIR / "runs"

STYLE_WRAPPERS = {
    "semi_realistic_cgi": (
        "stylized semi-realistic 3D CGI render, soft studio lighting, clean materials, "
        "high-detail 3D explainer animation; NO motion blur, NO text, NO extra limbs"
    ),
    "matte_clay": (
        "matte 3D clay Blender Cycles render, clean mannequin proportions, soft studio lighting, "
        "smooth solid colors; NO photorealistic skin, NO motion blur, NO text, NO extra limbs"
    ),
    "clone_photoreal": (
        "photorealistic live-action cinema render, realistic human skin and hair, natural fabric textures, "
        "volumetric atmosphere, realistic lighting and shadows; restyle only — preserve exact perspective, "
        "focal length, camera angle, and subject scale; NO cartoon shading, NO low-poly geometry, NO text, NO watermarks"
    ),
    "zackd_clone": (
        "polished high-end 3D CGI render in the same visual family as the source frame: "
        "stylized rendered characters with smooth skin and fabric shading (not live-action photography), "
        "clean game-engine-quality materials, dramatic overcast storm lighting, "
        "volumetric dust and cloud detail in the funnel; keep the source's character design, colors and layout; "
        "NO live-action photography, NO film grain, NO text, NO watermarks"
    ),
}


@dataclass(frozen=True)
class Settings:
    # API Keys
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    fal_key: str = field(default_factory=lambda: os.getenv("FAL_KEY", ""))
    elevenlabs_api_key: str = field(default_factory=lambda: os.getenv("ELEVENLABS_API_KEY", ""))

    # Swappable Model IDs
    gemini_flash_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_FLASH_MODEL", "gemini-3.8-flash")
    )
    flux_image_model: str = field(
        default_factory=lambda: os.getenv("FLUX_IMAGE_MODEL", "blackforestlabs/flux-3/text-to-image")
    )
    gemini_image_edit_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_IMAGE_EDIT_MODEL", "fal-ai/gemini-25-flash-image/edit")
    )
    h3_max_video_model: str = field(
        default_factory=lambda: os.getenv("H3_MAX_VIDEO_MODEL", "minimax/h3-max/camera-controls")
    )
    kling_video_model: str = field(
        default_factory=lambda: os.getenv("KLING_VIDEO_MODEL", "fal-ai/kling-video/v2.6/pro/image-to-video")
    )
    ltx_video_model: str = field(
        default_factory=lambda: os.getenv("LTX_VIDEO_MODEL", "fal-ai/ltx-2.3-22b/image-to-video")
    )
    nano_banana_model: str = field(
        default_factory=lambda: os.getenv("NANO_BANANA_MODEL", "gemini-2.5-flash-image")
    )
    veo_model: str = field(
        default_factory=lambda: os.getenv("VEO_MODEL", "veo-3.1-fast-generate-001")
    )
    fal_nano_banana_model: str = field(
        default_factory=lambda: os.getenv("FAL_NANO_BANANA_MODEL", "fal-ai/gemini-25-flash-image/edit")
    )
    fal_veo_model: str = field(
        default_factory=lambda: os.getenv("FAL_VEO_MODEL", "fal-ai/veo3.1/first-last-frame-to-video")
    )
    clone_backend: str = field(
        default_factory=lambda: os.getenv("CLONE_BACKEND", "vertex")
    )

    # Google Cloud Vertex AI (ADC) Settings for Clone Mode
    vertex_project_id: str = field(
        default_factory=lambda: (
            os.getenv("VERTEX_PROJECT_ID")
            or os.getenv("GOOGLE_CLOUD_PROJECT")
            or os.getenv("GCP_PROJECT")
            or ""
        )
    )
    vertex_global_location: str = field(
        default_factory=lambda: os.getenv("VERTEX_GLOBAL_LOCATION", "global")
    )
    vertex_veo_location: str = field(
        default_factory=lambda: os.getenv("VERTEX_VEO_LOCATION", "us-central1")
    )
    vertex_nano_banana_model: str = field(
        default_factory=lambda: os.getenv("VERTEX_NANO_BANANA_MODEL", "gemini-nano-banana-3")
    )
    vertex_nano_banana_fallback_model: str = "gemini-nano-banana-2.1"
    allow_nano_banana_fallback: bool = field(
        default_factory=lambda: os.getenv("ALLOW_NANO_BANANA_FALLBACK", "").strip().lower() in {"1", "true", "yes"}
    )
    vertex_veo_model: str = field(
        default_factory=lambda: os.getenv("VERTEX_VEO_MODEL", "veo-3.1-fast-generate-001")
    )
    vertex_vision_location: str = field(
        default_factory=lambda: os.getenv("VERTEX_VISION_LOCATION", "us-central1")
    )
    vertex_vision_model: str = field(
        default_factory=lambda: os.getenv("VERTEX_VISION_MODEL", "gemini-2.5-flash")
    )
    elevenlabs_model: str = field(
        default_factory=lambda: os.getenv("ELEVENLABS_MODEL", "eleven_flash_v2_5")
    )
    elevenlabs_voice_id: str = field(
        default_factory=lambda: os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
    )

    # Style Settings
    style_mode: str = field(default_factory=lambda: os.getenv("STYLE_MODE", "semi_realistic_cgi"))

    # Cost & Retry Guardrails
    max_image_retries: int = 2
    max_video_retries: int = 1
    max_run_cost_usd: float = field(
        default_factory=lambda: float(os.getenv("MAX_RUN_COST_USD", "7.50"))
    )
    max_google_run_cost_usd: float = field(
        default_factory=lambda: float(os.getenv("MAX_GOOGLE_RUN_COST_USD", "6.00"))
    )

    # Unit Cost Table (USD)
    cost_flux_1k: float = 0.048
    cost_gemini_edit: float = 0.0398
    cost_h3_max_5s: float = 0.40
    cost_ltx_5s: float = 0.18
    cost_kling_silent_per_sec: float = 0.07
    cost_nano_banana_image: float = 0.039
    cost_nano_banana_3_output: float = 0.034
    cost_nano_banana_image_input: float = 0.002
    cost_veo_per_sec: float = 0.08
    cost_elevenlabs_per_1k_chars: float = 0.04
    cost_gemini_flash_estimate_per_call: float = 0.002

    # Output Specs
    target_width: int = 1080
    target_height: int = 1920
    target_fps: int = 30

    # Timeouts (seconds)
    submit_timeout_sec: int = 30
    poll_interval_sec: int = 5
    poll_max_wait_sec: int = 600

    @property
    def style_wrapper(self) -> str:
        return STYLE_WRAPPERS.get(self.style_mode, STYLE_WRAPPERS["semi_realistic_cgi"])

    def validate_keys(
        self,
        *,
        require_gemini: bool = True,
        require_fal: bool = True,
        require_elevenlabs: bool = True,
        clone_mode: bool = False,
    ) -> list[str]:
        if clone_mode:
            require_gemini = False
            require_fal = False
        missing = []
        if require_gemini and not self.gemini_api_key:
            missing.append("GEMINI_API_KEY")
        if require_fal and not self.fal_key:
            missing.append("FAL_KEY")
        if require_elevenlabs and not self.elevenlabs_api_key:
            missing.append("ELEVENLABS_API_KEY")
        return missing
