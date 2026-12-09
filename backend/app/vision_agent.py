"""Gemini VLM perception client producing strict FrameAnalysis objects."""

from __future__ import annotations

import os
from pathlib import Path
import random
import time
from typing import Any, Final, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import Field

from app.schemas import DetectedObject, FrameAnalysis, StrictSchema, TelemetryPacket
from app.video_pipeline import Keyframe

DEFAULT_MODEL: Final[str] = "gemini-3.5-flash-lite"
DEFAULT_ENV_PATH: Final[Path] = Path(__file__).resolve().parents[1] / ".env"
TRANSIENT_STATUS_CODES: Final[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504})

PERCEPTION_SYSTEM_INSTRUCTION: Final[str] = (
    "You are the visual perception component of an autonomous drone security system. "
    "Analyze the provided camera frame strictly for observable visual facts: visible "
    "objects, current activity, a concise factual caption, and neutral risk signals "
    "(e.g., 'after_hours_presence', 'vehicle_movement', 'person_near_gate'). "
    "Do NOT invent or repeat telemetry fields, and do NOT assign alert severity levels."
)


class VisionExtraction(StrictSchema):
    """Slim VLM-only perception schema so the model never regenerates telemetry."""

    objects: list[DetectedObject] = Field(default_factory=list)
    activity: str = Field(min_length=1)
    caption: str = Field(min_length=1)
    risk_signals: list[str] = Field(default_factory=list)


def _format_perception_prompt(
    telemetry: TelemetryPacket,
    recent_captions: Sequence[str],
) -> str:
    """Build the perception prompt with ground-truth telemetry and recent context."""
    captions_window = list(recent_captions)[-3:]
    history_block = (
        "\n".join(f"- {caption}" for caption in captions_window)
        if captions_window
        else "- None (start of patrol)"
    )
    return (
        "Ground-truth drone telemetry for this frame:\n"
        f"- clock_time: {telemetry.clock_time}\n"
        f"- timestamp_sec: {telemetry.timestamp_sec}\n"
        f"- zone: {telemetry.zone}\n"
        f"- altitude_m: {telemetry.altitude_m}\n"
        f"- dock_status: {telemetry.dock_status}\n"
        f"- coordinates: ({telemetry.lat}, {telemetry.lon})\n"
        f"- battery_pct: {telemetry.battery_pct}\n\n"
        "Last 3 event captions:\n"
        f"{history_block}\n\n"
        "Return strict JSON matching the VisionExtraction schema."
    )


def _is_transient_error(exc: Exception) -> bool:
    """Identify transient API or network exceptions eligible for retry."""
    if isinstance(exc, errors.APIError):
        status_code = getattr(exc, "code", None)
        return status_code is None or status_code in TRANSIENT_STATUS_CODES
    return isinstance(exc, (TimeoutError, ConnectionError, OSError))


def _build_mock_extraction(
    telemetry: TelemetryPacket,
    recent_captions: Sequence[str],
) -> VisionExtraction:
    """Return deterministic offline visual facts aligned with patrol timeline."""
    ts = telemetry.timestamp_sec
    if 8.0 <= ts <= 14.0 or 28.0 <= ts <= 34.0:
        return VisionExtraction(
            objects=[
                DetectedObject(
                    object_type="vehicle",
                    description="Blue pickup truck moving along the driveway",
                    confidence=0.93,
                )
            ],
            activity="Vehicle crossing driveway",
            caption=f"Blue pickup truck observed moving in {telemetry.zone} at {telemetry.clock_time}.",
            risk_signals=["after_hours_presence", "vehicle_movement"],
        )

    if 42.0 <= ts <= 55.0:
        return VisionExtraction(
            objects=[
                DetectedObject(
                    object_type="person",
                    description="Dark-clothed person standing near the main gate",
                    confidence=0.89,
                )
            ],
            activity="Person lingering near main gate",
            caption=f"Dark figure detected near the main gate ({telemetry.zone}) at {telemetry.clock_time}.",
            risk_signals=["after_hours_presence", "person_near_gate"],
        )

    prior_note = f" (following {len(list(recent_captions)[-3:])} prior observations)" if recent_captions else ""
    return VisionExtraction(
        objects=[],
        activity="Routine quiet yard patrol",
        caption=f"No suspicious activity in {telemetry.zone} at {telemetry.clock_time}{prior_note}.",
        risk_signals=[],
    )


class VisionAgent:
    """Perception-only Gemini VLM wrapper returning strict FrameAnalysis objects."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL,
        mock_mode: bool = False,
        env_path: Path | str | None = None,
        max_retries: int = 3,
        base_delay_sec: float = 1.0,
        client: Any | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative.")
        if base_delay_sec < 0.0:
            raise ValueError("base_delay_sec must be non-negative.")

        self.model_name = model_name
        self.mock_mode = mock_mode
        self.max_retries = max_retries
        self.base_delay_sec = base_delay_sec

        if mock_mode:
            self._client = None
            return

        if client is not None:
            self._client = client
            return

        resolved_env = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
        load_dotenv(dotenv_path=resolved_env)
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                f"GEMINI_API_KEY is missing. Set it in {resolved_env} or use mock_mode=True."
            )
        self._client = genai.Client(api_key=api_key)

    def _call_model_with_retry(
        self,
        jpeg_bytes: bytes,
        prompt: str,
    ) -> str:
        """Invoke Gemini with exponential backoff on transient API failures."""
        if self._client is None:
            raise RuntimeError("Gemini client is not initialized.")

        image_part = types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")
        config = types.GenerateContentConfig(
            system_instruction=PERCEPTION_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_json_schema=VisionExtraction.model_json_schema(),
        )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=[image_part, prompt],
                    config=config,
                )
                raw_text = getattr(response, "text", None)
                if not raw_text or not str(raw_text).strip():
                    raise ValueError("Gemini returned an empty response payload.")
                return str(raw_text)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt >= self.max_retries or not _is_transient_error(exc):
                    raise
                delay_sec = self.base_delay_sec * (2**attempt)
                if delay_sec > 0.0:
                    time.sleep(delay_sec + random.uniform(0.0, 0.5))

        assert last_exc is not None
        raise last_exc

    def analyze_frame(
        self,
        frame_id: str,
        jpeg_bytes: bytes,
        telemetry: TelemetryPacket,
        recent_captions: Sequence[str] | None = None,
    ) -> FrameAnalysis:
        """Extract visual facts from one JPEG frame and merge with ground-truth telemetry."""
        if not jpeg_bytes:
            raise ValueError("jpeg_bytes must not be empty.")

        captions_history = list(recent_captions)[-3:] if recent_captions else []
        prompt = _format_perception_prompt(telemetry, captions_history)

        if self.mock_mode:
            mock_json = _build_mock_extraction(telemetry, captions_history).model_dump_json()
            extraction = VisionExtraction.model_validate_json(mock_json)
        else:
            raw_json = self._call_model_with_retry(jpeg_bytes=jpeg_bytes, prompt=prompt)
            extraction = VisionExtraction.model_validate_json(raw_json)

        return FrameAnalysis(
            frame_id=frame_id,
            telemetry=telemetry,
            objects=extraction.objects,
            activity=extraction.activity,
            caption=extraction.caption,
            risk_signals=extraction.risk_signals,
        )

    def analyze_keyframe(
        self,
        keyframe: Keyframe,
        recent_captions: Sequence[str] | None = None,
    ) -> FrameAnalysis:
        """Analyze a Keyframe emitted by the OpenCV gatekeeper."""
        return self.analyze_frame(
            frame_id=keyframe.frame_id,
            jpeg_bytes=keyframe.jpeg_bytes,
            telemetry=keyframe.telemetry,
            recent_captions=recent_captions,
        )

    def analyze_keyframes(self, keyframes: Sequence[Keyframe]) -> list[FrameAnalysis]:
        """Analyze an ordered sequence of keyframes while tracking the last 3 captions."""
        analyses: list[FrameAnalysis] = []
        recent_captions: list[str] = []

        for keyframe in keyframes:
            analysis = self.analyze_keyframe(keyframe, recent_captions=recent_captions)
            analyses.append(analysis)
            recent_captions.append(analysis.caption)
            recent_captions = recent_captions[-3:]

        return analyses
