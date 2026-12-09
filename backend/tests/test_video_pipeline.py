"""Unit tests for OpenCV keyframe gatekeeper, demo video, and VisionAgent."""

from __future__ import annotations

from types import SimpleNamespace

from google.genai import errors
import numpy as np
import pytest
from pydantic import ValidationError

from app.schemas import FrameAnalysis
from app.video_pipeline import _resize_if_oversized, extract_keyframes
from app.vision_agent import VisionAgent, VisionExtraction
from data.create_demo_video import DEFAULT_VIDEO_PATH, create_demo_video
from data.sample_telemetry import generate_sample_telemetry


@pytest.fixture(scope="module")
def demo_video_path():
    if not DEFAULT_VIDEO_PATH.exists():
        create_demo_video(DEFAULT_VIDEO_PATH)
    return DEFAULT_VIDEO_PATH


def test_gated_pipeline_reduces_frames_and_captures_event_windows(demo_video_path) -> None:
    telemetry = generate_sample_telemetry(duration_sec=60)
    result = extract_keyframes(demo_video_path, telemetry)

    assert result.metrics.total_frames_sampled == 60
    assert result.metrics.keyframes_sent == len(result.keyframes)
    assert result.metrics.keyframes_sent + result.metrics.frames_skipped == 60
    assert result.metrics.reduction_pct >= 40.0

    timestamps = [kf.timestamp_sec for kf in result.keyframes]
    assert timestamps[0] == 0.0

    # Heartbeat invariant: never go more than 15s without a kept frame
    for prev_t, next_t in zip(timestamps, timestamps[1:]):
        assert next_t - prev_t <= 15.0

    # Event windows must be represented in kept keyframes
    assert any(8.0 <= ts <= 14.0 for ts in timestamps), "Missed first truck crossing (8-14s)"
    assert any(28.0 <= ts <= 34.0 for ts in timestamps), "Missed second truck crossing (28-34s)"
    assert any(42.0 <= ts <= 55.0 for ts in timestamps), "Missed gate figure window (42-55s)"

    # Every keyframe has valid JPEG bytes and aligned telemetry
    for kf in result.keyframes:
        assert kf.jpeg_bytes.startswith(b"\xff\xd8")
        assert kf.telemetry.timestamp_sec == kf.timestamp_sec


def test_bypass_gatekeeper_keeps_all_60_frames(demo_video_path) -> None:
    telemetry = generate_sample_telemetry(duration_sec=60)
    result = extract_keyframes(demo_video_path, telemetry, bypass_gatekeeper=True)

    assert result.metrics.total_frames_sampled == 60
    assert result.metrics.keyframes_sent == 60
    assert result.metrics.frames_skipped == 0
    assert result.metrics.reduction_pct == 0.0
    assert len(result.keyframes) == 60

    # Verify max_keyframes cap and 4K frame downscaling
    gated = extract_keyframes(demo_video_path, telemetry)
    capped = extract_keyframes(demo_video_path, telemetry, max_keyframes=6)
    assert len(capped.keyframes) == 6
    assert capped.keyframes[0].timestamp_sec == gated.keyframes[0].timestamp_sec
    assert capped.keyframes[-1].timestamp_sec == gated.keyframes[-1].timestamp_sec
    assert capped.metrics.total_frames_sampled == 60
    assert capped.metrics.keyframes_sent == 6

    uhd_frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    resized = _resize_if_oversized(uhd_frame, max_width=960)
    assert resized.shape == (540, 960, 3)


def test_vision_agent_mock_mode_returns_strict_frame_analyses(demo_video_path) -> None:
    telemetry = generate_sample_telemetry(duration_sec=60)
    gated = extract_keyframes(demo_video_path, telemetry)

    agent = VisionAgent(mock_mode=True)
    analyses = agent.analyze_keyframes(gated.keyframes)

    assert len(analyses) == len(gated.keyframes)
    for kf, analysis in zip(gated.keyframes, analyses):
        assert isinstance(analysis, FrameAnalysis)
        assert analysis.frame_id == kf.frame_id
        assert analysis.telemetry == kf.telemetry

    truck_frames = [a for a in analyses if 8.0 <= a.telemetry.timestamp_sec <= 14.0]
    assert truck_frames
    assert any(
        any(obj.object_type == "vehicle" for obj in frame.objects)
        for frame in truck_frames
    )

    gate_frames = [a for a in analyses if 42.0 <= a.telemetry.timestamp_sec <= 55.0]
    assert gate_frames
    assert any(
        any(obj.object_type == "person" for obj in frame.objects)
        for frame in gate_frames
    )


def test_vision_extraction_strict_schema_and_retry_behavior() -> None:
    with pytest.raises(ValidationError):
        VisionExtraction.model_validate_json(
            '{"objects": [], "activity": "Idle", "caption": "Quiet yard", "risk_signals": [], "extra": 1}'
        )

    class _FlakyModels:
        def __init__(self) -> None:
            self.calls = 0
            self.last_config = None

        def generate_content(self, *, model, contents, config):
            self.calls += 1
            self.last_config = config
            if self.calls == 1:
                raise errors.APIError(429, {"error": {"message": "Rate limited"}})
            return SimpleNamespace(
                text='{"objects": [], "activity": "Quiet yard", "caption": "No activity.", "risk_signals": []}'
            )

    fake_models = _FlakyModels()
    fake_client = SimpleNamespace(models=fake_models)
    telemetry = generate_sample_telemetry(duration_sec=60)[0]

    agent = VisionAgent(client=fake_client, max_retries=2, base_delay_sec=0.0)
    analysis = agent.analyze_frame(
        frame_id="frame_0000",
        jpeg_bytes=b"\xff\xd8\xff\xd9",
        telemetry=telemetry,
        recent_captions=["Caption 1", "Caption 2", "Caption 3", "Caption 4"],
    )

    assert fake_models.calls == 2
    assert fake_models.last_config.response_mime_type == "application/json"
    assert fake_models.last_config.response_json_schema == VisionExtraction.model_json_schema()
    assert analysis.frame_id == "frame_0000"
    assert analysis.telemetry == telemetry
