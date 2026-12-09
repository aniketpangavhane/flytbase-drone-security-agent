"""OpenCV 1-FPS sampling and motion-gated keyframe extraction pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from pydantic import Field

from app.schemas import StrictSchema, TelemetryPacket


class Keyframe(StrictSchema):
    """Single motion-gated or heartbeat keyframe aligned with telemetry."""

    frame_id: str = Field(min_length=1)
    timestamp_sec: float = Field(ge=0.0)
    jpeg_bytes: bytes = Field(min_length=1)
    motion_score: float = Field(ge=0.0, le=1.0)
    telemetry: TelemetryPacket


class PipelineMetrics(StrictSchema):
    """Summary metrics comparing sampled frames vs. keyframes kept."""

    total_frames_sampled: int = Field(ge=0)
    keyframes_sent: int = Field(ge=0)
    frames_skipped: int = Field(ge=0)
    reduction_pct: float = Field(ge=0.0, le=100.0)


class VideoPipelineResult(StrictSchema):
    """Output of the video sampling and keyframe gatekeeper pipeline."""

    keyframes: list[Keyframe] = Field(default_factory=list)
    metrics: PipelineMetrics


def _resize_if_oversized(frame_bgr: np.ndarray, max_width: int = 960) -> np.ndarray:
    """Downscale frames wider than max_width while preserving aspect ratio."""
    if max_width <= 0:
        return frame_bgr
    height, width = frame_bgr.shape[:2]
    if width <= max_width:
        return frame_bgr
    scale = max_width / float(width)
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(frame_bgr, (max_width, new_height), interpolation=cv2.INTER_AREA)


def _downsample_keyframes(
    keyframes: Sequence[Keyframe],
    max_keyframes: int,
) -> list[Keyframe]:
    """Select up to max_keyframes evenly spaced frames, preserving first and last."""
    if len(keyframes) <= max_keyframes:
        return list(keyframes)
    if max_keyframes == 1:
        return [keyframes[0]]
    indices = sorted(
        {
            int(round(i * (len(keyframes) - 1) / float(max_keyframes - 1)))
            for i in range(max_keyframes)
        }
    )
    return [keyframes[idx] for idx in indices]


def _prepare_gray_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR frame to blurred grayscale for noise-tolerant diffing."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (21, 21), 0)


def _compute_motion_score(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    pixel_diff_threshold: int = 25,
) -> float:
    """Return fraction of pixels whose absdiff exceeds the binary threshold."""
    diff = cv2.absdiff(prev_gray, curr_gray)
    _, binary = cv2.threshold(diff, pixel_diff_threshold, 255, cv2.THRESH_BINARY)
    changed_pixels = int(np.count_nonzero(binary))
    total_pixels = binary.shape[0] * binary.shape[1]
    if total_pixels <= 0:
        return 0.0
    return changed_pixels / float(total_pixels)


def _match_telemetry(
    timestamp_sec: float,
    telemetry_packets: Sequence[TelemetryPacket],
    max_delta_sec: float = 0.5,
) -> TelemetryPacket:
    """Find the TelemetryPacket aligned with timestamp_sec."""
    if not telemetry_packets:
        raise ValueError("telemetry_packets must not be empty.")

    nearest = min(
        telemetry_packets,
        key=lambda pkt: abs(pkt.timestamp_sec - timestamp_sec),
    )
    if abs(nearest.timestamp_sec - timestamp_sec) > max_delta_sec:
        raise ValueError(
            f"No telemetry packet within {max_delta_sec}s of timestamp {timestamp_sec}."
        )
    return nearest


def _encode_jpeg(frame_bgr: np.ndarray, quality: int = 85) -> bytes:
    """Encode an OpenCV BGR image into JPEG bytes."""
    ok, encoded = cv2.imencode(
        ".jpg",
        frame_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality],
    )
    if not ok:
        raise RuntimeError("Failed to encode video frame as JPEG.")
    return encoded.tobytes()


def extract_keyframes(
    video_path: Path | str,
    telemetry_packets: Sequence[TelemetryPacket],
    *,
    motion_threshold: float = 0.012,
    heartbeat_interval_sec: float = 15.0,
    bypass_gatekeeper: bool = False,
    pixel_diff_threshold: int = 25,
    jpeg_quality: int = 85,
    max_frame_width: int = 960,
    max_keyframes: int | None = None,
) -> VideoPipelineResult:
    """Sample a video at 1 FPS, align telemetry, and filter via motion gatekeeper."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if motion_threshold < 0.0 or motion_threshold > 1.0:
        raise ValueError("motion_threshold must be between 0.0 and 1.0.")
    if heartbeat_interval_sec <= 0.0:
        raise ValueError("heartbeat_interval_sec must be positive.")
    if max_keyframes is not None and max_keyframes < 1:
        raise ValueError("max_keyframes must be at least 1.")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {path}")

    keyframes: list[Keyframe] = []
    total_frames_sampled = 0
    prev_sampled_gray: np.ndarray | None = None
    last_kept_timestamp_sec: float | None = None

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0.0:
            raise RuntimeError(f"Invalid FPS reported for {path}: {fps}")

        frame_idx = 0
        next_sample_sec = 0
        next_sample_frame_idx = 0

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_idx == next_sample_frame_idx:
                timestamp_sec = float(next_sample_sec)
                telemetry = _match_telemetry(timestamp_sec, telemetry_packets)
                resized_bgr = _resize_if_oversized(frame_bgr, max_width=max_frame_width)
                curr_gray = _prepare_gray_frame(resized_bgr)

                if prev_sampled_gray is None:
                    motion_score = 0.0
                    keep_frame = True
                else:
                    motion_score = _compute_motion_score(
                        prev_sampled_gray,
                        curr_gray,
                        pixel_diff_threshold=pixel_diff_threshold,
                    )
                    is_motion = motion_score >= motion_threshold
                    is_heartbeat = (
                        last_kept_timestamp_sec is None
                        or (timestamp_sec - last_kept_timestamp_sec) >= heartbeat_interval_sec
                    )
                    keep_frame = bypass_gatekeeper or is_motion or is_heartbeat

                if keep_frame:
                    keyframes.append(
                        Keyframe(
                            frame_id=f"frame_{next_sample_sec:04d}",
                            timestamp_sec=timestamp_sec,
                            jpeg_bytes=_encode_jpeg(resized_bgr, quality=jpeg_quality),
                            motion_score=round(motion_score, 6),
                            telemetry=telemetry,
                        )
                    )
                    last_kept_timestamp_sec = timestamp_sec

                prev_sampled_gray = curr_gray
                total_frames_sampled += 1
                next_sample_sec += 1
                next_sample_frame_idx = int(round(next_sample_sec * fps))

            frame_idx += 1
    finally:
        cap.release()

    if max_keyframes is not None and not bypass_gatekeeper:
        keyframes = _downsample_keyframes(keyframes, max_keyframes)

    keyframes_sent = len(keyframes)
    frames_skipped = total_frames_sampled - keyframes_sent
    reduction_pct = (
        round((frames_skipped / float(total_frames_sampled)) * 100.0, 2)
        if total_frames_sampled > 0
        else 0.0
    )

    return VideoPipelineResult(
        keyframes=keyframes,
        metrics=PipelineMetrics(
            total_frames_sampled=total_frames_sampled,
            keyframes_sent=keyframes_sent,
            frames_skipped=frames_skipped,
            reduction_pct=reduction_pct,
        ),
    )
