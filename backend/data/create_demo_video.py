"""Generate a 60-second synthetic patrol test video synced with midnight telemetry."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import cv2
import numpy as np

DEFAULT_VIDEO_PATH: Final[Path] = Path(__file__).resolve().parent / "demo_patrol.mp4"
FRAME_WIDTH: Final[int] = 640
FRAME_HEIGHT: Final[int] = 360
VIDEO_FPS: Final[int] = 10
DURATION_SEC: Final[int] = 60


def _draw_static_yard(width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT) -> np.ndarray:
    """Render a clean, static yard background so idle frames stay below motion threshold."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    # Night sky and horizon
    frame[:120, :] = (42, 32, 26)
    # Grassy yard
    frame[120:215, :] = (55, 82, 48)
    # Concrete walkway / gate apron
    frame[215:245, :] = (135, 138, 140)
    # Asphalt driveway spanning across the lower yard
    frame[245:335, :] = (78, 78, 82)
    # Lower curb
    frame[335:, :] = (95, 100, 102)

    # Perimeter fence across background
    cv2.rectangle(frame, (0, 108), (width, 126), (90, 95, 100), thickness=-1)
    for x in range(16, width, 32):
        cv2.line(frame, (x, 104), (x, 130), (115, 120, 125), thickness=2)

    # Main Gate structure (left-center, near walkway)
    cv2.rectangle(frame, (65, 92), (82, 222), (165, 168, 172), thickness=-1)
    cv2.rectangle(frame, (170, 92), (187, 222), (165, 168, 172), thickness=-1)
    cv2.rectangle(frame, (82, 118), (170, 212), (120, 124, 130), thickness=3)
    for gx in range(94, 168, 12):
        cv2.line(frame, (gx, 118), (gx, 212), (120, 124, 130), thickness=2)

    # Garage / structure on the right
    cv2.rectangle(frame, (470, 82), (615, 220), (115, 120, 128), thickness=-1)
    cv2.rectangle(frame, (492, 126), (594, 220), (145, 148, 152), thickness=-1)
    cv2.line(frame, (492, 156), (594, 156), (110, 112, 116), thickness=2)
    cv2.line(frame, (492, 188), (594, 188), (110, 112, 116), thickness=2)

    # Subtle driveway lane dashes
    for dx in range(20, width - 20, 60):
        cv2.rectangle(frame, (dx, 288), (dx + 28, 292), (150, 150, 140), thickness=-1)

    return frame


def _draw_blue_truck(frame: np.ndarray, x_left: int, y_bottom: int = 318) -> None:
    """Draw a distinct blue pickup truck at the given horizontal position."""
    # Truck bed & lower body (BGR: vivid blue)
    cv2.rectangle(frame, (x_left, y_bottom - 44), (x_left + 124, y_bottom - 10), (215, 95, 25), -1)
    # Cab roof
    cv2.rectangle(frame, (x_left + 70, y_bottom - 68), (x_left + 114, y_bottom - 44), (200, 85, 20), -1)
    # Windshield / side window
    cv2.rectangle(frame, (x_left + 78, y_bottom - 63), (x_left + 108, y_bottom - 47), (225, 220, 195), -1)
    # Headlight
    cv2.rectangle(frame, (x_left + 120, y_bottom - 36), (x_left + 126, y_bottom - 26), (180, 245, 255), -1)
    # Wheels
    cv2.circle(frame, (x_left + 26, y_bottom - 10), 13, (22, 22, 24), -1)
    cv2.circle(frame, (x_left + 98, y_bottom - 10), 13, (22, 22, 24), -1)
    cv2.circle(frame, (x_left + 26, y_bottom - 10), 5, (150, 150, 155), -1)
    cv2.circle(frame, (x_left + 98, y_bottom - 10), 5, (150, 150, 155), -1)


def _draw_dark_figure(frame: np.ndarray, x_center: int, y_feet: int = 244) -> None:
    """Draw a dark human silhouette near the main gate."""
    coat_color = (22, 22, 28)
    head_color = (34, 34, 42)
    # Legs
    cv2.rectangle(frame, (x_center - 15, y_feet - 42), (x_center - 3, y_feet), coat_color, -1)
    cv2.rectangle(frame, (x_center + 3, y_feet - 42), (x_center + 15, y_feet), coat_color, -1)
    # Torso
    cv2.rectangle(frame, (x_center - 20, y_feet - 94), (x_center + 20, y_feet - 40), coat_color, -1)
    # Head
    cv2.circle(frame, (x_center, y_feet - 110), 14, head_color, -1)


def _render_frame(base_yard: np.ndarray, time_sec: float) -> np.ndarray:
    """Overlay scheduled patrol events onto a copy of the static yard."""
    frame = base_yard.copy()

    # Event 1: Moving blue truck crossing driveway (t = 8..14s)
    if 8.0 <= time_sec <= 14.0:
        progress = (time_sec - 8.0) / 6.0
        x_pos = int(-130 + progress * (FRAME_WIDTH + 140))
        _draw_blue_truck(frame, x_pos)

    # Event 2: Moving blue truck crossing a second time (t = 28..34s)
    if 28.0 <= time_sec <= 34.0:
        progress = (time_sec - 28.0) / 6.0
        x_pos = int(-130 + progress * (FRAME_WIDTH + 140))
        _draw_blue_truck(frame, x_pos)

    # Event 3: Dark figure appearing and pausing near the main gate (t = 42..55s)
    if 42.0 <= time_sec <= 55.0:
        if time_sec < 44.0:
            # Approaches gate from left
            progress = (time_sec - 42.0) / 2.0
            x_center = int(20 + progress * 105)
        elif time_sec <= 53.0:
            # Pauses near the main gate (x=125)
            x_center = 125
        else:
            # Steps back out toward left edge
            progress = (time_sec - 53.0) / 2.0
            x_center = int(125 - progress * 90)
        _draw_dark_figure(frame, x_center)

    return frame


def create_demo_video(
    output_path: Path | str = DEFAULT_VIDEO_PATH,
    duration_sec: int = DURATION_SEC,
    fps: int = VIDEO_FPS,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
) -> Path:
    """Write the synthetic 60s patrol MP4 using the mp4v codec."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(target), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {target}")

    base_yard = _draw_static_yard(width=width, height=height)
    total_frames = duration_sec * fps

    try:
        for frame_idx in range(total_frames):
            time_sec = frame_idx / float(fps)
            frame = _render_frame(base_yard, time_sec)
            writer.write(frame)
    finally:
        writer.release()

    return target


if __name__ == "__main__":
    written_path = create_demo_video()
    print(f"Created synthetic patrol video: {written_path}")
