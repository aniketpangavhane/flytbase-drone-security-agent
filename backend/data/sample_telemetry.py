"""Simulated 60-second drone patrol telemetry crossing midnight."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from typing import Final

from app.schemas import TelemetryPacket

ZONE_SEGMENTS: Final[tuple[tuple[str, tuple[float, float], tuple[float, float]], ...]] = (
    ("MAIN_GATE", (37.77490, -122.41940), (37.77505, -122.41915)),
    ("DRIVEWAY", (37.77508, -122.41910), (37.77532, -122.41875)),
    ("GARAGE", (37.77535, -122.41870), (37.77552, -122.41845)),
)


def _interpolate(start: float, end: float, fraction: float) -> float:
    return start + (end - start) * fraction


def _zone_and_position(second: int, total_seconds: int) -> tuple[str, float, float]:
    segment_len = total_seconds / len(ZONE_SEGMENTS)
    zone_index = min(int(second // segment_len), len(ZONE_SEGMENTS) - 1)
    zone, start_coords, end_coords = ZONE_SEGMENTS[zone_index]

    local_offset = second - zone_index * segment_len
    local_fraction = min(max(local_offset / max(segment_len - 1, 1), 0.0), 1.0)
    lat = round(_interpolate(start_coords[0], end_coords[0], local_fraction), 6)
    lon = round(_interpolate(start_coords[1], end_coords[1], local_fraction), 6)
    return zone, lat, lon


def _altitude_and_dock_status(second: int, total_seconds: int) -> tuple[float, str]:
    if second == 0:
        return 3.5, "TAKING_OFF"
    if second == 1:
        return 9.0, "TAKING_OFF"
    if second >= total_seconds - 2:
        return round(12.0 - (second - (total_seconds - 2)) * 2.0, 2), "RETURNING"
    cruise_offset = ((second % 10) - 5) * 0.3
    return round(16.5 + cruise_offset, 2), "IN_FLIGHT"


def generate_sample_telemetry(
    duration_sec: int = 60,
    start_clock_time: str = "23:59:30",
) -> list[TelemetryPacket]:
    """Generate validated 1 Hz simulated patrol telemetry packets."""
    if duration_sec < len(ZONE_SEGMENTS):
        raise ValueError("duration_sec must cover all patrol zones.")

    start_dt = datetime.strptime(start_clock_time, "%H:%M:%S")
    packets: list[TelemetryPacket] = []

    for second in range(duration_sec):
        clock_time = (start_dt + timedelta(seconds=second)).strftime("%H:%M:%S")
        zone, lat, lon = _zone_and_position(second, duration_sec)
        altitude_m, dock_status = _altitude_and_dock_status(second, duration_sec)
        battery_pct = round(max(0.0, 94.0 - second * 0.06), 2)

        packets.append(
            TelemetryPacket(
                timestamp_sec=float(second),
                clock_time=clock_time,
                lat=lat,
                lon=lon,
                altitude_m=altitude_m,
                zone=zone,
                battery_pct=battery_pct,
                dock_status=dock_status,
            )
        )

    return packets


def generate_sample_telemetry_json(
    duration_sec: int = 60,
    start_clock_time: str = "23:59:30",
    indent: int = 2,
) -> str:
    """Serialize simulated patrol telemetry packets to JSON."""
    packets = generate_sample_telemetry(
        duration_sec=duration_sec,
        start_clock_time=start_clock_time,
    )
    return json.dumps([packet.model_dump() for packet in packets], indent=indent)


if __name__ == "__main__":
    print(generate_sample_telemetry_json())
