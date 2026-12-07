"""Unit tests for Pydantic v2 data contracts and simulated telemetry."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from app.schemas import DetectedObject, FrameAnalysis, SecurityAlert, TelemetryPacket
from data.sample_telemetry import generate_sample_telemetry, generate_sample_telemetry_json


def _sample_packet() -> TelemetryPacket:
    return TelemetryPacket(
        timestamp_sec=0.0,
        clock_time="23:59:30",
        lat=37.7749,
        lon=-122.4194,
        altitude_m=15.0,
        zone="MAIN_GATE",
        battery_pct=94.0,
        dock_status="IN_FLIGHT",
    )


def test_telemetry_packet_valid_and_strict() -> None:
    packet = _sample_packet()
    assert packet.clock_time == "23:59:30"
    assert packet.zone == "MAIN_GATE"

    with pytest.raises(ValidationError):
        TelemetryPacket(**{**packet.model_dump(), "unexpected": 123})

    with pytest.raises(ValidationError):
        TelemetryPacket(**{**packet.model_dump(), "clock_time": "24:00:00"})

    with pytest.raises(ValidationError):
        TelemetryPacket(**{**packet.model_dump(), "battery_pct": 105.0})

    with pytest.raises(ValidationError):
        TelemetryPacket(**{**packet.model_dump(), "battery_pct": "94.0"})


def test_detected_object_validation() -> None:
    obj = DetectedObject(
        object_type="person",
        description="Person walking near perimeter fence",
        confidence=0.92,
    )
    assert obj.confidence == pytest.approx(0.92)

    with pytest.raises(ValidationError):
        DetectedObject(object_type="person", description="Bad confidence", confidence=1.2)

    with pytest.raises(ValidationError):
        DetectedObject(object_type="person", description="Extra", confidence=0.5, label="x")


def test_frame_analysis_validation() -> None:
    telemetry = _sample_packet()
    obj = DetectedObject(
        object_type="vehicle",
        description="Dark sedan idling near main gate",
        confidence=0.88,
    )
    frame = FrameAnalysis(
        frame_id="frame_0001",
        telemetry=telemetry,
        objects=[obj],
        activity="Vehicle idling near closed entry gate",
        caption="A dark sedan is stationary outside the main gate at 23:59:30.",
        risk_signals=["after_hours_presence"],
    )
    assert frame.telemetry.zone == "MAIN_GATE"
    assert len(frame.objects) == 1

    with pytest.raises(ValidationError):
        FrameAnalysis(
            frame_id="frame_0002",
            telemetry=telemetry,
            activity="Patrol",
            caption="Clear view",
            extra_field="nope",
        )


def test_security_alert_severity_and_strictness() -> None:
    for severity in ("INFO", "WARNING", "CRITICAL"):
        alert = SecurityAlert(
            alert_id="alert_001",
            timestamp="00:00:05",
            zone="DRIVEWAY",
            severity=severity,
            rule_triggered="AFTER_HOURS_PERSON",
            message="Person detected in driveway after midnight.",
            recommended_drone_action="HOVER_AND_TRACK",
            related_frame_ids=["frame_0035"],
        )
        assert alert.severity == severity

    with pytest.raises(ValidationError):
        SecurityAlert(
            alert_id="alert_002",
            timestamp="00:00:05",
            zone="DRIVEWAY",
            severity="HIGH",
            rule_triggered="AFTER_HOURS_PERSON",
            message="Invalid severity",
            recommended_drone_action="HOVER_AND_TRACK",
            related_frame_ids=[],
        )


def test_sample_telemetry_crosses_midnight_and_covers_zones() -> None:
    packets = generate_sample_telemetry()
    assert len(packets) == 60
    assert packets[0].timestamp_sec == 0.0
    assert packets[-1].timestamp_sec == 59.0
    assert packets[0].clock_time == "23:59:30"
    assert packets[29].clock_time == "23:59:59"
    assert packets[30].clock_time == "00:00:00"
    assert packets[-1].clock_time == "00:00:29"

    zones = {packet.zone for packet in packets}
    assert zones == {"MAIN_GATE", "DRIVEWAY", "GARAGE"}

    batteries = [packet.battery_pct for packet in packets]
    assert all(b1 >= b2 for b1, b2 in zip(batteries, batteries[1:]))


def test_sample_telemetry_json_roundtrip() -> None:
    raw_json = generate_sample_telemetry_json()
    payload = json.loads(raw_json)
    assert isinstance(payload, list)
    assert len(payload) == 60

    validated = [TelemetryPacket.model_validate(item) for item in payload]
    assert validated[0].clock_time == "23:59:30"
    assert validated[30].clock_time == "00:00:00"
