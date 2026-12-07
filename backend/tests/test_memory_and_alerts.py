"""Unit tests for EpisodicMemoryEngine and DeterministicAlertEngine."""

from __future__ import annotations

import pytest

from app.alert_engine import (
    ACTION_HOLD_AND_MONITOR,
    ACTION_LOITERING_SPOTLIGHT,
    ACTION_TRACK_PLATE,
    DeterministicAlertEngine,
    RULE_AFTER_HOURS_LOITERING,
    RULE_AFTER_HOURS_PERIMETER_PRESENCE,
    RULE_REPEAT_VEHICLE_ENTRY,
    is_after_hours,
)
from app.memory_engine import EpisodicMemoryEngine
from app.schemas import DetectedObject, FrameAnalysis, TelemetryPacket


def _make_frame(
    *,
    frame_id: str,
    timestamp_sec: float,
    clock_time: str,
    zone: str,
    objects: list[DetectedObject] | None = None,
) -> FrameAnalysis:
    return FrameAnalysis(
        frame_id=frame_id,
        telemetry=TelemetryPacket(
            timestamp_sec=timestamp_sec,
            clock_time=clock_time,
            lat=37.7749,
            lon=-122.4194,
            altitude_m=15.0,
            zone=zone,
            battery_pct=90.0,
            dock_status="IN_FLIGHT",
        ),
        objects=objects or [],
        activity="Patrol observation",
        caption=f"Observation at {zone} ({clock_time}).",
        risk_signals=[],
    )


def test_is_after_hours_midnight_wrap_around() -> None:
    assert is_after_hours("23:59:50") is True
    assert is_after_hours("00:00:15") is True
    assert is_after_hours("22:00:00") is True
    assert is_after_hours("04:59:59") is True
    assert is_after_hours("05:00:00") is False
    assert is_after_hours("12:00:00") is False
    assert is_after_hours("21:59:59") is False


def test_fuzzy_repeat_vehicle_detection_and_deduplication() -> None:
    memory = EpisodicMemoryEngine(revisit_gap_sec=8.0)
    alerts_engine = DeterministicAlertEngine()

    # Visit 1: two consecutive frames within <8s should count as 1 visit
    f1 = _make_frame(
        frame_id="frame_0008",
        timestamp_sec=8.0,
        clock_time="23:59:38",
        zone="GARAGE",
        objects=[
            DetectedObject(
                object_type="vehicle",
                description="blue Ford F150",
                confidence=0.94,
            )
        ],
    )
    snap1 = memory.ingest(f1)
    assert len(snap1.entities) == 1
    assert next(iter(snap1.entities.values())).visit_count == 1
    assert snap1.security_logs[-1] == "Blue Ford F150 spotted at GARAGE, 23:59:38."
    assert alerts_engine.evaluate(f1, snap1) == []

    f2 = _make_frame(
        frame_id="frame_0010",
        timestamp_sec=10.0,
        clock_time="23:59:40",
        zone="DRIVEWAY",
        objects=[
            DetectedObject(
                object_type="vehicle",
                description="blue truck",
                confidence=0.91,
            )
        ],
    )
    snap2 = memory.ingest(f2)
    assert len(snap2.entities) == 1
    assert next(iter(snap2.entities.values())).visit_count == 1
    assert alerts_engine.evaluate(f2, snap2) == []

    # Visit 2: 15s later with variant phrasing -> visit_count == 2 -> WARNING once
    f3 = _make_frame(
        frame_id="frame_0025",
        timestamp_sec=25.0,
        clock_time="23:59:55",
        zone="DRIVEWAY",
        objects=[
            DetectedObject(
                object_type="vehicle",
                description="blue pickup truck",
                confidence=0.92,
            )
        ],
    )
    snap3 = memory.ingest(f3)
    assert len(snap3.entities) == 1
    entity = next(iter(snap3.entities.values()))
    assert entity.visit_count == 2
    assert "blue Ford F150" in entity.aliases
    assert "blue pickup truck" in entity.aliases

    alerts3 = alerts_engine.evaluate(f3, snap3)
    assert len(alerts3) == 1
    assert alerts3[0].severity == "WARNING"
    assert alerts3[0].rule_triggered == RULE_REPEAT_VEHICLE_ENTRY
    assert alerts3[0].recommended_drone_action == ACTION_TRACK_PLATE
    assert "blue Ford F150" in alerts3[0].message

    # Subsequent frame during the same second visit must NOT spam duplicate WARNING
    f4 = _make_frame(
        frame_id="frame_0026",
        timestamp_sec=26.0,
        clock_time="23:59:56",
        zone="GARAGE",
        objects=[
            DetectedObject(
                object_type="vehicle",
                description="blue pickup truck",
                confidence=0.90,
            )
        ],
    )
    snap4 = memory.ingest(f4)
    assert alerts_engine.evaluate(f4, snap4) == []


def test_loitering_escalation_across_midnight_and_dwell_reset() -> None:
    memory = EpisodicMemoryEngine(dwell_reset_gap_sec=20.0)
    alerts_engine = DeterministicAlertEngine(loitering_threshold_sec=10.0)

    person_obj = DetectedObject(
        object_type="person",
        description="dark figure near gate",
        confidence=0.89,
    )

    # First seen at 23:59:55 (t=25.0) -> Rule 3 WARNING
    f1 = _make_frame(
        frame_id="frame_0025",
        timestamp_sec=25.0,
        clock_time="23:59:55",
        zone="MAIN_GATE",
        objects=[person_obj],
    )
    snap1 = memory.ingest(f1)
    assert snap1.zone_dwells["MAIN_GATE"].dwell_time_sec == pytest.approx(0.0)
    alerts1 = alerts_engine.evaluate(f1, snap1)
    assert len(alerts1) == 1
    assert alerts1[0].severity == "WARNING"
    assert alerts1[0].rule_triggered == RULE_AFTER_HOURS_PERIMETER_PRESENCE
    assert alerts1[0].recommended_drone_action == ACTION_HOLD_AND_MONITOR

    # Still below threshold at 00:00:02 (t=32.0, dwell=7s) -> deduplicated (no spam)
    f2 = _make_frame(
        frame_id="frame_0032",
        timestamp_sec=32.0,
        clock_time="00:00:02",
        zone="MAIN_GATE",
        objects=[person_obj],
    )
    snap2 = memory.ingest(f2)
    assert snap2.zone_dwells["MAIN_GATE"].dwell_time_sec == pytest.approx(7.0)
    assert alerts_engine.evaluate(f2, snap2) == []

    # Crosses 10s loitering threshold at 00:00:12 (t=42.0, dwell=17s) -> Rule 1 CRITICAL
    f3 = _make_frame(
        frame_id="frame_0042",
        timestamp_sec=42.0,
        clock_time="00:00:12",
        zone="MAIN_GATE",
        objects=[person_obj],
    )
    snap3 = memory.ingest(f3)
    assert snap3.zone_dwells["MAIN_GATE"].dwell_time_sec == pytest.approx(17.0)
    alerts3 = alerts_engine.evaluate(f3, snap3)
    assert len(alerts3) == 1
    assert alerts3[0].severity == "CRITICAL"
    assert alerts3[0].rule_triggered == RULE_AFTER_HOURS_LOITERING
    assert alerts3[0].recommended_drone_action == ACTION_LOITERING_SPOTLIGHT

    # Continuing loitering at t=45.0 -> deduplicated CRITICAL
    f4 = _make_frame(
        frame_id="frame_0045",
        timestamp_sec=45.0,
        clock_time="00:00:15",
        zone="MAIN_GATE",
        objects=[person_obj],
    )
    snap4 = memory.ingest(f4)
    assert alerts_engine.evaluate(f4, snap4) == []

    # Empty frame in MAIN_GATE resets dwell_time_sec
    f5 = _make_frame(
        frame_id="frame_0048",
        timestamp_sec=48.0,
        clock_time="00:00:18",
        zone="MAIN_GATE",
        objects=[],
    )
    snap5 = memory.ingest(f5)
    assert snap5.zone_dwells["MAIN_GATE"].person_present is False
    assert snap5.zone_dwells["MAIN_GATE"].dwell_time_sec == pytest.approx(0.0)
    assert alerts_engine.evaluate(f5, snap5) == []


def test_restricted_perimeter_rule3_and_gap_reset() -> None:
    memory = EpisodicMemoryEngine(dwell_reset_gap_sec=20.0)
    alerts_engine = DeterministicAlertEngine(loitering_threshold_sec=10.0)

    person_obj = DetectedObject(
        object_type="person",
        description="person by perimeter fence",
        confidence=0.87,
    )

    f1 = _make_frame(
        frame_id="frame_0001",
        timestamp_sec=1.0,
        clock_time="23:10:00",
        zone="RESTRICTED_PERIMETER",
        objects=[person_obj],
    )
    snap1 = memory.ingest(f1)
    alerts1 = alerts_engine.evaluate(f1, snap1)
    assert len(alerts1) == 1
    assert alerts1[0].severity == "WARNING"
    assert alerts1[0].rule_triggered == RULE_AFTER_HOURS_PERIMETER_PRESENCE

    # Gap > 20s in the same zone starts a fresh dwell episode (does not escalate to CRITICAL)
    f2 = _make_frame(
        frame_id="frame_0025",
        timestamp_sec=25.0,
        clock_time="23:10:24",
        zone="RESTRICTED_PERIMETER",
        objects=[person_obj],
    )
    snap2 = memory.ingest(f2)
    assert snap2.zone_dwells["RESTRICTED_PERIMETER"].dwell_time_sec == pytest.approx(0.0)
    assert snap2.zone_dwells["RESTRICTED_PERIMETER"].visit_episode == 2


def test_benign_daytime_delivery_logs_without_alerts() -> None:
    memory = EpisodicMemoryEngine()
    alerts_engine = DeterministicAlertEngine()

    f1 = _make_frame(
        frame_id="frame_0100",
        timestamp_sec=100.0,
        clock_time="12:00:00",
        zone="DRIVEWAY",
        objects=[
            DetectedObject(
                object_type="vehicle",
                description="white delivery van",
                confidence=0.95,
            )
        ],
    )
    snap = memory.ingest(f1)
    alerts = alerts_engine.evaluate(f1, snap)

    assert snap.security_logs == ["White delivery van spotted at DRIVEWAY, 12:00:00."]
    assert len(snap.entities) == 1
    assert alerts == []
