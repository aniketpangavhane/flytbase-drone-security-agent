"""Deterministic Python rule engine for drone security alerts (zero LLM calls)."""

from __future__ import annotations

import re
from typing import Final

from app.memory_engine import MemorySnapshot
from app.schemas import CLOCK_TIME_PATTERN, FrameAnalysis, SecurityAlert

DEFAULT_SENSITIVE_ZONES: Final[frozenset[str]] = frozenset(
    {"MAIN_GATE", "RESTRICTED_PERIMETER"}
)

RULE_AFTER_HOURS_LOITERING: Final[str] = "AFTER_HOURS_LOITERING"
RULE_REPEAT_VEHICLE_ENTRY: Final[str] = "REPEAT_VEHICLE_ENTRY"
RULE_AFTER_HOURS_PERIMETER_PRESENCE: Final[str] = "AFTER_HOURS_PERIMETER_PRESENCE"

ACTION_LOITERING_SPOTLIGHT: Final[str] = "HOLD_HOVER_ZOOM_AND_ACTIVATE_SPOTLIGHT"
ACTION_TRACK_PLATE: Final[str] = "TRACK_AND_CAPTURE_LICENSE_PLATE"
ACTION_HOLD_AND_MONITOR: Final[str] = "HOLD_POSITION_AND_MONITOR"


def _clock_time_to_seconds(clock_time: str) -> int:
    """Convert HH:MM:SS string into seconds since midnight."""
    if not re.fullmatch(CLOCK_TIME_PATTERN, clock_time):
        raise ValueError(f"Invalid HH:MM:SS clock_time: {clock_time!r}")
    hours_s, minutes_s, seconds_s = clock_time.split(":")
    return int(hours_s) * 3600 + int(minutes_s) * 60 + int(seconds_s)


def is_after_hours(
    clock_time: str,
    start: str = "22:00:00",
    end: str = "05:00:00",
) -> bool:
    """Return True if clock_time falls within [start, end), supporting midnight wrap."""
    current_sec = _clock_time_to_seconds(clock_time)
    start_sec = _clock_time_to_seconds(start)
    end_sec = _clock_time_to_seconds(end)

    if start_sec <= end_sec:
        return start_sec <= current_sec < end_sec
    return current_sec >= start_sec or current_sec < end_sec


class DeterministicAlertEngine:
    """Pure-Python security alert evaluator consuming FrameAnalysis + MemorySnapshot."""

    def __init__(
        self,
        *,
        after_hours_start: str = "22:00:00",
        after_hours_end: str = "05:00:00",
        loitering_threshold_sec: float = 10.0,
        repeat_vehicle_visit_threshold: int = 2,
        sensitive_zones: frozenset[str] = DEFAULT_SENSITIVE_ZONES,
    ) -> None:
        if loitering_threshold_sec < 0.0:
            raise ValueError("loitering_threshold_sec must be non-negative.")
        if repeat_vehicle_visit_threshold < 1:
            raise ValueError("repeat_vehicle_visit_threshold must be at least 1.")

        # Validate configured boundary clock strings upfront.
        _clock_time_to_seconds(after_hours_start)
        _clock_time_to_seconds(after_hours_end)

        self.after_hours_start = after_hours_start
        self.after_hours_end = after_hours_end
        self.loitering_threshold_sec = loitering_threshold_sec
        self.repeat_vehicle_visit_threshold = repeat_vehicle_visit_threshold
        self.sensitive_zones = frozenset(sensitive_zones)
        self._dedup_keys: set[tuple[str, str]] = set()
        self._alert_counter = 0

    def _next_alert_id(self) -> str:
        self._alert_counter += 1
        return f"alert_{self._alert_counter:03d}"

    def _emit_if_new(
        self,
        *,
        rule_triggered: str,
        target_key: str,
        timestamp: str,
        zone: str,
        severity: str,
        message: str,
        recommended_drone_action: str,
        related_frame_ids: list[str],
    ) -> SecurityAlert | None:
        dedup_key = (rule_triggered, target_key)
        if dedup_key in self._dedup_keys:
            return None
        self._dedup_keys.add(dedup_key)
        return SecurityAlert(
            alert_id=self._next_alert_id(),
            timestamp=timestamp,
            zone=zone,
            severity=severity,
            rule_triggered=rule_triggered,
            message=message,
            recommended_drone_action=recommended_drone_action,
            related_frame_ids=related_frame_ids,
        )

    def _clear_zone_person_dedup_if_vacant(
        self,
        zone: str,
        memory_state: MemorySnapshot,
    ) -> None:
        dwell = memory_state.zone_dwells.get(zone)
        if dwell is not None and not dwell.person_present:
            self._dedup_keys.discard((RULE_AFTER_HOURS_LOITERING, zone))
            self._dedup_keys.discard((RULE_AFTER_HOURS_PERIMETER_PRESENCE, zone))

    def evaluate(
        self,
        frame: FrameAnalysis,
        memory_state: MemorySnapshot,
    ) -> list[SecurityAlert]:
        """Evaluate deterministic security rules on the current frame and memory state."""
        alerts: list[SecurityAlert] = []
        zone = frame.telemetry.zone
        clock_time = frame.telemetry.clock_time
        after_hours = is_after_hours(
            clock_time,
            start=self.after_hours_start,
            end=self.after_hours_end,
        )

        self._clear_zone_person_dedup_if_vacant(zone, memory_state)
        dwell = memory_state.zone_dwells.get(zone)

        # Rule 1 & Rule 3: After-hours person presence & loitering in sensitive zones.
        if after_hours and zone in self.sensitive_zones and dwell is not None and dwell.person_present:
            if dwell.dwell_time_sec >= self.loitering_threshold_sec:
                alert = self._emit_if_new(
                    rule_triggered=RULE_AFTER_HOURS_LOITERING,
                    target_key=zone,
                    timestamp=clock_time,
                    zone=zone,
                    severity="CRITICAL",
                    message=(
                        f"After-hours loitering detected in {zone} "
                        f"({dwell.dwell_time_sec:.1f}s continuous dwell)."
                    ),
                    recommended_drone_action=ACTION_LOITERING_SPOTLIGHT,
                    related_frame_ids=list(dwell.frame_ids),
                )
                if alert is not None:
                    alerts.append(alert)
            else:
                alert = self._emit_if_new(
                    rule_triggered=RULE_AFTER_HOURS_PERIMETER_PRESENCE,
                    target_key=zone,
                    timestamp=clock_time,
                    zone=zone,
                    severity="WARNING",
                    message=f"After-hours person detected in {zone} at {clock_time}.",
                    recommended_drone_action=ACTION_HOLD_AND_MONITOR,
                    related_frame_ids=list(dwell.frame_ids),
                )
                if alert is not None:
                    alerts.append(alert)

        # Rule 2: Repeat vehicle entry across separate visits.
        for entity_id in memory_state.latest_frame_entity_ids:
            entity = memory_state.entities.get(entity_id)
            if entity is None or entity.object_type != "vehicle":
                continue
            if entity.visit_count >= self.repeat_vehicle_visit_threshold:
                alert = self._emit_if_new(
                    rule_triggered=RULE_REPEAT_VEHICLE_ENTRY,
                    target_key=entity.entity_id,
                    timestamp=clock_time,
                    zone=zone,
                    severity="WARNING",
                    message=(
                        f"Repeat entry: {entity.canonical_label} spotted "
                        f"{entity.visit_count} times today"
                    ),
                    recommended_drone_action=ACTION_TRACK_PLATE,
                    related_frame_ids=list(entity.frame_ids),
                )
                if alert is not None:
                    alerts.append(alert)

        return alerts
