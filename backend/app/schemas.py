"""Strict Pydantic v2 data contracts for FlytBase Drone Security Analyst."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SeverityLevel = Literal["INFO", "WARNING", "CRITICAL"]

CLOCK_TIME_PATTERN = r"^(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d$"


class StrictSchema(BaseModel):
    """Base schema enforcing strict Pydantic v2 validation."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )


class TelemetryPacket(StrictSchema):
    """Single-timestamp drone telemetry sample."""

    timestamp_sec: float = Field(ge=0.0)
    clock_time: str = Field(pattern=CLOCK_TIME_PATTERN)
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    altitude_m: float = Field(ge=0.0)
    zone: str = Field(min_length=1)
    battery_pct: float = Field(ge=0.0, le=100.0)
    dock_status: str = Field(min_length=1)


class DetectedObject(StrictSchema):
    """Single visual entity detected by VLM perception."""

    object_type: str = Field(min_length=1)
    description: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class FrameAnalysis(StrictSchema):
    """VLM perception output bound to a frame's telemetry."""

    frame_id: str = Field(min_length=1)
    telemetry: TelemetryPacket
    objects: list[DetectedObject] = Field(default_factory=list)
    activity: str = Field(min_length=1)
    caption: str = Field(min_length=1)
    risk_signals: list[str] = Field(default_factory=list)


class SecurityAlert(StrictSchema):
    """Deterministic security alert derived from frame analyses."""

    alert_id: str = Field(min_length=1)
    timestamp: str = Field(min_length=1)
    zone: str = Field(min_length=1)
    severity: SeverityLevel
    rule_triggered: str = Field(min_length=1)
    message: str = Field(min_length=1)
    recommended_drone_action: str = Field(min_length=1)
    related_frame_ids: list[str] = Field(default_factory=list)


MCPToolName = Literal["search_events", "get_alerts", "get_entity_timeline"]


class PlanStep(StrictSchema):
    """Single ordered MCP tool invocation in a Q&A query execution plan."""

    step_number: int = Field(ge=1)
    tool_name: MCPToolName
    arguments: dict[str, Any] = Field(default_factory=dict)
    rationale: str = Field(min_length=1)


class QueryPlan(StrictSchema):
    """Pydantic-validated execution plan produced by the reasoning planner model."""

    goal: str = Field(min_length=1)
    steps: list[PlanStep] = Field(min_length=1)
