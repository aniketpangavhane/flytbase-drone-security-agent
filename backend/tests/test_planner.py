"""Tests for Phase 4 reasoning planner (QueryPlan, ordered MCP execution, and fallback)."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from app.alert_engine import DeterministicAlertEngine
from app.index_store import HybridFrameIndex, deterministic_bow_embedder
from app.mcp_server import SecurityMCPClient
from app.memory_engine import EpisodicMemoryEngine
from app.qa_agent import QAAgent
from app.schemas import DetectedObject, FrameAnalysis, QueryPlan, TelemetryPacket


def _build_store() -> HybridFrameIndex:
    frames = [
        FrameAnalysis(
            frame_id="frame_0010",
            telemetry=TelemetryPacket(
                timestamp_sec=10.0,
                clock_time="23:59:40",
                lat=37.7749,
                lon=-122.4194,
                altitude_m=15.0,
                zone="DRIVEWAY",
                battery_pct=91.0,
                dock_status="IN_FLIGHT",
            ),
            objects=[
                DetectedObject(
                    object_type="vehicle",
                    description="blue Ford F150 pickup",
                    confidence=0.95,
                )
            ],
            activity="Vehicle crossing driveway",
            caption="Blue Ford F150 pickup entering DRIVEWAY at 23:59:40.",
            risk_signals=["after_hours_presence", "vehicle_movement"],
        ),
        FrameAnalysis(
            frame_id="frame_0028",
            telemetry=TelemetryPacket(
                timestamp_sec=28.0,
                clock_time="23:59:58",
                lat=37.7749,
                lon=-122.4194,
                altitude_m=15.0,
                zone="GARAGE",
                battery_pct=90.0,
                dock_status="IN_FLIGHT",
            ),
            objects=[
                DetectedObject(
                    object_type="vehicle",
                    description="blue pickup truck",
                    confidence=0.93,
                )
            ],
            activity="Vehicle returning near garage",
            caption="Blue pickup truck spotted near GARAGE at 23:59:58.",
            risk_signals=["after_hours_presence", "vehicle_movement"],
        ),
    ]
    memory = EpisodicMemoryEngine()
    alert_engine = DeterministicAlertEngine()
    alerts = []
    snapshot = memory.snapshot()
    for frame in frames:
        snapshot = memory.ingest(frame)
        alerts.extend(alert_engine.evaluate(frame, snapshot))

    store = HybridFrameIndex(":memory:", embedder=deterministic_bow_embedder)
    store.index_mission(
        mission_id="mission_plan_test",
        name="Planner Test Patrol",
        frames=frames,
        alerts=alerts,
        log_lines=snapshot.security_logs,
        metrics={"reduction_pct": 60.0},
        summary="Blue pickup truck made repeat after-hours entry.",
    )
    return store


def test_query_plan_schema_validation() -> None:
    valid = QueryPlan.model_validate(
        {
            "goal": "Check vehicle alerts and timeline",
            "steps": [
                {
                    "step_number": 1,
                    "tool_name": "get_alerts",
                    "arguments": {"mission_id": "mission_1"},
                    "rationale": "Fetch active alerts first",
                }
            ],
        }
    )
    assert valid.goal == "Check vehicle alerts and timeline"
    assert valid.steps[0].tool_name == "get_alerts"

    with pytest.raises(ValidationError):
        QueryPlan.model_validate(
            {
                "goal": "Invalid tool",
                "steps": [
                    {
                        "step_number": 1,
                        "tool_name": "drop_database",
                        "arguments": {},
                        "rationale": "Should be rejected",
                    }
                ],
            }
        )

    with pytest.raises(ValidationError):
        QueryPlan.model_validate({"goal": "Empty steps", "steps": []})


def test_planner_valid_plan_execution_order_and_env_model(monkeypatch) -> None:
    monkeypatch.setenv("PLANNER_MODEL", "gemini-2.5-pro-env")
    monkeypatch.setenv("PLANNER_THINKING_BUDGET", "2048")

    # Intentionally order steps as: get_alerts -> search_events -> get_entity_timeline
    # (and supply step_number out of array order to verify sorting by step_number).
    plan_payload = {
        "goal": "Inspect alerts, search truck frames, and trace vehicle_001 timeline",
        "steps": [
            {
                "step_number": 3,
                "tool_name": "get_entity_timeline",
                "arguments": {"entity_id": "vehicle_001"},
                "rationale": "Retrieve episodic visit count for the truck",
            },
            {
                "step_number": 1,
                "tool_name": "get_alerts",
                "arguments": {"mission_id": "mission_plan_test"},
                "rationale": "Check whether repeat entry triggered alerts",
            },
            {
                "step_number": 2,
                "tool_name": "search_events",
                "arguments": {"query": "blue pickup truck", "mission_id": "mission_plan_test", "k": 2},
                "rationale": "Find top matching keyframes",
            },
        ],
    }

    calls: list[dict[str, Any]] = []

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            calls.append({"model": model, "contents": contents, "config": config})
            if getattr(config, "thinking_config", None) is not None:
                return SimpleNamespace(text=json.dumps(plan_payload))
            return SimpleNamespace(
                text="The blue Ford F150 made 2 distinct visits (frame_0010 at 23:59:40 and frame_0028 at 23:59:58), triggering a WARNING alert."
            )

    store = _build_store()
    try:
        mcp_client = SecurityMCPClient(index_store=store)
        executed_calls: list[tuple[str, dict[str, Any]]] = []
        orig_call = mcp_client.call_tool_sync

        def _spy_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            executed_calls.append((name, dict(arguments)))
            return orig_call(name, arguments)

        monkeypatch.setattr(mcp_client, "call_tool_sync", _spy_call)

        fake_client = SimpleNamespace(models=_FakeModels())
        qa = QAAgent(mock_mode=False, client=fake_client)
        assert qa.planner_model == "gemini-2.5-pro-env"
        assert qa.planner_thinking_budget == 2048

        result = qa.answer_followup(
            "Did the blue truck return and trigger any alerts?",
            mission_id="mission_plan_test",
            mcp_client=mcp_client,
        )

        assert result["source"] == "gemini"
        assert result["planner_fallback"] is False
        assert result["plan"] is not None
        assert result["plan"]["goal"] == plan_payload["goal"]
        assert qa.last_state is not None
        assert qa.last_state["plan"] == result["plan"]

        # Verify planner used env-var model + ThinkingConfig
        planner_call = calls[0]
        assert planner_call["model"] == "gemini-2.5-pro-env"
        assert planner_call["config"].thinking_config.thinking_budget == 2048

        # Verify exact execution order sorted by step_number
        assert [name for name, _ in executed_calls] == [
            "get_alerts",
            "search_events",
            "get_entity_timeline",
        ]
        assert result["mcp_tools_used"] == [
            "get_alerts",
            "search_events",
            "get_entity_timeline",
        ]
        assert executed_calls[2][1]["entity_id"] == "mission_plan_test::vehicle_001"
        assert result["retrieved_alerts"]
        assert result["cited_frames"]
    finally:
        store.close()


@pytest.mark.parametrize(
    "planner_behavior",
    ["invalid_json", "schema_error", "exception"],
)
def test_planner_fallback_logs_warning_and_uses_default_mcp(
    caplog,
    planner_behavior: str,
) -> None:
    class _BrokenPlannerModels:
        def generate_content(self, *, model, contents, config):
            if getattr(config, "thinking_config", None) is not None:
                if planner_behavior == "invalid_json":
                    return SimpleNamespace(text="not valid json at all")
                if planner_behavior == "schema_error":
                    return SimpleNamespace(
                        text=json.dumps(
                            {
                                "goal": "Bad tool",
                                "steps": [
                                    {
                                        "step_number": 1,
                                        "tool_name": "nonexistent_tool",
                                        "arguments": {},
                                        "rationale": "invalid",
                                    }
                                ],
                            }
                        )
                    )
                raise RuntimeError("Planner API unavailable")
            return SimpleNamespace(
                text="Fallback synthesis succeeded for frame_0010 at 23:59:40."
            )

    store = _build_store()
    try:
        mcp_client = SecurityMCPClient(index_store=store)
        qa = QAAgent(mock_mode=False, client=SimpleNamespace(models=_BrokenPlannerModels()))

        with caplog.at_level(logging.WARNING):
            result = qa.answer_followup(
                "How many times did the blue truck enter?",
                mission_id="mission_plan_test",
                mcp_client=mcp_client,
            )

        assert any("Reasoning planner failed" in rec.message for rec in caplog.records)
        assert result["planner_fallback"] is True
        assert result["plan"] is None
        assert qa.last_state is not None
        assert qa.last_state["plan"] is None
        assert result["mcp_tools_used"] == [
            "search_events",
            "get_alerts",
            "get_entity_timeline",
        ]
        assert result["cited_frames"]
        assert result["retrieved_alerts"]
        assert result["answer"]
    finally:
        store.close()
