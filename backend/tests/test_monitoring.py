"""Tests for Phase 5 Langfuse observability (no-op mode and span emission)."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.index_store import HybridFrameIndex, deterministic_bow_embedder
from app.mcp_server import SecurityMCPClient
from app.observability import (
    NoopSpan,
    get_langfuse_client,
    is_langfuse_configured,
    reset_langfuse_client,
    set_langfuse_client_for_tests,
    trace_span,
)
from app.orchestrator import run_mission_pipeline
from app.qa_agent import QAAgent
from data.create_demo_video import DEFAULT_VIDEO_PATH, create_demo_video
from data.sample_telemetry import generate_sample_telemetry


class _FakeSpan:
    def __init__(self, record: dict[str, Any]) -> None:
        self._record = record

    def update(self, **kwargs: Any) -> None:
        self._record.setdefault("updates", []).append(kwargs)


class _FakeLangfuse:
    def __init__(self) -> None:
        self.observations: list[dict[str, Any]] = []
        self.flush_count = 0

    @contextmanager
    def start_as_current_observation(self, **kwargs: Any):
        rec = dict(kwargs)
        self.observations.append(rec)
        yield _FakeSpan(rec)

    def flush(self) -> None:
        self.flush_count += 1


def test_langfuse_noop_when_keys_missing(monkeypatch) -> None:
    reset_langfuse_client()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")

    assert is_langfuse_configured() is False
    assert get_langfuse_client() is None

    with trace_span("noop_check") as span:
        assert isinstance(span, NoopSpan)
        span.update(output={"ok": True})


def test_langfuse_spans_emitted_for_graph_planner_and_mcp(tmp_path: Path) -> None:
    if not DEFAULT_VIDEO_PATH.exists():
        create_demo_video(DEFAULT_VIDEO_PATH)

    fake_lf = _FakeLangfuse()
    set_langfuse_client_for_tests(fake_lf)
    store = HybridFrameIndex(tmp_path / "mon_missions.db", embedder=deterministic_bow_embedder)

    try:
        telemetry = generate_sample_telemetry(duration_sec=60, start_clock_time="23:59:30")
        run_mission_pipeline(
            DEFAULT_VIDEO_PATH,
            telemetry,
            mission_name="Monitored Patrol",
            mission_id="mission_mon_1",
            mock_mode=True,
            index_store=store,
            checkpoint_db_path=tmp_path / "mon_cp.db",
            max_keyframes=8,
        )

        mission_obs_names = [obs["name"] for obs in fake_lf.observations]
        assert "mission_graph_run" in mission_obs_names
        assert {
            "node.motion_gate",
            "node.vision_analysis",
            "node.memory_update",
            "node.alert_generation",
            "node.index_events",
        } <= set(mission_obs_names)
        assert fake_lf.flush_count >= 1

        # Reset recorded observations and test Q&A graph + planner + MCP tool spans
        fake_lf.observations.clear()
        plan_json = json.dumps(
            {
                "goal": "Find vehicle events and alerts",
                "steps": [
                    {
                        "step_number": 1,
                        "tool_name": "search_events",
                        "arguments": {"query": "blue truck", "mission_id": "mission_mon_1", "k": 3},
                        "rationale": "Search frames",
                    },
                    {
                        "step_number": 2,
                        "tool_name": "get_alerts",
                        "arguments": {"mission_id": "mission_mon_1"},
                        "rationale": "Get alerts",
                    },
                    {
                        "step_number": 3,
                        "tool_name": "get_entity_timeline",
                        "arguments": {"entity_id": "vehicle_001"},
                        "rationale": "Get entity timeline",
                    },
                ],
            }
        )

        class _FakeModels:
            def generate_content(self, *, model, contents, config):
                if getattr(config, "thinking_config", None) is not None:
                    return SimpleNamespace(text=plan_json)
                return SimpleNamespace(text="Grounded answer referencing frame_0010 at 23:59:40.")

        qa = QAAgent(mock_mode=False, client=SimpleNamespace(models=_FakeModels()))
        mcp_client = SecurityMCPClient(index_store=store)
        qa.answer_followup(
            "Did a blue truck enter?",
            mission_id="mission_mon_1",
            mcp_client=mcp_client,
        )

        qa_obs_by_name = {obs["name"]: obs for obs in fake_lf.observations}
        assert "qa_graph_run" in qa_obs_by_name
        assert qa_obs_by_name["qa_graph_run"]["as_type"] == "chain"
        assert "qa_planner" in qa_obs_by_name
        assert qa_obs_by_name["qa_planner"]["as_type"] == "generation"
        assert "mcp.search_events" in qa_obs_by_name
        assert "mcp.get_alerts" in qa_obs_by_name
        assert "mcp.get_entity_timeline" in qa_obs_by_name
        assert qa_obs_by_name["mcp.search_events"]["as_type"] == "tool"
    finally:
        reset_langfuse_client()
        store.close()
