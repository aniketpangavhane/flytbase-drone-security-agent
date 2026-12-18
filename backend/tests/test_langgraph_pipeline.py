"""Tests for Phase 1 LangGraph mission pipeline StateGraph."""

from __future__ import annotations

from pathlib import Path

from app.index_store import HybridFrameIndex, deterministic_bow_embedder
from app.memory_engine import MemorySnapshot
from app.orchestrator import MissionState, build_mission_graph, run_mission_pipeline
from app.schemas import FrameAnalysis, SecurityAlert
from data.create_demo_video import DEFAULT_VIDEO_PATH, create_demo_video
from data.sample_telemetry import generate_sample_telemetry


def _ensure_demo_video() -> Path:
    if not DEFAULT_VIDEO_PATH.exists():
        create_demo_video(DEFAULT_VIDEO_PATH)
    return DEFAULT_VIDEO_PATH


def test_mission_graph_has_expected_nodes_and_order(tmp_path: Path) -> None:
    video_path = _ensure_demo_video()
    telemetry = generate_sample_telemetry(duration_sec=60)
    store = HybridFrameIndex(tmp_path / "graph_test.db", embedder=deterministic_bow_embedder)
    try:
        graph = build_mission_graph(index_store=store)
        expected_nodes = {
            "motion_gate",
            "vision_analysis",
            "memory_update",
            "alert_generation",
            "index_events",
        }
        assert expected_nodes <= set(graph.nodes.keys())

        initial_state: MissionState = {
            "mission_id": "mission_graph_order",
            "mission_name": "Graph Order Check",
            "video_path": str(video_path),
            "telemetry_packets": [pkt.model_dump() for pkt in telemetry],
            "bypass_gatekeeper": False,
            "mock_mode": True,
            "max_keyframes": 8,
            "vision_max_retries": 2,
        }
        final_state = graph.invoke(
            initial_state,
            config={"configurable": {"index_store": store}},
        )

        assert final_state["completed_nodes"] == [
            "motion_gate",
            "vision_analysis",
            "memory_update",
            "alert_generation",
            "index_events",
        ]
        assert final_state["keyframes"]
        assert len(final_state["analyses"]) == len(final_state["keyframes"])
        assert final_state["summary"]
        assert store.get_mission_overview("mission_graph_order") is not None
    finally:
        store.close()


def test_run_mission_pipeline_uses_langgraph_and_preserves_contract(tmp_path: Path) -> None:
    video_path = _ensure_demo_video()
    telemetry = generate_sample_telemetry(duration_sec=60)
    store = HybridFrameIndex(tmp_path / "pipeline_test.db", embedder=deterministic_bow_embedder)
    try:
        result = run_mission_pipeline(
            video_path,
            telemetry,
            mission_name="LangGraph Compatibility Check",
            mission_id="mission_compat",
            mock_mode=True,
            index_store=store,
            checkpoint_db_path=tmp_path / "checkpoints.db",
            max_keyframes=10,
        )

        assert result["mission_id"] == "mission_compat"
        assert result["name"] == "LangGraph Compatibility Check"
        assert isinstance(result["summary"], str) and result["summary"]
        assert result["metrics"]["keyframes_sent"] == len(result["frames"])
        assert all(isinstance(f, FrameAnalysis) for f in result["frames"])
        assert all(isinstance(a, SecurityAlert) for a in result["alerts"])
        assert isinstance(result["memory_snapshot"], MemorySnapshot)
        assert result["logs"] == result["memory_snapshot"].security_logs
        assert set(result["frame_thumbnails"].keys()) == {f.frame_id for f in result["frames"]}

        overview = store.get_mission_overview("mission_compat")
        assert overview is not None
        assert overview["frame_count"] == len(result["frames"])
    finally:
        store.close()
