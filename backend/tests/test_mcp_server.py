"""Tests for Phase 3 official MCP server tools and MCP-backed Q&A."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.alert_engine import DeterministicAlertEngine
from app.index_store import HybridFrameIndex, deterministic_bow_embedder
from app.main import create_app
from app.mcp_server import SecurityMCPClient, create_mcp_server
from app.memory_engine import EpisodicMemoryEngine
from app.qa_agent import QAAgent
from app.schemas import DetectedObject, FrameAnalysis, TelemetryPacket


def _seed_sample_store() -> HybridFrameIndex:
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
            activity="Vehicle entering driveway",
            caption="Blue Ford F150 pickup crossing DRIVEWAY at 23:59:40.",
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
                    confidence=0.92,
                )
            ],
            activity="Vehicle returning near garage",
            caption="Blue pickup truck near GARAGE at 23:59:58.",
            risk_signals=["after_hours_presence", "vehicle_movement"],
        ),
        FrameAnalysis(
            frame_id="frame_0042",
            telemetry=TelemetryPacket(
                timestamp_sec=42.0,
                clock_time="00:00:12",
                lat=37.7749,
                lon=-122.4194,
                altitude_m=15.0,
                zone="MAIN_GATE",
                battery_pct=89.0,
                dock_status="IN_FLIGHT",
            ),
            objects=[
                DetectedObject(
                    object_type="person",
                    description="dark figure near main gate",
                    confidence=0.90,
                )
            ],
            activity="Person near gate",
            caption="Dark figure standing near MAIN_GATE at 00:00:12.",
            risk_signals=["after_hours_presence", "person_near_gate"],
        ),
        FrameAnalysis(
            frame_id="frame_0055",
            telemetry=TelemetryPacket(
                timestamp_sec=55.0,
                clock_time="00:00:25",
                lat=37.7749,
                lon=-122.4194,
                altitude_m=15.0,
                zone="MAIN_GATE",
                battery_pct=88.0,
                dock_status="IN_FLIGHT",
            ),
            objects=[
                DetectedObject(
                    object_type="person",
                    description="dark figure near main gate",
                    confidence=0.91,
                )
            ],
            activity="Person loitering at gate",
            caption="Dark figure still loitering near MAIN_GATE at 00:00:25.",
            risk_signals=["after_hours_presence", "person_near_gate"],
        ),
    ]

    memory = EpisodicMemoryEngine()
    alert_engine = DeterministicAlertEngine(loitering_threshold_sec=10.0)
    alerts = []
    snapshot = memory.snapshot()
    for frame in frames:
        snapshot = memory.ingest(frame)
        alerts.extend(alert_engine.evaluate(frame, snapshot))

    store = HybridFrameIndex(":memory:", embedder=deterministic_bow_embedder)
    store.index_mission(
        mission_id="mission_mcp_test",
        name="MCP Test Patrol",
        frames=frames,
        alerts=alerts,
        log_lines=snapshot.security_logs,
        metrics={"reduction_pct": 65.0},
        summary="After-hours truck revisit and main gate loitering detected.",
    )
    return store


def test_mcp_server_registers_required_tools() -> None:
    store = _seed_sample_store()
    try:
        server = create_mcp_server(store)
        client = SecurityMCPClient(server=server)
        tools = set(client.list_tools_sync())
        assert {"search_events", "get_alerts", "get_entity_timeline"} <= tools
    finally:
        store.close()


def test_mcp_tool_search_events() -> None:
    store = _seed_sample_store()
    try:
        client = SecurityMCPClient(index_store=store)
        res = client.search_events(query="blue pickup truck", mission_id="mission_mcp_test", k=2)
        assert res["found"] is True
        assert res["mission_id"] == "mission_mcp_test"
        assert len(res["events"]) == 2
        assert res["events"][0]["frame_id"] in {"frame_0010", "frame_0028"}
        assert "vehicle_001" in res["entity_ids"]

        missing = client.search_events(query="truck", mission_id="missing_mission", k=3)
        assert missing["found"] is False
        assert missing["events"] == []
    finally:
        store.close()


def test_mcp_tool_get_alerts() -> None:
    store = _seed_sample_store()
    try:
        client = SecurityMCPClient(index_store=store)
        res = client.get_alerts(mission_id="mission_mcp_test")
        assert res["found"] is True
        assert res["alerts"]
        severities = {a["severity"] for a in res["alerts"]}
        assert "WARNING" in severities
        assert "CRITICAL" in severities
        assert res["alert_counts_by_severity"]["CRITICAL"] >= 1

        missing = client.get_alerts(mission_id="missing_mission")
        assert missing["found"] is False
        assert missing["alerts"] == []
    finally:
        store.close()


def test_mcp_tool_get_entity_timeline() -> None:
    store = _seed_sample_store()
    try:
        client = SecurityMCPClient(index_store=store)
        res = client.get_entity_timeline("vehicle_001")
        assert res["found"] is True
        assert len(res["timelines"]) == 1
        tl = res["timelines"][0]
        assert tl["mission_id"] == "mission_mcp_test"
        assert tl["distinct_visits"] == 2
        assert tl["frame_ids"] == ["frame_0010", "frame_0028"]

        scoped = client.get_entity_timeline("mission_mcp_test::person_002")
        assert scoped["found"] is True
        assert scoped["timelines"][0]["zones"] == ["MAIN_GATE"]

        missing = client.get_entity_timeline("unknown_entity_999")
        assert missing["found"] is False
        assert missing["timelines"] == []
    finally:
        store.close()


def test_qa_agent_end_to_end_via_mcp_client(tmp_path: Path) -> None:
    store = _seed_sample_store()
    try:
        client = SecurityMCPClient(index_store=store)
        qa = QAAgent(mock_mode=True)
        # Pass mcp_client WITHOUT index_store to prove QAAgent relies purely on MCP
        result = qa.answer_followup(
            "How many times did the blue truck enter the driveway?",
            mission_id="mission_mcp_test",
            mcp_client=client,
        )
        assert result["answer"]
        assert result["cited_frames"]
        assert result["retrieved_alerts"]
        assert "search_events" in result["mcp_tools_used"]
        assert "get_alerts" in result["mcp_tools_used"]
        assert "get_entity_timeline" in result["mcp_tools_used"]
        assert "2 distinct visit" in result["answer"]
        assert "frame_0010" in result["answer"]
    finally:
        store.close()

    # Also verify /chat endpoint executes via MCP end-to-end
    app = create_app(
        db_path=tmp_path / "mcp_api.db",
        checkpoint_db_path=tmp_path / "mcp_cp.db",
        embedder=deterministic_bow_embedder,
        mock_mode=True,
    )
    with TestClient(app) as http_client:
        resp = http_client.post(
            "/api/missions/mission_midnight_patrol/chat",
            json={"question": "Was a blue Ford F150 seen more than once?"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["answer"]
        assert "search_events" in body["mcp_tools_used"]
        assert "get_alerts" in body["mcp_tools_used"]
        assert "get_entity_timeline" in body["mcp_tools_used"]
