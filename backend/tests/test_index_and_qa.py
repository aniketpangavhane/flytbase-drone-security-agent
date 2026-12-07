"""Unit tests for HybridFrameIndex (SQLite + FAISS) and QAAgent."""

from __future__ import annotations

from types import SimpleNamespace

from app.alert_engine import DeterministicAlertEngine
from app.index_store import HybridFrameIndex, deterministic_bow_embedder
from app.memory_engine import EpisodicMemoryEngine
from app.qa_agent import QAAgent
from app.schemas import DetectedObject, FrameAnalysis, TelemetryPacket


def _make_frame(
    *,
    frame_id: str,
    timestamp_sec: float,
    clock_time: str,
    zone: str,
    activity: str,
    caption: str,
    objects: list[DetectedObject] | None = None,
    risk_signals: list[str] | None = None,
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
        activity=activity,
        caption=caption,
        risk_signals=risk_signals or [],
    )


def _build_sample_mission():
    frames = [
        _make_frame(
            frame_id="frame_0000",
            timestamp_sec=0.0,
            clock_time="23:59:30",
            zone="MAIN_GATE",
            activity="Routine patrol",
            caption="Empty main gate perimeter at 23:59:30.",
        ),
        _make_frame(
            frame_id="frame_0010",
            timestamp_sec=10.0,
            clock_time="23:59:40",
            zone="DRIVEWAY",
            activity="Vehicle crossing driveway",
            caption="Blue Ford F150 pickup moving along the driveway.",
            objects=[
                DetectedObject(
                    object_type="vehicle",
                    description="blue Ford F150 pickup",
                    confidence=0.94,
                )
            ],
            risk_signals=["vehicle_movement"],
        ),
        _make_frame(
            frame_id="frame_0028",
            timestamp_sec=28.0,
            clock_time="23:59:58",
            zone="GARAGE",
            activity="Vehicle returning near garage",
            caption="Blue truck turning near the garage bay.",
            objects=[
                DetectedObject(
                    object_type="vehicle",
                    description="blue truck",
                    confidence=0.92,
                )
            ],
            risk_signals=["vehicle_movement"],
        ),
        _make_frame(
            frame_id="frame_0042",
            timestamp_sec=42.0,
            clock_time="00:00:12",
            zone="MAIN_GATE",
            activity="Person lingering at gate",
            caption="Dark figure standing near the main gate fence.",
            objects=[
                DetectedObject(
                    object_type="person",
                    description="dark figure near main gate",
                    confidence=0.89,
                )
            ],
            risk_signals=["after_hours_presence", "person_near_gate"],
        ),
        _make_frame(
            frame_id="frame_0054",
            timestamp_sec=54.0,
            clock_time="00:00:24",
            zone="MAIN_GATE",
            activity="Person loitering at gate",
            caption="Dark figure still loitering at the main gate.",
            objects=[
                DetectedObject(
                    object_type="person",
                    description="dark figure near main gate",
                    confidence=0.91,
                )
            ],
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

    return frames, alerts, snapshot


def test_structured_queries_and_thumbnail_persistence() -> None:
    frames, alerts, snapshot = _build_sample_mission()
    index = HybridFrameIndex(":memory:", embedder=deterministic_bow_embedder)
    qa = QAAgent(mock_mode=True)
    summary = qa.generate_mission_summary(frames, alerts, snapshot)

    index.index_mission(
        mission_id="mission_001",
        name="Midnight Patrol",
        frames=frames,
        alerts=alerts,
        log_lines=snapshot.security_logs,
        metrics={"reduction_pct": 73.33, "keyframes_sent": len(frames)},
        summary=summary,
        frame_thumbnails={"frame_0010": "dGVzdF90aHVtYg=="},
    )

    # Synonym-aware object_type="truck" matches "vehicle" + "blue Ford F150 pickup"
    truck_frames = index.query_structured("mission_001", object_type="truck")
    assert [f["frame_id"] for f in truck_frames] == ["frame_0010", "frame_0028"]
    assert truck_frames[0]["frame_thumbnail_b64"] == "dGVzdF90aHVtYg=="

    # Zone + time-range filtering
    gate_late = index.query_structured(
        "mission_001",
        zone="MAIN_GATE",
        start_sec=40.0,
        end_sec=55.0,
    )
    assert [f["frame_id"] for f in gate_late] == ["frame_0042", "frame_0054"]

    # Keyword filter
    loiter_frames = index.query_structured("mission_001", keyword="loitering")
    assert [f["frame_id"] for f in loiter_frames] == ["frame_0054"]

    missions = index.list_missions()
    assert len(missions) == 1
    assert missions[0]["mission_id"] == "mission_001"
    assert missions[0]["frame_count"] == 5

    overview = index.get_mission_overview("mission_001")
    assert overview is not None
    assert overview["entity_counts"]["vehicle"] == 2
    assert overview["entity_counts"]["person"] == 2
    assert len(overview["alerts"]) == len(alerts)
    index.close()


def test_semantic_search_isolation_and_lazy_rebuild() -> None:
    frames, alerts, snapshot = _build_sample_mission()
    index = HybridFrameIndex(":memory:", embedder=deterministic_bow_embedder)
    index.index_mission(
        mission_id="mission_a",
        name="Patrol A",
        frames=frames,
        alerts=alerts,
        log_lines=snapshot.security_logs,
        metrics={},
        summary="Patrol A summary.",
    )
    index.index_mission(
        mission_id="mission_b",
        name="Empty Patrol B",
        frames=[],
        alerts=[],
        log_lines=[],
        metrics={},
        summary="Empty mission.",
    )

    # Empty mission returns [] safely
    assert index.query_semantic("mission_b", "truck", top_k=5) == []
    assert index.query_semantic("nonexistent", "truck", top_k=5) == []

    # Simulate server restart by clearing in-memory FAISS cache -> lazy rebuild from SQLite
    index._faiss_indexes.clear()

    truck_hits = index.query_semantic("mission_a", "blue pickup truck driveway", top_k=3)
    assert truck_hits
    assert truck_hits[0]["frame_id"] == "frame_0010"
    assert truck_hits[0]["score"] >= truck_hits[1]["score"]

    gate_hits = index.query_semantic("mission_a", "dark figure loitering main gate", top_k=3)
    assert gate_hits
    assert gate_hits[0]["frame_id"] in {"frame_0042", "frame_0054"}
    assert all(hit["mission_id"] == "mission_a" for hit in gate_hits)
    index.close()


def test_qa_agent_summary_and_grounded_followup() -> None:
    frames, alerts, snapshot = _build_sample_mission()
    index = HybridFrameIndex(":memory:", embedder=deterministic_bow_embedder)
    qa = QAAgent(mock_mode=True)

    summary = qa.generate_mission_summary(frames, alerts, snapshot)
    assert summary.endswith(".")
    # Single sentence check (one terminal period in prose, ignoring clock colons)
    assert len([ch for ch in summary if ch in ".!?"]) == 1

    index.index_mission(
        mission_id="mission_qa",
        name="Midnight QA Patrol",
        frames=frames,
        alerts=alerts,
        log_lines=snapshot.security_logs,
        metrics={"reduction_pct": 70.0},
        summary=summary,
    )

    response = qa.answer_followup(
        "Did any truck enter the driveway and were there loitering alerts?",
        mission_id="mission_qa",
        index_store=index,
    )
    assert isinstance(response["answer"], str) and response["answer"]
    assert response["source"] == "fallback"
    assert '{"' not in response["answer"]
    cited_ids = [f["frame_id"] for f in response["cited_frames"]]
    assert "frame_0010" in cited_ids
    assert any(fid in response["answer"] for fid in cited_ids)
    assert len(response["retrieved_alerts"]) == len(alerts)

    # Verify live-client path uses gemini-3.5-flash-lite cleanly without deprecated sampling params
    # and passes Episodic Memory visit summaries in the prompt
    class _FakeModels:
        def __init__(self) -> None:
            self.last_model = None
            self.last_config = None
            self.last_contents = None

        def generate_content(self, *, model, contents, config):
            self.last_model = model
            self.last_config = config
            self.last_contents = contents
            return SimpleNamespace(
                text="Blue Ford F150 pickup made 2 distinct visits, first at frame_0010 (23:59:40)."
            )

    fake_models = _FakeModels()
    live_qa = QAAgent(client=SimpleNamespace(models=fake_models))
    live_resp = live_qa.answer_followup("How many times did the truck appear?", "mission_qa", index)
    assert fake_models.last_model == "gemini-3.5-flash-lite"
    assert fake_models.last_config.temperature is None
    assert fake_models.last_config.top_p is None
    assert fake_models.last_config.top_k is None
    assert "2 distinct visit(s)" in fake_models.last_contents[0]
    assert live_resp["source"] == "gemini"
    assert "frame_0010" in live_resp["answer"]
    index.close()


def test_qa_summary_sorts_critical_first_and_falls_back_on_error() -> None:
    frames, alerts, snapshot = _build_sample_mission()
    # Ensure input alerts have WARNING before CRITICAL chronologically
    assert alerts[0].severity == "WARNING"
    assert any(a.severity == "CRITICAL" for a in alerts)

    class _FailingModels:
        def generate_content(self, *, model, contents, config):
            raise RuntimeError("429 Resource Exhausted")

    qa_failing = QAAgent(client=SimpleNamespace(models=_FailingModels()))
    summary = qa_failing.generate_mission_summary(frames, alerts, snapshot)
    assert "CRITICAL" in summary
    assert summary.index("CRITICAL") < summary.index("WARNING")
    # Highlight clause itself starts with CRITICAL before WARNING
    highlight_part = summary.split("highlighted by ", 1)[1]
    assert highlight_part.startswith("CRITICAL")

    index = HybridFrameIndex(":memory:", embedder=deterministic_bow_embedder)
    index.index_mission(
        mission_id="mission_fallback",
        name="Fallback Patrol",
        frames=frames,
        alerts=alerts,
        log_lines=snapshot.security_logs,
        metrics={"reduction_pct": 70.0},
        summary=summary,
    )
    chat_resp = qa_failing.answer_followup("Who was at the main gate?", "mission_fallback", index)
    assert chat_resp["source"] == "fallback"
    assert chat_resp["answer"]
    assert '{"' not in chat_resp["answer"]
    assert "CRITICAL" in chat_resp["answer"]
    assert chat_resp["cited_frames"]
    assert chat_resp["retrieved_alerts"]

    vehicle_resp = qa_failing.answer_followup("How many times did the blue truck visit?", "mission_fallback", index)
    assert vehicle_resp["source"] == "fallback"
    assert "2 distinct visit" in vehicle_resp["answer"]
    assert '{"' not in vehicle_resp["answer"]
    index.close()


def test_semantic_search_falls_back_on_gemini_embedder_error() -> None:
    frames, alerts, snapshot = _build_sample_mission()

    class _FailingEmbedModels:
        def embed_content(self, *, model, contents, config):
            raise RuntimeError("429 Quota exceeded")

    from app.index_store import GeminiEmbedder

    index = HybridFrameIndex(":memory:", embedding_provider="gemini")
    index._gemini_embedder = GeminiEmbedder(client=SimpleNamespace(models=_FailingEmbedModels()))

    index.index_mission(
        mission_id="mission_gem_fail",
        name="Fallback Search Patrol",
        frames=frames,
        alerts=alerts,
        log_lines=snapshot.security_logs,
        metrics={},
        summary="Fallback summary.",
    )
    hits = index.query_semantic("mission_gem_fail", "blue pickup truck", top_k=3)
    assert index.use_hash_fallback is True
    assert hits
    assert hits[0]["frame_id"] == "frame_0010"
    index.close()
