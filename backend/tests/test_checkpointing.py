"""Tests for Phase 2 LangGraph SQLite checkpointing and resume API."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.index_store import HybridFrameIndex, deterministic_bow_embedder
from app.main import create_app
from app.orchestrator import (
    open_sqlite_checkpointer,
    resume_mission_pipeline,
    run_mission_pipeline,
)
from data.create_demo_video import DEFAULT_VIDEO_PATH, create_demo_video
from data.sample_telemetry import generate_sample_telemetry


def _ensure_demo_video() -> Path:
    if not DEFAULT_VIDEO_PATH.exists():
        create_demo_video(DEFAULT_VIDEO_PATH)
    return DEFAULT_VIDEO_PATH


def test_interrupt_and_resume_produces_identical_final_events(tmp_path: Path) -> None:
    video_path = _ensure_demo_video()
    telemetry = generate_sample_telemetry(duration_sec=60, start_clock_time="23:59:30")

    baseline_store = HybridFrameIndex(
        tmp_path / "baseline_missions.db",
        embedder=deterministic_bow_embedder,
    )
    resumed_store = HybridFrameIndex(
        tmp_path / "resumed_missions.db",
        embedder=deterministic_bow_embedder,
    )
    checkpoint_db = tmp_path / "checkpoints.db"

    try:
        baseline = run_mission_pipeline(
            video_path,
            telemetry,
            mission_name="Midnight Baseline",
            mission_id="mission_baseline",
            thread_id="thread_baseline",
            mock_mode=True,
            index_store=baseline_store,
            checkpoint_db_path=tmp_path / "baseline_cp.db",
            max_keyframes=10,
        )

        # Interrupt mid-pipeline right before memory_update
        partial = run_mission_pipeline(
            video_path,
            telemetry,
            mission_name="Midnight Resumable",
            mission_id="mission_resumed",
            thread_id="thread_interrupt_midway",
            mock_mode=True,
            index_store=resumed_store,
            checkpoint_db_path=checkpoint_db,
            interrupt_before=["memory_update"],
            max_keyframes=10,
        )
        assert partial["thread_id"] == "thread_interrupt_midway"
        assert partial["interrupted"] is True
        assert partial["completed_nodes"] == ["motion_gate", "vision_analysis"]
        assert partial["alerts"] == []
        assert resumed_store.get_mission_overview("mission_resumed") is None

        # Re-open a fresh SqliteSaver against the same DB to verify durable persistence
        fresh_saver, fresh_conn = open_sqlite_checkpointer(checkpoint_db)
        try:
            resumed = resume_mission_pipeline(
                "thread_interrupt_midway",
                checkpointer=fresh_saver,
                index_store=resumed_store,
            )
        finally:
            fresh_conn.close()

        assert resumed["interrupted"] is False
        assert resumed["resumed"] is True
        assert resumed["completed_nodes"] == [
            "motion_gate",
            "vision_analysis",
            "memory_update",
            "alert_generation",
            "index_events",
        ]
        assert resumed["frames"] == baseline["frames"]
        assert resumed["alerts"] == baseline["alerts"]
        assert resumed["logs"] == baseline["logs"]
        assert resumed["summary"] == baseline["summary"]

        overview = resumed_store.get_mission_overview("mission_resumed")
        assert overview is not None
        assert len(overview["alerts"]) == len(baseline["alerts"])
        assert overview["frame_count"] == len(baseline["frames"])
    finally:
        baseline_store.close()
        resumed_store.close()


def test_api_resume_interrupted_mission_and_404(tmp_path: Path) -> None:
    video_path = _ensure_demo_video()
    telemetry = generate_sample_telemetry(duration_sec=60, start_clock_time="23:59:30")
    app = create_app(
        db_path=tmp_path / "api_missions.db",
        checkpoint_db_path=tmp_path / "api_checkpoints.db",
        embedder=deterministic_bow_embedder,
        mock_mode=True,
    )

    with TestClient(app) as client:
        missing_resp = client.post("/api/missions/nonexistent_thread/resume")
        assert missing_resp.status_code == 404

        partial = run_mission_pipeline(
            video_path,
            telemetry,
            mission_name="API Resumable Mission",
            mission_id="mission_api_resumed",
            thread_id="thread_api_resume",
            mock_mode=True,
            index_store=app.state.index_store,
            checkpointer=app.state.checkpointer,
            interrupt_before=["alert_generation"],
            max_keyframes=10,
        )
        assert partial["interrupted"] is True
        assert client.get("/api/missions/mission_api_resumed").status_code == 404

        resume_resp = client.post("/api/missions/thread_api_resume/resume")
        assert resume_resp.status_code == 200
        payload = resume_resp.json()
        assert payload["mission_id"] == "mission_api_resumed"
        assert payload["thread_id"] == "thread_api_resume"
        assert payload["resumed"] is True
        assert payload["frame_count"] == len(partial["frames"])

        overview_resp = client.get("/api/missions/mission_api_resumed")
        assert overview_resp.status_code == 200
        assert overview_resp.json()["frame_count"] == len(partial["frames"])
