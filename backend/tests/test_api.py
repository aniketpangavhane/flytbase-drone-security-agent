"""FastAPI integration tests using isolated temp SQLite DB and mock VLM."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np

from app.index_store import GeminiEmbedder, deterministic_bow_embedder
from app.main import create_app


def _make_test_app(tmp_path: Path):
    db_file = tmp_path / "test_missions.db"
    return create_app(
        db_path=db_file,
        embedder=deterministic_bow_embedder,
        mock_mode=True,
    )


def test_health_and_seeded_missions(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["mock_mode"] is True

        summary_resp = client.get("/api/tests/summary")
        assert summary_resp.status_code == 200
        assert summary_resp.json()["total_cases"] == 27

        missions_resp = client.get("/api/missions")
        assert missions_resp.status_code == 200
        missions = missions_resp.json()["missions"]
        mission_ids = {m["mission_id"] for m in missions}
        assert {"mission_midnight_patrol", "mission_daytime_ops"} <= mission_ids

        # Verify daytime mission has zero WARNING or CRITICAL alerts
        day_overview = client.get("/api/missions/mission_daytime_ops").json()
        assert day_overview["alerts"] == []

        # Verify midnight mission has seeded thumbnails, WARNING repeat truck, and CRITICAL loitering
        midnight_overview = client.get("/api/missions/mission_midnight_patrol").json()
        assert midnight_overview["frames"]
        assert midnight_overview["frames"][0]["frame_thumbnail_b64"]
        severities = {a["severity"] for a in midnight_overview["alerts"]}
        assert "WARNING" in severities
        assert "CRITICAL" in severities


def test_search_structured_and_semantic(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        struct_resp = client.get(
            "/api/missions/mission_midnight_patrol/search",
            params={"object_type": "truck"},
        )
        assert struct_resp.status_code == 200
        struct_data = struct_resp.json()
        assert struct_data["mode"] == "structured"
        assert struct_data["count"] >= 2

        sem_resp = client.get(
            "/api/missions/mission_midnight_patrol/search",
            params={"q": "blue pickup truck driveway", "top_k": 3},
        )
        assert sem_resp.status_code == 200
        sem_data = sem_resp.json()
        assert sem_data["mode"] == "semantic"
        assert sem_data["count"] >= 1
        assert "score" in sem_data["results"][0]


def test_chat_followup_grounded(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        chat_resp = client.post(
            "/api/missions/mission_midnight_patrol/chat",
            json={"question": "Did a truck appear and was anyone loitering at the main gate?"},
        )
        assert chat_resp.status_code == 200
        payload = chat_resp.json()
        assert isinstance(payload["answer"], str) and payload["answer"]
        assert payload["cited_frames"]
        assert payload["retrieved_alerts"]


def test_simulate_live_critical_midnight_loitering(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        # Inject midnight loitering into daytime mission (which starts with 0 alerts)
        sim_resp = client.post(
            "/api/missions/mission_daytime_ops/simulate",
            json={
                "clock_time": "00:00:15",
                "zone": "MAIN_GATE",
                "object_type": "person",
                "description": "suspicious intruder in dark hoodie",
                "activity": "Loitering near main gate",
                "dwell_duration_sec": 15.0,
            },
        )
        assert sim_resp.status_code == 200
        sim_data = sim_resp.json()
        assert sim_data["new_logs"]
        severities = [a["severity"] for a in sim_data["new_alerts"]]
        assert "CRITICAL" in severities


def test_tests_summary_and_gemini_embedder_normalization() -> None:
    class _FakeEmbedModels:
        def __init__(self) -> None:
            self.last_dim = None

        def embed_content(self, *, model, contents, config):
            self.last_dim = config.output_dimensionality
            vecs = [
                SimpleNamespace(values=[3.0, 4.0] + [0.0] * 766)
                for _ in contents
            ]
            return SimpleNamespace(embeddings=vecs)

    fake_models = _FakeEmbedModels()
    embedder = GeminiEmbedder(client=SimpleNamespace(models=fake_models))
    out = embedder(["blue truck at main gate"])
    assert fake_models.last_dim == 768
    assert out.shape == (1, 768)
    assert np.isclose(np.linalg.norm(out[0]), 1.0, atol=1e-5)


def test_global_exception_handler_returns_json_with_cors_headers(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)

    @app.get("/api/test-boom")
    def _boom() -> dict[str, str]:
        raise RuntimeError("Simulated unexpected crash")

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get(
            "/api/test-boom",
            headers={"Origin": "http://localhost:3000"},
        )
        assert resp.status_code == 500
        body = resp.json()
        assert body["error"] == "internal_server_error"
        assert "Simulated unexpected crash" in body["detail"]
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_chat_falls_back_gracefully_when_live_qa_fails(tmp_path: Path, monkeypatch) -> None:
    app = create_app(
        db_path=tmp_path / "live_fallback.db",
        embedder=deterministic_bow_embedder,
        mock_mode=False,
    )

    def _boom_init(*args, **kwargs):
        raise ValueError("Missing or invalid key")

    # Only fail when mock_mode=False; allow fallback QAAgent(mock_mode=True)
    import app.main as main_mod

    orig_qa = main_mod.QAAgent

    def _guarded_qa(*args, **kwargs):
        if not kwargs.get("mock_mode", False):
            return _boom_init(*args, **kwargs)
        return orig_qa(*args, **kwargs)

    monkeypatch.setattr(main_mod, "QAAgent", _guarded_qa)

    with TestClient(app) as client:
        resp = client.post(
            "/api/missions/mission_midnight_patrol/chat",
            json={"question": "Was anyone loitering at the main gate?"},
            headers={"Origin": "http://localhost:3000"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"]
        assert data["source"] == "fallback"
        assert '{"' not in data["answer"]
        assert data["cited_frames"]
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
