"""FastAPI backend for FlytBase Drone Security Analyst Agent."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import tempfile
from typing import Any

import cv2
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from google.genai import errors as genai_errors
from pydantic import Field

from app.index_store import DEFAULT_DB_PATH, EmbedderFn, HybridFrameIndex
from app.orchestrator import (
    open_sqlite_checkpointer,
    resume_mission_pipeline,
    run_mission_pipeline,
    seed_demo_missions,
    simulate_custom_event,
)
from app.qa_agent import DEFAULT_QA_MODEL, QAAgent
from app.schemas import CLOCK_TIME_PATTERN, StrictSchema
from app.vision_agent import DEFAULT_MODEL as DEFAULT_VISION_MODEL
from data.sample_telemetry import generate_sample_telemetry

DEFAULT_ENV_PATH: Path = Path(__file__).resolve().parents[1] / ".env"
logger = logging.getLogger(__name__)


def _cors_headers_for_request(request: Request) -> dict[str, str]:
    """Build explicit CORS headers so error responses never trigger browser Failed to fetch."""
    origin = request.headers.get("origin")
    headers: dict[str, str] = {
        "Access-Control-Allow-Origin": origin or "*",
        "Access-Control-Allow-Methods": "*",
        "Access-Control-Allow-Headers": "*",
    }
    if origin:
        headers["Access-Control-Allow-Credentials"] = "true"
        headers["Vary"] = "Origin"
    return headers


class ChatRequest(StrictSchema):
    """Follow-up Q&A request payload."""

    question: str = Field(min_length=1)


class SimulateEventRequest(StrictSchema):
    """Custom live event injection payload."""

    clock_time: str = Field(pattern=CLOCK_TIME_PATTERN)
    zone: str = Field(min_length=1)
    object_type: str = Field(min_length=1)
    description: str = Field(min_length=1)
    activity: str = Field(min_length=1)
    dwell_duration_sec: float = Field(default=0.0, ge=0.0)


def _resolve_mock_mode(explicit: bool | None) -> bool:
    if explicit is not None:
        return explicit
    load_dotenv(dotenv_path=DEFAULT_ENV_PATH)
    env_mock = os.getenv("MOCK_MODE", "").strip().lower()
    if env_mock in {"1", "true", "yes"}:
        return True
    return not bool(os.getenv("GEMINI_API_KEY", "").strip())


def _probe_video_duration_sec(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Could not open uploaded video file.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 10.0
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0.0
        duration = int(max(3, round(frame_count / fps))) if frame_count > 0 else 60
        return duration
    finally:
        cap.release()


TEST_SUITES_SUMMARY: list[dict[str, Any]] = [
    {
        "suite": "tests/test_schemas.py",
        "milestone": "Milestone 1 — Contracts & Telemetry",
        "cases": 6,
        "verified_behaviors": [
            "Strict Pydantic v2 schemas (extra='forbid', strict=True) reject malformed types and unknown fields",
            "60-second simulated telemetry crosses midnight (23:59:30 -> 00:00:29) across MAIN_GATE, DRIVEWAY, GARAGE",
        ],
    },
    {
        "suite": "tests/test_video_pipeline.py",
        "milestone": "Milestone 2 — Keyframe Gatekeeper & VLM",
        "cases": 4,
        "verified_behaviors": [
            "OpenCV motion gatekeeper reduces redundant frames by >= 40% while capturing truck and gate-person windows",
            "bypass_gatekeeper=True retains all 60 1-FPS frames for benchmarking",
            "VisionAgent enforces strict VisionExtraction JSON schema and exponential-backoff retries",
        ],
    },
    {
        "suite": "tests/test_memory_and_alerts.py",
        "milestone": "Milestone 3 — Episodic Memory & Deterministic Rules",
        "cases": 5,
        "verified_behaviors": [
            "Midnight-safe after-hours detection (22:00:00–05:00:00)",
            "Fuzzy vehicle matching links 'blue Ford F150' to 'blue pickup truck' with deduplicated WARNING alert",
            "Continuous dwell across midnight escalates MAIN_GATE presence from WARNING to CRITICAL loitering",
            "Benign daytime delivery logs cleanly with zero false-positive WARNING/CRITICAL alerts",
        ],
    },
    {
        "suite": "tests/test_index_and_qa.py",
        "milestone": "Milestone 4 — Hybrid SQLite+FAISS & Grounded Q&A",
        "cases": 5,
        "verified_behaviors": [
            "Synonym-aware structured filtering, zone/time-range queries, and thumbnail persistence",
            "Per-mission FAISS isolation, lazy rebuild from SQLite, and Gemini embedder BoW fallback",
            "One-sentence mission summary, CRITICAL-first sorting, and grounded follow-up Q&A with cited frame IDs",
        ],
    },
    {
        "suite": "tests/test_api.py",
        "milestone": "Milestone 5 — FastAPI Orchestrator & Live Simulation",
        "cases": 7,
        "verified_behaviors": [
            "Lifespan startup seeds Midnight Patrol and Daytime Ops demo missions",
            "Hybrid /search handles structured 'truck' and semantic queries",
            "/chat returns grounded answers with graceful fallback & CORS headers on error, and /simulate triggers live CRITICAL midnight loitering",
        ],
    },
]


def create_app(
    *,
    db_path: Path | str | None = None,
    checkpoint_db_path: Path | str | None = None,
    embedder: EmbedderFn | None = None,
    mock_mode: bool | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_db = db_path or os.getenv("MISSIONS_DB_PATH", str(DEFAULT_DB_PATH))
    if checkpoint_db_path is not None:
        resolved_checkpoint_db: Path | str = checkpoint_db_path
    elif os.getenv("CHECKPOINT_DB_PATH"):
        resolved_checkpoint_db = os.environ["CHECKPOINT_DB_PATH"]
    elif str(resolved_db) == ":memory:":
        resolved_checkpoint_db = ":memory:"
    else:
        resolved_checkpoint_db = Path(resolved_db).with_name("checkpoints.db")
    resolved_mock = _resolve_mock_mode(mock_mode)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = HybridFrameIndex(resolved_db, embedder=embedder)
        checkpointer, checkpoint_conn = open_sqlite_checkpointer(resolved_checkpoint_db)
        app.state.index_store = store
        app.state.checkpointer = checkpointer
        app.state.mock_mode = resolved_mock
        seed_demo_missions(store)
        try:
            yield
        finally:
            checkpoint_conn.close()
            store.close()

    app = FastAPI(
        title="FlytBase Drone Security Analyst API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled API error on %s %s: %s",
            request.method,
            request.url.path,
            exc,
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "detail": str(exc) or "An unexpected server error occurred.",
                "path": request.url.path,
            },
            headers=_cors_headers_for_request(request),
        )

    def _get_store(request: Request) -> HybridFrameIndex:
        return request.app.state.index_store

    def _is_mock(request: Request) -> bool:
        return bool(request.app.state.mock_mode)

    @app.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        store = _get_store(request)
        return {
            "status": "ok",
            "models": {
                "vision": DEFAULT_VISION_MODEL,
                "qa": DEFAULT_QA_MODEL,
                "embedding": "deterministic-bow" if store.use_hash_fallback or store._custom_embedder else f"gemini-embedding-001 ({store.embedding_provider})",
            },
            "mock_mode": _is_mock(request),
        }

    @app.get("/api/missions")
    def list_missions(request: Request) -> dict[str, Any]:
        store = _get_store(request)
        return {"missions": store.list_missions()}

    @app.get("/api/missions/{mission_id}")
    def get_mission(mission_id: str, request: Request) -> dict[str, Any]:
        store = _get_store(request)
        overview = store.get_mission_overview(mission_id)
        if overview is None:
            raise HTTPException(status_code=404, detail=f"Mission '{mission_id}' not found.")
        return overview

    @app.get("/api/missions/{mission_id}/search")
    def search_mission(
        mission_id: str,
        request: Request,
        q: str | None = Query(default=None),
        object_type: str | None = Query(default=None),
        zone: str | None = Query(default=None),
        start_sec: float | None = Query(default=None),
        end_sec: float | None = Query(default=None),
        keyword: str | None = Query(default=None),
        top_k: int = Query(default=5, ge=1, le=50),
    ) -> dict[str, Any]:
        store = _get_store(request)
        if store.get_mission_overview(mission_id) is None:
            raise HTTPException(status_code=404, detail=f"Mission '{mission_id}' not found.")

        has_structured = any(
            v is not None for v in (object_type, zone, start_sec, end_sec, keyword)
        )
        has_semantic = bool(q and q.strip())

        if has_semantic and has_structured:
            semantic_hits = store.query_semantic(
                mission_id,
                q or "",
                top_k=max(top_k * 4, 25),
            )
            structured_hits = store.query_structured(
                mission_id,
                object_type=object_type,
                zone=zone,
                start_sec=start_sec,
                end_sec=end_sec,
                keyword=keyword,
            )
            allowed_ids = {f["frame_id"] for f in structured_hits}
            results = [f for f in semantic_hits if f["frame_id"] in allowed_ids][:top_k]
            mode = "hybrid"
        elif has_semantic:
            results = store.query_semantic(mission_id, q or "", top_k=top_k)
            mode = "semantic"
        else:
            results = store.query_structured(
                mission_id,
                object_type=object_type,
                zone=zone,
                start_sec=start_sec,
                end_sec=end_sec,
                keyword=keyword,
            )
            mode = "structured"

        return {
            "mission_id": mission_id,
            "mode": mode,
            "count": len(results),
            "results": results,
        }

    @app.post("/api/missions/{mission_id}/chat")
    def chat_mission(
        mission_id: str,
        payload: ChatRequest,
        request: Request,
    ) -> dict[str, Any]:
        store = _get_store(request)
        if store.get_mission_overview(mission_id) is None:
            raise HTTPException(status_code=404, detail=f"Mission '{mission_id}' not found.")

        try:
            qa = QAAgent(mock_mode=_is_mock(request))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "QAAgent initialization failed (%s); falling back to deterministic mock_mode.",
                exc,
                exc_info=True,
            )
            qa = QAAgent(mock_mode=True)
        return qa.answer_followup(payload.question, mission_id, store)

    @app.post("/api/missions/{mission_id}/simulate")
    def simulate_event(
        mission_id: str,
        payload: SimulateEventRequest,
        request: Request,
    ) -> dict[str, Any]:
        store = _get_store(request)
        if store.get_mission_overview(mission_id) is None:
            raise HTTPException(status_code=404, detail=f"Mission '{mission_id}' not found.")

        return simulate_custom_event(
            mission_id=mission_id,
            clock_time=payload.clock_time,
            zone=payload.zone,
            object_type=payload.object_type,
            description=payload.description,
            activity=payload.activity,
            dwell_duration_sec=payload.dwell_duration_sec,
            index_store=store,
            mock_mode=_is_mock(request),
        )

    @app.post("/api/missions/analyze-video")
    async def analyze_video(
        request: Request,
        file: UploadFile = File(...),
        mission_name: str = Form(default="Uploaded Patrol Clip"),
        bypass_gatekeeper: bool = Form(default=False),
    ) -> dict[str, Any]:
        store = _get_store(request)
        suffix = Path(file.filename or "patrol.mp4").suffix or ".mp4"
        total_bytes = 0

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                tmp.write(chunk)

        if total_bytes == 0:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

        try:
            duration_sec = _probe_video_duration_sec(tmp_path)
            # Pad by +2s so fractional-second uploads never exceed telemetry bounds on the final 1-FPS sample.
            telemetry = generate_sample_telemetry(duration_sec=duration_sec + 2)
            result = run_mission_pipeline(
                tmp_path,
                telemetry,
                mission_name=mission_name,
                bypass_gatekeeper=bypass_gatekeeper,
                mock_mode=_is_mock(request),
                index_store=store,
                checkpointer=request.app.state.checkpointer,
                max_keyframes=None if bypass_gatekeeper else 16,
                vision_max_retries=4,
            )
            return {
                "mission_id": result["mission_id"],
                "thread_id": result["thread_id"],
                "name": result["name"],
                "summary": result["summary"],
                "metrics": result["metrics"],
                "frame_count": len(result["frames"]),
                "alert_count": len(result["alerts"]),
            }
        except genai_errors.APIError as exc:
            status_code = getattr(exc, "code", None)
            if status_code in {429, 500, 502, 503, 504}:
                raise HTTPException(
                    status_code=503,
                    detail="Gemini Vision is temporarily overloaded (high demand). Please retry in a few seconds.",
                ) from exc
            raise
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/api/missions/{thread_id}/resume")
    def resume_mission(thread_id: str, request: Request) -> dict[str, Any]:
        store = _get_store(request)
        try:
            result = resume_mission_pipeline(
                thread_id,
                checkpointer=request.app.state.checkpointer,
                index_store=store,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return {
            "mission_id": result["mission_id"],
            "thread_id": result["thread_id"],
            "name": result["name"],
            "summary": result["summary"],
            "metrics": result["metrics"],
            "frame_count": len(result["frames"]),
            "alert_count": len(result["alerts"]),
            "resumed": result["resumed"],
        }

    @app.get("/api/tests/summary")
    def tests_summary() -> dict[str, Any]:
        total_cases = sum(item["cases"] for item in TEST_SUITES_SUMMARY)
        return {
            "total_suites": len(TEST_SUITES_SUMMARY),
            "total_cases": total_cases,
            "suites": TEST_SUITES_SUMMARY,
        }

    return app


app = create_app()
