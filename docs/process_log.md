# Engineering & Architecture Changelog

## Core Architecture Decisions
1. **Cost & Latency Gating:** Forwarding every 1-FPS frame to a VLM does not scale — an OpenCV motion + heartbeat keyframe gatekeeper filters static frames locally first (`73.33%` frame reduction on 60s patrol video).
2. **Strict Separation of Concerns:** The VLM handles perception only (strict `VisionExtraction` JSON); deterministic Python rules handle alert severity and midnight wrap-around arithmetic.
3. **Stateful Cross-Frame Memory:** Single-frame captions miss repeat vehicle entries and loitering duration — `EpisodicMemoryEngine` resolves entity aliases and tracks continuous per-zone dwell times.
4. **Hybrid Search & Grounded Q&A:** Operators need exact structured filters (time/zone/object) and natural-language semantic search — `HybridFrameIndex` pairs SQLite with per-mission FAISS `IndexFlatIP`.

---

## v1.0 — Core Pipeline, Episodic Memory & Tactical Dashboard
- **Contracts & Telemetry:** Strict Pydantic v2 models (`extra="forbid"`, `strict=True`) in `schemas.py` and 1 Hz midnight-crossing telemetry (`23:59:30` -> `00:00:29`).
- **Video Gatekeeper & VLM:** OpenCV 1-FPS sampler with 960px downscaling, Gaussian blur + `cv2.absdiff` (`1.2%` motion threshold, `15s` heartbeat), and `gemini-3.5-flash-lite` structured JSON extraction with exponential backoff retries.
- **Episodic Memory & Deterministic Rules:** Vehicle synonym normalization (`f150`/`pickup`/`truck` -> `truck`), dwell-time reset on empty frames or `>20s` gaps, and deduplicated `WARNING`/`CRITICAL` alerting.
- **Hybrid Index & Dashboard:** SQLite + per-mission FAISS (`gemini-embedding-001` at 768 dims with deterministic BoW fallback), Next.js + Tailwind dark-mode dashboard (`TopCommandBar`, `FrameInspector`, `TelemetryHud`, `AlertsTab`, `SearchLogsTab`, `ChatQaTab`, `SimulatorTab`, `BenchmarksTestsTab`, `UploadVideoModal`).
- **Live Hardening:** Fixed CORS headers on global JSON error responses, standardized `DEFAULT_QA_MODEL` on `gemini-3.5-flash-lite` (6.6s vs >240s on `gemini-3.8-flash`), and added burst-spreading (`>= 8s` separation) for distinct visit citations.

---

## v2.0 — LangGraph, Checkpointing, MCP Server, Reasoning Planner & Langfuse
- **LangGraph Orchestration (`orchestrator.py`):** Converted the mission pipeline into a 5-node `StateGraph` (`motion_gate -> vision_analysis -> memory_update -> alert_generation -> index_events`) with typed `MissionState`.
- **Durable Resumable Execution:** Added `langgraph-checkpoint-sqlite` (`SqliteSaver`) keyed by `thread_id`, plus `resume_mission_pipeline` and `POST /api/missions/{thread_id}/resume` to resume interrupted missions from their last checkpoint.
- **Official MCP Server & Client (`mcp_server.py`):** Built an `mcp` Python SDK `MCPServer` exposing `search_events(query, mission_id, k)`, `get_alerts(mission_id)`, and `get_entity_timeline(entity_id)` backed by `HybridFrameIndex`, and routed `QAAgent` retrieval exclusively through `SecurityMCPClient`.
- **Reasoning-Model Query Planner (`qa_agent.py`):** Added a 3-node Q&A `StateGraph` (`planner -> execute_tools -> synthesize`) using `PLANNER_MODEL` (default `gemini-2.5-pro` with `ThinkingConfig`) to produce strict Pydantic-validated `QueryPlan` steps executed in order over MCP, with automatic warning-logged fallback.
- **Observability (`observability.py`):** Added Langfuse tracing spans for mission graph runs/nodes, Q&A graph runs, reasoning planner calls, and MCP tool calls (strict no-op when keys are unconfigured).
