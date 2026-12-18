# FlytBase Drone Security Analyst Agent — Architecture & Technical Report

* **Live Dashboard:** https://flytbase-drone-security-agent.vercel.app
* **Live Backend API (Health):** https://flytbase-drone-security-agent-fk6m.onrender.com/api/health
* **Models:** `gemini-3.5-flash-lite` (Vision & Q&A Synthesis) · `gemini-2.5-pro` (Reasoning Query Planner) · `gemini-embedding-001` (768-d FAISS)

---

## 1. Overview & Capabilities

A docked security drone flies recurring perimeter patrols, generating more video frames and telemetry than an operator can review manually. Without stateful reasoning, raw footage becomes passive storage—missing repeat vehicle entries across separate passes and failing to catch after-hours loitering in real time.

The **Drone Security Analyst Agent** turns raw drone video and telemetry into:
1. **Immediate, deterministic threat alerts** with recommended autonomous drone actions (`HOLD_HOVER_ZOOM_AND_ACTIVATE_SPOTLIGHT`, `TRACK_AND_CAPTURE_LICENSE_PLATE`, `HOLD_POSITION_AND_MONITOR`).
2. **Stateful episodic memory & security logs** plus a **one-sentence AI mission briefing**.
3. **Hybrid SQLite + FAISS RAG** exposed over an **official MCP server**, driven by a **reasoning-model query planner** and **LangGraph** stateful workflows with **SQLite checkpointing** and **Langfuse** tracing.

---

## 2. System Architecture

### Core Design Principle: Strict Separation of Concerns
* **VLM = Perception Only:** The Vision-Language Model never decides alert severity and never regenerates telemetry. It receives ground-truth telemetry + recent context and returns strict `VisionExtraction` JSON (`objects`, `activity`, `caption`, `risk_signals`).
* **Python = State & Alert Decisions:** `EpisodicMemoryEngine` resolves cross-frame entity identities and zone dwell durations, while `DeterministicAlertEngine` evaluates transparent, unit-tested Python security rules (zero LLM calls).

### Architecture Flowchart

```mermaid
flowchart TD
    V["Patrol Video (MP4) + 1 Hz Telemetry"] --> MG["motion_gate (OpenCV 1-FPS + absdiff)"]
    subgraph MissionGraph["Mission LangGraph StateGraph (SqliteSaver checkpointer, thread_id)"]
        MG --> VA["vision_analysis (Gemini 3.5 Flash-Lite)"]
        VA --> MU["memory_update (EpisodicMemoryEngine)"]
        MU --> AG["alert_generation (DeterministicAlertEngine)"]
        AG --> IE["index_events (HybridFrameIndex + Summary)"]
    end

    IE --> IDX["HybridFrameIndex (SQLite + per-mission FAISS IndexFlatIP)"]

    subgraph MCP["Official MCP Server (mcp_server.py)"]
        T1["search_events(query, mission_id, k)"]
        T2["get_alerts(mission_id)"]
        T3["get_entity_timeline(entity_id)"]
    end

    T1 & T2 & T3 --> IDX

    subgraph QAGraph["Q&A LangGraph StateGraph (qa_agent.py)"]
        PL["planner (Gemini 2.5 Pro + Thinking -> QueryPlan)"] --> EX["execute_tools (SecurityMCPClient)"]
        EX --> SY["synthesize (Gemini 3.5 Flash-Lite / fallback)"]
    end

    EX <-->|MCP ClientSession| MCP
    MissionGraph -.->|spans| LF["Langfuse Observability"]
    QAGraph -.->|spans| LF
    EX -.->|tool spans| LF
```

### Key Components
1. **LangGraph Mission Orchestrator (`backend/app/orchestrator.py`):** Compiles the 5-node `StateGraph` (`motion_gate -> vision_analysis -> memory_update -> alert_generation -> index_events`) with typed `MissionState` and `SqliteSaver` persistence keyed by `thread_id`, supporting resume via `POST /api/missions/{thread_id}/resume`.
2. **Video Gatekeeper (`backend/app/video_pipeline.py`):** Samples video at 1 FPS, downscales >960px frames, applies Gaussian blur + binary pixel diffing (`cv2.absdiff`), and forwards a frame only when motion exceeds `1.2%` of pixels or a `15s` heartbeat interval elapses.
3. **VLM Perception (`backend/app/vision_agent.py`):** Calls `gemini-3.5-flash-lite` via `google-genai` with `response_json_schema=VisionExtraction.model_json_schema()` and exponential-backoff retries on transient `408/429/5xx` errors.
4. **Episodic Memory & Deterministic Rules (`backend/app/memory_engine.py`, `backend/app/alert_engine.py`):** Normalizes colors and vehicle synonyms (`f150`/`pickup`/`truck` -> `truck`), tracks continuous per-zone person dwell across midnight (`22:00:00–05:00:00`), and fires deduplicated `WARNING`/`CRITICAL` alerts.
5. **Hybrid Index & Official MCP Server (`backend/app/index_store.py`, `backend/app/mcp_server.py`):** Persists frames, alerts, logs, and thumbnails in SQLite alongside per-mission `faiss.IndexFlatIP` indexes (`gemini-embedding-001` at 768 dims with deterministic BoW fallback), exposed via official `mcp` Python SDK tools (`search_events`, `get_alerts`, `get_entity_timeline`).
6. **Reasoning Planner & Grounded Q&A (`backend/app/qa_agent.py`):** Runs a 3-node Q&A `StateGraph` (`planner -> execute_tools -> synthesize`) where `PLANNER_MODEL` (default `gemini-2.5-pro` with `ThinkingConfig`) emits a strict Pydantic `QueryPlan` executed in order via MCP, falling back gracefully on error.
7. **Observability (`backend/app/observability.py`):** Emits hierarchical Langfuse spans for graph runs, nodes, planner generations, and MCP tool calls, operating as a strict no-op when keys are absent.

---

## 3. Tool & Model Choices

| Component | Choice Made | Rationale |
| :--- | :--- | :--- |
| **Agent Orchestration** | LangGraph `StateGraph` + `SqliteSaver` | Explicit typed state transitions, durable per-node SQLite checkpointing, and thread-based resume across interruptions. |
| **Tool Protocol** | Official `mcp` Python SDK (`MCPServer` + `Client`) | Decouples retrieval (`search_events`, `get_alerts`, `get_entity_timeline`) behind standard MCP schemas over stdio or in-memory transport. |
| **Query Planner** | `gemini-2.5-pro` (`ThinkingConfig`) | Separates multi-step tool planning into a reasoning call validated against strict Pydantic `QueryPlan` before executing MCP tools. |
| **Motion Gatekeeper** | OpenCV (`opencv-python-headless`) 1-FPS + `absdiff` | Cuts redundant static frames by **73.33%** locally before touching any paid VLM API. |
| **VLM & Q&A Synthesis** | `gemini-3.5-flash-lite` | Fast structured JSON extraction and grounded synthesis (~6.6s vs >240s observed on `gemini-3.8-flash`). |
| **Alert Logic** | Pure-Python `DeterministicAlertEngine` | Eliminates LLM severity hallucinations and handles midnight clock wrap-around (`23:59:55` -> `00:00:12`) deterministically. |
| **Search & Storage** | SQLite + per-mission `faiss.IndexFlatIP` + `gemini-embedding-001` | Supports exact SQL filtering and semantic cosine search while keeping the production container slim (`< 512 MB` RAM). |
| **Observability** | Langfuse (`langfuse` SDK) | Captures nested traces across graphs, planner calls, and MCP tool invocations with zero overhead when unconfigured. |

---

## 4. Testing & Experimental Benchmarks

### Automated Test Coverage (`pytest`)
All **43 unit and integration tests** pass across 9 suites (`backend/tests/`):
* `tests/test_schemas.py` (**6 cases**): Strict Pydantic v2 validation (`extra="forbid"`, `strict=True`) and 60s midnight-crossing telemetry checks.
* `tests/test_video_pipeline.py` (**4 cases**): OpenCV gatekeeper frame reduction (`>= 40%` target, `73.33%` achieved), `bypass_gatekeeper=True`, strict `VisionExtraction` schema rejection, and `429` exponential-backoff retries.
* `tests/test_memory_and_alerts.py` (**5 cases**): Midnight wrap-around helper, fuzzy repeat-vehicle matching (`blue Ford F150` <-> `blue pickup truck`) with deduplication, continuous dwell escalation (`WARNING` -> `CRITICAL`), dwell reset, and zero false-positive daytime alerts.
* `tests/test_index_and_qa.py` (**5 cases**): Synonym-aware SQL filtering, time-range & zone queries, thumbnail persistence, per-mission FAISS isolation & lazy rebuild, `CRITICAL`-first summaries, and embedder/Q&A fallback.
* `tests/test_api.py` (**7 cases**): Lifespan demo seeding, hybrid `/search`, grounded `/chat`, live `/simulate` `CRITICAL` loitering escalation, `GeminiEmbedder` L2 normalization, global CORS JSON exception handler, and graceful `/chat` fallback.
* `tests/test_langgraph_pipeline.py` (**2 cases**): 5-node `StateGraph` node order (`motion_gate` -> `index_events`) and `run_mission_pipeline` contract preservation.
* `tests/test_checkpointing.py` (**2 cases**): Mid-pipeline interruption + durable SQLite resume producing identical final alerts/logs, plus `POST /api/missions/{thread_id}/resume` and 404 handling.
* `tests/test_mcp_server.py` (**5 cases**): MCP tool registration, `search_events`, `get_alerts`, `get_entity_timeline`, and end-to-end Q&A exclusively via `SecurityMCPClient`.
* `tests/test_planner.py` (**5 cases**): `QueryPlan` schema validation, `PLANNER_MODEL` + `ThinkingConfig` ordered MCP execution, and warning-logged fallback on invalid JSON / schema errors / exceptions.
* `tests/test_monitoring.py` (**2 cases**): Strict no-op behavior when Langfuse keys are missing and nested span emission across graph runs, planner calls, and MCP tool calls.

### Baseline vs. Optimized Benchmark (`backend/run_experiments.py` on 60s `demo_patrol.mp4`)

| Metric | (A) Baseline (1-FPS Naive, Stateless) | (B) Optimized (OpenCV Gatekeeper + Episodic Memory) |
| :--- | :--- | :--- |
| Frames Analyzed (VLM Calls) | 60 | **16** |
| API Calls Saved | 0.0% | **73.33%** |
| Local Pipeline Latency | 422.8 ms | **381.4 ms** |
| Est. End-to-End VLM Latency (@320ms/call) | 19.62 s | **5.50 s** |
| Estimated VLM Cost Reduction | 0.0% | **73.33%** |
| Repeat-Vehicle Recall (`blue Ford F150`) | 0% (Missed — stateless) | **100% (`WARNING` fired once)** |
| Midnight Loitering Detection (`MAIN_GATE`) | 0% (Missed — no dwell state) | **100% (`CRITICAL` + spotlight/zoom)** |

---

## 5. Sample System Outputs

* **Formatted Security Logs:**
  * `Blue Ford F150 spotted at DRIVEWAY, 23:59:38.`
  * `Blue pickup truck spotted at DRIVEWAY, 23:59:58.`
  * `Dark figure near main gate spotted at MAIN_GATE, 00:00:12.`
* **Triggered Alerts & Autonomous Drone Actions:**
  * `[WARNING] REPEAT_VEHICLE_ENTRY` (`DRIVEWAY`, `23:59:58`) — *"Repeat entry: blue Ford F150 spotted 2 times today"* -> **`TRACK_AND_CAPTURE_LICENSE_PLATE`**
  * `[WARNING] AFTER_HOURS_PERIMETER_PRESENCE` (`MAIN_GATE`, `00:00:12`) — *"After-hours person detected in MAIN_GATE at 00:00:12."* -> **`HOLD_POSITION_AND_MONITOR`**
  * `[CRITICAL] AFTER_HOURS_LOITERING` (`MAIN_GATE`, `00:00:22+`) — *"After-hours loitering detected in MAIN_GATE (10.0s+ continuous dwell)."* -> **`HOLD_HOVER_ZOOM_AND_ACTIVATE_SPOTLIGHT`**
* **Grounded Follow-Up Q&A:**
  * Distinguishes **2 distinct visits** across **9 keyframes** and cites clickable frame IDs (`frame_0008`, `frame_0028`, etc.).
