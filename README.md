# FlytBase Drone Security Analyst Agent

Autonomous docked-drone perimeter security agent combining a **LangGraph stateful mission pipeline** with **SQLite checkpointing & resume**, an **OpenCV motion keyframe gatekeeper**, **Gemini VLM structured perception**, **stateful cross-frame episodic memory**, **deterministic Python security alerting**, **hybrid SQLite + FAISS RAG**, an **official MCP server & client**, a **Gemini 2.5 Pro reasoning planner**, **Langfuse execution monitoring**, and a **Next.js tactical dashboard**.

---

## Architecture

```mermaid
flowchart TD
    subgraph Mission["Mission Analysis LangGraph (SqliteSaver checkpointer, thread_id)"]
        MG["motion_gate<br/>(video_pipeline.py)"] --> VA["vision_analysis<br/>(vision_agent.py)"]
        VA --> MU["memory_update<br/>(memory_engine.py)"]
        MU --> AG["alert_generation<br/>(alert_engine.py)"]
        AG --> IE["index_events<br/>(index_store.py + qa_agent.py)"]
    end

    subgraph QA["Follow-up Q&A LangGraph (qa_agent.py)"]
        PL["planner<br/>(Gemini 2.5 Pro + Thinking -> QueryPlan)"] --> EX["execute_tools<br/>(SecurityMCPClient)"]
        EX --> SY["synthesize<br/>(Gemini 3.5 Flash-Lite / fallback)"]
    end

    subgraph MCP["Official MCP Server (mcp_server.py)"]
        T1["search_events(query, mission_id, k)"]
        T2["get_alerts(mission_id)"]
        T3["get_entity_timeline(entity_id)"]
    end

    IDX["HybridFrameIndex<br/>(SQLite + per-mission FAISS IndexFlatIP)"]
    LF["Langfuse Observability<br/>(observability.py — no-op if keys missing)"]

    IE --> IDX
    EX <-->|MCP ClientSession| MCP
    T1 & T2 & T3 --> IDX
    Mission -.->|graph & node spans| LF
    QA -.->|graph & planner spans| LF
    EX -.->|MCP tool spans| LF
```

---

## Repository Structure

```text
├── AGENTS.md                        # Engineering & separation-of-concerns rules
├── backend/
│   ├── .env.example                 # Template env vars (Gemini, planner, DBs, Langfuse)
│   ├── app/
│   │   ├── main.py                  # FastAPI routes, lifespan seeding, checkpoint resume API
│   │   ├── orchestrator.py          # 5-node LangGraph StateGraph + SqliteSaver checkpointer
│   │   ├── video_pipeline.py        # OpenCV 1-FPS sampler + motion/heartbeat gatekeeper
│   │   ├── vision_agent.py          # Gemini VLM perception (strict VisionExtraction JSON)
│   │   ├── memory_engine.py         # Cross-frame entity alias resolution & dwell tracking
│   │   ├── alert_engine.py          # Pure-Python deterministic security rules
│   │   ├── index_store.py           # SQLite + per-mission FAISS IndexFlatIP hybrid store
│   │   ├── mcp_server.py            # Official MCP SDK server & SecurityMCPClient
│   │   ├── qa_agent.py              # Reasoning planner + MCP-grounded Q&A LangGraph
│   │   ├── observability.py         # Langfuse tracing wrapper (strict no-op without keys)
│   │   └── schemas.py               # Strict Pydantic v2 contracts (incl. QueryPlan)
│   ├── data/
│   │   ├── create_demo_video.py     # Generates 60s synthetic demo_patrol.mp4
│   │   └── sample_telemetry.py      # Generates 1 Hz midnight-crossing telemetry
│   ├── tests/                       # 43 unit & integration tests (9 pytest files)
│   ├── Dockerfile                   # <512 MB production container
│   ├── requirements.txt             # Full local dev + test dependencies
│   ├── requirements-prod.txt        # Slim production dependencies
│   └── run_experiments.py           # Baseline vs. Optimized benchmark script
├── docs/
│   ├── technical_report.md
│   ├── process_log.md
│   └── experiment_results.md
└── frontend/                        # Next.js (App Router) + Tailwind CSS dashboard
```

---

## How to Run

### 1. Backend (FastAPI)

```powershell
cd backend
copy .env.example .env
# Edit backend/.env and set GEMINI_API_KEY (and optional LANGFUSE_* keys)
.\venv\Scripts\activate
uvicorn app.main:app --reload --port 8000
```

Optional standalone MCP server over stdio:

```powershell
cd backend
.\venv\Scripts\python.exe -m app.mcp_server
```

### 2. Frontend (Next.js)

```powershell
cd frontend
npm install
# Ensure frontend/.env.local contains: NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
npm run dev
```

Open `http://localhost:3000`.

---

## How to Resume an Interrupted Mission

Every mission pipeline run executed via `run_mission_pipeline` or `POST /api/missions/analyze-video` is assigned a `thread_id` and checkpointed node-by-node in SQLite (`SqliteSaver` at `CHECKPOINT_DB_PATH`, defaulting to `backend/data/checkpoints.db`).

1. Start or inspect a mission run and note its `thread_id` (returned by `POST /api/missions/analyze-video` as `"thread_id"`).
2. If a run is interrupted mid-graph (e.g., via `interrupt_before` or process restart), resume from the last checkpoint via HTTP:

```powershell
curl -X POST http://127.0.0.1:8000/api/missions/<thread_id>/resume
```

Or in Python via [orchestrator.py](backend/app/orchestrator.py):

```python
from app.orchestrator import open_sqlite_checkpointer, resume_mission_pipeline

checkpointer, conn = open_sqlite_checkpointer("data/checkpoints.db")
resumed = resume_mission_pipeline("<thread_id>", checkpointer=checkpointer, index_store=store)
```

---

## How to Run Tests

```powershell
cd backend
.\venv\Scripts\python.exe -m pytest -v
```

Run the baseline vs. optimized video pipeline benchmark:

```powershell
cd backend
.\venv\Scripts\python.exe run_experiments.py
```

---

## Monitoring & Viewing Traces (Langfuse)

Langfuse tracing is implemented in [observability.py](backend/app/observability.py) and operates as a strict no-op when keys are omitted.

1. Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST` (default `https://cloud.langfuse.com`) in `backend/.env`.
2. Run any mission analysis (`POST /api/missions/analyze-video`), mission resume (`POST /api/missions/{thread_id}/resume`), or Q&A query (`POST /api/missions/{mission_id}/chat`).
3. Open your Langfuse project dashboard -> **Traces** to inspect nested spans for:
   - `mission_graph_run` / `mission_graph_resume` (`node.motion_gate`, `node.vision_analysis`, `node.memory_update`, `node.alert_generation`, `node.index_events`)
   - `qa_graph_run`
   - `qa_planner` (reasoning model plan generation)
   - `mcp.search_events`, `mcp.get_alerts`, `mcp.get_entity_timeline`

---

## Cloud Deployment Guide

### Backend (Render / Railway / Cloud Run via `backend/Dockerfile`)
1. Root directory: `backend` (uses `backend/Dockerfile` and `backend/requirements-prod.txt`).
2. Environment variables: `GEMINI_API_KEY=<your_api_key>` (plus optional `PLANNER_MODEL`, `CHECKPOINT_DB_PATH`, and `LANGFUSE_*` keys).
3. Health check path: `/api/health`.
4. On startup, `seed_demo_missions` automatically generates `demo_patrol.mp4` and seeds `mission_midnight_patrol` and `mission_daytime_ops` if the SQLite DB is empty.

### Frontend (Vercel)
1. Root directory: `frontend`.
2. Environment variable: `NEXT_PUBLIC_API_URL=https://<your-deployed-backend-domain>`.
3. Deploy and verify the live dashboard connects cleanly and shows `API Online (Live Gemini)` in the top bar.
