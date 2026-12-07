# FlytBase Drone Security Analyst Agent

Autonomous docked-drone perimeter security prototype combining an **OpenCV motion keyframe gatekeeper**, **Gemini VLM structured perception**, **stateful cross-frame episodic memory**, **deterministic Python security alerting**, **hybrid SQLite + FAISS indexing**, and a **Next.js tactical dashboard**.

---

## Repository Structure

```text
├── AGENTS.md                        # Engineering & separation-of-concerns rules
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI routes, lifespan seeding, CORS error handler
│   │   ├── orchestrator.py          # End-to-end mission pipeline & live event simulator
│   │   ├── video_pipeline.py        # OpenCV 1-FPS sampler + motion/heartbeat gatekeeper
│   │   ├── vision_agent.py          # Gemini VLM perception (strict VisionExtraction JSON)
│   │   ├── memory_engine.py         # Cross-frame entity alias resolution & dwell tracking
│   │   ├── alert_engine.py          # Pure-Python deterministic security rules
│   │   ├── index_store.py           # SQLite + per-mission FAISS IndexFlatIP hybrid store
│   │   ├── qa_agent.py              # One-sentence AI summary + grounded Q&A agent
│   │   └── schemas.py               # Strict Pydantic v2 data contracts
│   ├── data/
│   │   ├── create_demo_video.py     # Generates 60s synthetic demo_patrol.mp4
│   │   └── sample_telemetry.py      # Generates 1 Hz midnight-crossing telemetry
│   ├── tests/                       # 27 unit & integration tests (5 pytest suites)
│   ├── Dockerfile                   # <512 MB production container
│   ├── requirements.txt             # Full local dev + test dependencies
│   ├── requirements-prod.txt        # Slim production dependencies (no PyTorch)
│   └── run_experiments.py           # Baseline vs. Optimized benchmark script
├── docs/
│   ├── technical_report.md          # Submission report (export to PDF / Google Doc)
│   ├── video_walkthrough_script.md  # 5–8 min walkthrough script (80% demo / 20% process)
│   ├── process_log.md               # Chronological build & bug-fix log
│   └── experiment_results.md        # Measured benchmark metrics
└── frontend/                        # Next.js (App Router) + Tailwind CSS dashboard
```

---

## Local Development

### 1. Backend (FastAPI)

```powershell
cd backend
.\venv\Scripts\activate
# Ensure backend/.env contains: GEMINI_API_KEY=your_key_here
uvicorn app.main:app --reload --port 8000
```

Run tests and benchmark:

```powershell
cd backend
.\venv\Scripts\python.exe -m pytest -v
.\venv\Scripts\python.exe run_experiments.py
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

## Cloud Deployment Guide

### Backend (Render / Railway / Cloud Run via `backend/Dockerfile`)
1. Root directory: `backend` (uses `backend/Dockerfile` and `backend/requirements-prod.txt`).
2. Environment variable: `GEMINI_API_KEY=<your_api_key>`.
3. Health check path: `/api/health`.
4. Note: On startup, `seed_demo_missions` automatically generates `demo_patrol.mp4` and seeds `mission_midnight_patrol` and `mission_daytime_ops` if the SQLite DB is empty.

### Frontend (Vercel)
1. Root directory: `frontend`.
2. Environment variable: `NEXT_PUBLIC_API_URL=https://<your-deployed-backend-domain>`.
3. Deploy and verify the live dashboard connects cleanly and shows `API Online (Live Gemini)` in the top bar.
