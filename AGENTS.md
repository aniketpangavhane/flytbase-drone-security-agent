# FlytBase Drone Security Analyst Agent — Engineering Rules

## Tech Stack & Models
- Backend: Python 3.11+, FastAPI, Pydantic v2, LangGraph (`langgraph`, `langgraph-checkpoint-sqlite`), official `mcp` Python SDK, Langfuse (`langfuse`), OpenCV (`opencv-python-headless`), SQLite, FAISS (`faiss-cpu`), `google-genai`.
- Gemini Models: Use `gemini-3.5-flash-lite` for fast keyframe vision extraction as well as summaries and follow-up Q&A synthesis (benchmarked at ~6.6s vs >240s on `gemini-3.8-flash` for this API key); use `PLANNER_MODEL` (default `gemini-2.5-pro` with thinking) for Q&A query planning.
- Frontend: Next.js (App Router) + Tailwind CSS.

## Core Design Rules
1. Separation of Concerns: The VLM handles PERCEPTION ONLY (returning strict Pydantic JSON). Deterministic Python rules handle ALERT DECISIONS (never let the LLM decide alert severity directly).
2. Keep every module small, clean, and unit-testable with `pytest`.
3. Never hardcode API keys; always load `GEMINI_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and model/DB env vars from `backend/.env` (see `backend/.env.example`).

## Workflow Rules
- Always show a brief 3-5 bullet implementation plan BEFORE creating or editing files.
- Never touch unrelated files.
- After finishing a milestone, give one terminal command to verify it works.