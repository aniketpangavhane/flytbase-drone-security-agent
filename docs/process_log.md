# FlytBase Assignment — Engineering & AI Process Log

## Pre-Prompt Architecture Thinking (Before Writing Any Code)
1. Cost/Latency Bottleneck: Sending every video frame to a VLM is too expensive -> build an OpenCV motion keyframe gatekeeper first.
2. Alert Reliability: LLMs hallucinate severity and break on time math -> keep VLM strictly on perception (structured JSON) and run deterministic Python rules for alerts.
3. Cross-Video Context: Single-frame captions miss repeat vehicles and loitering -> add a stateful Entity & Dwell-Time Memory engine.
4. Search & Q&A: Need exact filters (time/zone/object) AND natural-language queries -> hybrid SQLite + FAISS index.

Milestone 1 complete — strict Pydantic v2 schemas (extra="forbid") + 60s midnight-crossing telemetry verified (6/6 tests passing).

Milestone 2 complete — OpenCV motion gatekeeper achieved 73.33% frame reduction (44/60 skipped) on demo_patrol.mp4 while capturing all vehicle/gate windows; google-genai structured output (VisionExtraction -> FrameAnalysis) verified.

## Milestone 3 — Stateful Episodic Memory & Deterministic Alert Rules
- Built `memory_engine.py` (cross-frame entity tracking + zone person dwell-time calculation) and `alert_engine.py` (pure-Python deterministic security rules + midnight wrap-around helper + drone action recommendations).
- **Human Review / Adjustments Made:**
  1. Caught that `"blue Ford F150"` does not literally contain the word `"truck"`, which would miss matching `"blue pickup truck"` -> added a vehicle synonym normalization map (`f150`/`pickup`/`truck` -> `truck`).
  2. Added dwell-time reset when a person leaves a zone (or gap > 20s) so separate visits never falsely trigger loitering.
  3. Keyed alert deduplication by `(rule_triggered, target_key)` so an early `WARNING` cleanly escalates to `CRITICAL` once loitering crosses the threshold.
- Result: 15/15 total unit tests passing in 2.59s (including midnight rollover, repeat vehicle without spam, and benign daytime delivery).

## Milestone 4 — Hybrid Frame Index (SQLite + FAISS) + Summary & Q&A
- Built `index_store.py` (SQLite structured storage + per-mission FAISS cosine-similarity index) and `qa_agent.py` (`gemini-3.5-flash-lite` for 1-sentence mission summaries and grounded follow-up Q&A).
- **Human Review / Adjustments Made:**
  1. Isolated FAISS indexes per `mission_id` and added automatic lazy rebuild from SQLite on server restart so pre-cached missions remain searchable after cold starts.
  2. Made structured object search case-insensitive across `object_type`, `description`, and `caption` so queries like "truck" reliably match "blue Ford F150 pickup".
  3. Added optional `frame_thumbnail_b64` storage so the frontend can display frame previews without re-reading raw video files.
- Result: 18/18 total unit tests passing in 2.39s.


## Milestone 5 — FastAPI Orchestrator, Cloud Embeddings & Benchmark
- Wired end-to-end orchestrator, FastAPI routes, live event simulator, and startup seeding for 2 pre-cached missions (`mission_midnight_patrol` and `mission_daytime_ops`).
- Added `gemini-embedding-001` (`output_dimensionality=768`, L2-normalized for `faiss.IndexFlatIP`) with local fallback to keep production container RAM well under 512 MB (avoiding heavy PyTorch runtime bloat).
- **Benchmark Proof (`run_experiments.py` on 60s `demo_patrol.mp4`):**
  - VLM calls dropped 60 -> 16 (**73.33% API cost reduction**); est. E2E latency dropped **19.68s -> 5.49s**.
  - Repeat-vehicle recall & midnight loitering detection jumped from **0% (stateless baseline)** to **100% (stateful optimized)**.


  ## Milestone 6 — Tactical Command Center UI & Live QA Hardening
- Built dark-mode Next.js + Tailwind CSS Command Center (`TopCommandBar`, `FrameInspector`, `TelemetryHud` + 3-Zone Grid, `AlertsTab`, `SearchLogsTab`, `ChatQaTab`, `SimulatorTab`, `BenchmarksTestsTab`, and `UploadVideoModal`).
- **Live Bugs Caught & Fixed:**
  1. Diagnosed `Failed to fetch` on `/chat` as an unhandled 500 skipping CORS headers caused by high-latency/unavailable Q&A model settings (`gemini-3.8-flash` took 4m12s on live smoke test vs. 6.60s on `gemini-3.5-flash-lite`) -> standardized `DEFAULT_QA_MODEL` on `gemini-3.5-flash-lite`, removed deprecated sampling params, and added structured JSON exception handling.
  2. Fixed Q&A confusing raw keyframes (`9`) with distinct visits (`2`) and missing visit #1 in top-K citations -> injected Episodic Memory visit summaries into the prompt and spread citations across distinct visits.
  3. Sorted alerts by severity (`CRITICAL` -> `WARNING` -> `INFO`) before generating the 1-sentence AI summary so midnight loitering is always highlighted first.
  4. Created `backend/requirements-prod.txt` (excluding PyTorch/`sentence-transformers`) and `backend/Dockerfile` for <512 MB cloud deployment.