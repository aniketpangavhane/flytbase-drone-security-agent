# FlytBase Drone Security Analyst Agent — Technical Report

> **Submission Artifact:** Export this document to PDF or Google Docs for the Drive report link.

---

## 1. Feature Specification

### Value to a Property Owner
A docked security drone flies predictable perimeter patrols every day, generating far more video frames and telemetry than a human operator can review manually. Without automated reasoning, raw footage becomes passive storage rather than active protection—missing repeat vehicle visits across separate passes and failing to catch after-hours loitering in real time.

The **Drone Security Analyst Agent** turns raw drone video and telemetry into:
1. **Immediate, deterministic threat alerts** (with recommended autonomous drone actions such as spotlight activation or license-plate tracking).
2. **A human-readable security log** and **one-sentence AI mission briefing**.
3. **A searchable frame-by-frame memory** supporting exact filters (time range, zone, object type), semantic vector search, and grounded follow-up Q&A.

### Key Requirements
1. **Multimodal Ingestion & Cost-Efficient Perception:** Sample drone video at 1 FPS, align each frame with ground-truth telemetry (`clock_time`, GPS, altitude, zone, battery, dock status), filter redundant static frames before calling the VLM, and extract structured visual observations.
2. **Cross-Frame Context & Deterministic Alerting:** Track recurring entities across separate sightings (even when described with different phrasing, e.g., `"blue Ford F150"` vs. `"blue pickup truck"`), measure continuous person dwell time across midnight boundaries, and trigger deduplicated `WARNING`/`CRITICAL` alerts via auditable Python rules.
3. **Hybrid Frame Indexing & Grounded Q&A:** Persist every analyzed frame with timestamps and thumbnails so operators can query by time, zone, object, or natural language, receive a one-sentence mission summary, and ask follow-up questions backed by cited frame IDs.

---

## 2. Approach & System Architecture

### Core Design Principle: Strict Separation of Concerns
* **VLM = Perception Only:** The Vision-Language Model never decides alert severity and never regenerates telemetry. It receives ground-truth telemetry + the last 3 captions and returns strict `VisionExtraction` JSON (`objects`, `activity`, `caption`, `risk_signals`).
* **Python = State & Alert Decisions:** `EpisodicMemoryEngine` resolves cross-frame entity identities and zone dwell durations, while `DeterministicAlertEngine` evaluates transparent, unit-tested Python security rules (zero LLM calls).

### Architecture Flowchart

```mermaid
flowchart LR
    V["Patrol Video (MP4)"] --> G["OpenCV 1-FPS Sampler & Motion Gatekeeper"]
    T["Simulated Telemetry (1 Hz JSON)"] --> G
    G -->|"Motion >= 1.2% or 15s Heartbeat (16/60 keyframes)"| VLM["Gemini VLM (gemini-3.5-flash-lite) - Perception Only"]
    VLM -->|"Strict FrameAnalysis JSON"| MEM["EpisodicMemoryEngine (Entity Aliases + Dwell State)"]
    MEM --> RULES["DeterministicAlertEngine (Midnight Wrap + Deduplication)"]
    MEM --> IDX["HybridFrameIndex (SQLite + per-mission FAISS)"]
    RULES --> IDX
    IDX -->|"Top-5 Semantic + Episodic Context"| QA["QAAgent (1-Sentence Summary + Grounded Chat)"]
    IDX --> UI["Next.js Command Center Dashboard"]
    RULES --> UI
    QA --> UI
```

### Key Pipeline Stages
1. **Video Gatekeeper (`backend/app/video_pipeline.py`):** Samples video at 1 FPS, applies Gaussian blur + binary pixel diffing (`cv2.absdiff`), and forwards a frame only when motion exceeds `1.2%` of pixels or a `15s` heartbeat interval elapses.
2. **VLM Perception (`backend/app/vision_agent.py`):** Calls `gemini-3.5-flash-lite` via `google-genai` with `response_mime_type="application/json"` and `response_json_schema=VisionExtraction.model_json_schema()`, plus exponential-backoff retries on transient `408/429/5xx` errors.
3. **Episodic Memory (`backend/app/memory_engine.py`):** Normalizes colors and vehicle synonyms (`f150`/`pickup`/`truck` → `truck`), increments `visit_count` when sightings are separated by `revisit_gap_sec = 8.0s`, and tracks continuous per-zone person dwell time (resetting on empty frames or `> 20s` gaps).
4. **Deterministic Rules (`backend/app/alert_engine.py`):**
   * `AFTER_HOURS_PERIMETER_PRESENCE` (`WARNING`): Person in `MAIN_GATE` or `RESTRICTED_PERIMETER` during `22:00:00–05:00:00` → `HOLD_POSITION_AND_MONITOR`.
   * `AFTER_HOURS_LOITERING` (`CRITICAL`): Same person remains continuously for `>= 10.0s` → `HOLD_HOVER_ZOOM_AND_ACTIVATE_SPOTLIGHT`.
   * `REPEAT_VEHICLE_ENTRY` (`WARNING`): Same vehicle entity reaches `visit_count >= 2` → `TRACK_AND_CAPTURE_LICENSE_PLATE`.
5. **Hybrid Index & Q&A (`backend/app/index_store.py`, `backend/app/qa_agent.py`):** Stores structured metadata, logs, alerts, and JPEG thumbnails in SQLite (`missions`, `frames`, `alerts` tables) alongside per-mission `faiss.IndexFlatIP` vector indexes (`gemini-embedding-001` at 768 dims, L2-normalized, with deterministic feature-hashing fallback). `QAAgent` injects episodic visit summaries into the prompt and spreads FAISS citations across distinct event bursts (`>= 8s` apart).

---

## 3. Assumptions
* **Synthetic Patrol Dataset:** Because real docked-drone security footage is proprietary, I generated a deterministic 60-second `640×360` `@10 FPS` synthetic patrol MP4 (`demo_patrol.mp4`) synced to 1 Hz telemetry crossing midnight (`23:59:30` → `00:00:29`) across `MAIN_GATE`, `DRIVEWAY`, and `GARAGE`.
* **After-Hours Window & Zones:** Nighttime perimeter hours are defined as `22:00:00` to `05:00:00` (with explicit midnight wrap-around math), and `MAIN_GATE` and `RESTRICTED_PERIMETER` are designated sensitive zones.
* **Single-Property Coordinate Frame:** Telemetry coordinates simulate a small property perimeter (`37.7749°N, 122.4194°W` vicinity) with realistic takeoff (`TAKING_OFF`), cruise (`IN_FLIGHT`), and return (`RETURNING`) phases.
* **Resilient Cloud Fallbacks:** If `GEMINI_API_KEY` is rate-limited or offline during embeddings or Q&A, `HybridFrameIndex` falls back to a 128-dim synonym-expanded feature-hashing embedder and `QAAgent` falls back to an intent-aware grounded template response—never returning a 500 or raw JSON to the UI.

---

## 4. Tool & Model Choices

| Component | Choice Made | Why Chosen Over Alternatives |
| :--- | :--- | :--- |
| **Motion Gatekeeper** | OpenCV (`opencv-python-headless`) 1-FPS + `absdiff` | Cuts redundant static frames by **73.33%** locally in `< 400 ms` before touching any paid VLM API. |
| **VLM & Q&A Model** | `gemini-3.5-flash-lite` | Supports native multimodal JPEG + strict JSON Schema (`VisionExtraction`). Empirically benchmarked on our API key at **6.60s** for live Q&A vs. **252s (4m12s)** on `gemini-3.8-flash`, preventing HTTP/browser timeouts. Unlike CLIP/BLIP, it extracts multi-object descriptions, activities, and captions in one pass. |
| **Alert Logic** | Pure-Python `DeterministicAlertEngine` | LLMs hallucinate severity and struggle with midnight clock wrap-around (`23:59:55` → `00:00:12`). Pure Python is 100% auditable, fast, and unit-testable. |
| **Search & Storage** | SQLite + per-mission `faiss.IndexFlatIP` + `gemini-embedding-001` (768-d) | Gives exact SQL filtering (zone, time range, object type) AND cosine semantic search in one lightweight store. Using `gemini-embedding-001` instead of local PyTorch `sentence-transformers` keeps the production Docker image slim (`< 512 MB` RAM). |
| **Frontend** | Next.js (App Router) + Tailwind CSS | Fast dark-mode command center with interactive keyframe scrubber, 3-zone property grid, live event simulator, and grounded citation links. |

---

## 5. Testing & Experimental Benchmarks

### Automated Test Coverage (`pytest`)
All **27 unit and integration tests** pass across 5 suites (`backend/tests/`):
* `tests/test_schemas.py` (**6 cases**): Strict Pydantic v2 validation (`extra="forbid"`, `strict=True`) and 60s midnight-crossing telemetry checks.
* `tests/test_video_pipeline.py` (**4 cases**): OpenCV gatekeeper frame reduction (`>= 40%` target, `73.33%` achieved), `bypass_gatekeeper=True` mode, strict `VisionExtraction` schema rejection, and `429` exponential-backoff retries.
* `tests/test_memory_and_alerts.py` (**5 cases**): Midnight wrap-around helper, fuzzy repeat-vehicle matching (`blue Ford F150` ↔ `blue pickup truck`) with deduplication, continuous dwell escalation (`WARNING` → `CRITICAL` across `23:59:55` → `00:00:12`), dwell reset on empty frames/gaps, and zero false-positive alerts on benign daytime deliveries.
* `tests/test_index_and_qa.py` (**5 cases**): Synonym-aware SQL filtering, time-range & zone queries, thumbnail persistence, per-mission FAISS isolation & lazy rebuild from SQLite, `CRITICAL`-first summary sorting, and embedder/Q&A fallback on `429` errors.
* `tests/test_api.py` (**7 cases**): Lifespan demo seeding, hybrid `/search`, grounded `/chat`, live `/simulate` `CRITICAL` loitering escalation, `GeminiEmbedder` L2 normalization, global CORS JSON exception handler, and graceful `/chat` fallback.

### Baseline vs. Optimized Benchmark (`backend/run_experiments.py` on 60s `demo_patrol.mp4`)

| Metric | (A) Baseline (1-FPS Naive, Stateless) | (B) Optimized (OpenCV Gatekeeper + Episodic Memory) |
| :--- | :--- | :--- |
| Frames Analyzed (VLM Calls) | 60 | **16** |
| API Calls Saved | 0.0% | **73.33%** |
| Local Pipeline Latency | 484.2 ms | **367.7 ms** |
| Est. End-to-End VLM Latency (@320ms/call) | 19.68 s | **5.49 s** |
| Estimated VLM Cost Reduction | 0.0% | **73.33%** |
| Repeat-Vehicle Recall (`blue Ford F150`) | 0% (Missed — stateless) | **100% (`WARNING` fired once)** |
| Midnight Loitering Detection (`MAIN_GATE`) | 0% (Missed — no dwell state) | **100% (`CRITICAL` + spotlight/zoom)** |

### Dynamic & Emergency Scenario Testing
* **Daytime Routine Operations (`mission_daytime_ops`):** White delivery van at `12:00:08` in `DRIVEWAY` logs cleanly with **0 alerts**.
* **Live Simulator (`POST /api/missions/{id}/simulate`):** Operators can inject custom events (e.g., `00:00:15`, `MAIN_GATE`, `person`, `dwell_duration_sec=15`) and immediately observe new log lines, `CRITICAL` escalation, and updated summary/index state.

---

## 6. Sample System Outputs

* **Formatted Security Logs:**
  * `Blue Ford F150 spotted at DRIVEWAY, 23:59:38.`
  * `Blue pickup truck spotted at DRIVEWAY, 23:59:58.`
  * `Dark figure near main gate spotted at MAIN_GATE, 00:00:12.`
* **Triggered Alerts & Autonomous Drone Actions:**
  * `[WARNING] REPEAT_VEHICLE_ENTRY` (`DRIVEWAY`, `23:59:58`) — *"Repeat entry: blue Ford F150 spotted 2 times today"* → **`TRACK_AND_CAPTURE_LICENSE_PLATE`**
  * `[WARNING] AFTER_HOURS_PERIMETER_PRESENCE` (`MAIN_GATE`, `00:00:12`) — *"After-hours person detected in MAIN_GATE at 00:00:12."* → **`HOLD_POSITION_AND_MONITOR`**
  * `[CRITICAL] AFTER_HOURS_LOITERING` (`MAIN_GATE`, `00:00:22+`) — *"After-hours loitering detected in MAIN_GATE (10.0s+ continuous dwell)."* → **`HOLD_HOVER_ZOOM_AND_ACTIVATE_SPOTLIGHT`**
* **Grounded Follow-Up Q&A Example:**
  * *Question:* `"How many times did the blue truck appear?"`
  * *Answer:* Distinguishes **2 distinct visits** across **9 keyframes** (first crossing at `23:59:38` in `DRIVEWAY`, second crossing at `23:59:58`), citing clickable frame IDs (`frame_0008`, `frame_0028`, etc.).

---

## 7. AI Tool Usage & Engineering Process

### Pre-Prompt Architecture Thinking
Before writing code, I decomposed the problem around four failure modes:
1. **VLM Cost/Latency:** Sending every frame to a VLM doesn't scale → gate frames locally with OpenCV first.
2. **LLM Alert Unreliability:** LLMs hallucinate severity and fail midnight time arithmetic → isolate the VLM to strict perception JSON and run deterministic Python alert rules.
3. **Stateless Context Blindness:** Per-frame captions miss repeat visits and loitering → add a stateful episodic memory layer.
4. **Dual Search Needs:** Operators need exact SQL filters AND fuzzy natural-language retrieval → combine SQLite + FAISS.

### How AI Tools Helped (with Concrete Prompts & Human Fixes)
* **First Prompt & Guardrails (`AGENTS.md`):** I codified strict engineering rules upfront (`Separation of Concerns`, Pydantic v2 strict contracts, `pytest` per milestone, no hardcoded keys) and built incrementally across 6 milestones.
* **Representative Prompts Used:**
  * *Milestone 1–2:* `"Define strict Pydantic v2 schemas (TelemetryPacket, DetectedObject, FrameAnalysis, SecurityAlert), a 60s midnight-crossing telemetry generator, and an OpenCV 1-FPS motion gatekeeper that cuts >=40% of static frames while preserving event windows."`
  * *Milestone 3:* `"Build EpisodicMemoryEngine for cross-frame vehicle alias resolution and zone dwell-time tracking, plus DeterministicAlertEngine with midnight wrap-around and deduplication."`
  * *Milestone 6:* `"Audit the FastAPI + Next.js implementation against every FlytBase assignment requirement and fix any discrepancies."`
* **Key Bugs Caught & Fixed Through Human Review:**
  1. **Synonym Gap:** `"blue Ford F150"` doesn't literally contain `"truck"` and failed to match `"blue pickup truck"` → added `VEHICLE_SYNONYMS` (`f150`/`pickup`/`truck` → `truck`) in `memory_engine.py`.
  2. **CORS & Q&A Latency Failure:** Live `/chat` triggered browser `Failed to fetch` when an unhandled 500 bypassed CORS headers and `gemini-3.8-flash` took >4 minutes on our API key → added a global CORS-aware JSON exception handler in `main.py`, removed deprecated sampling parameters, and standardized on `gemini-3.5-flash-lite` (6.60s).
  3. **Citation & Visit-Count Confusion:** Initial Q&A confused total keyframes (`9`) with distinct visits (`2`) and packed all top-K results from the first crossing → injected Episodic Memory visit summaries into the Q&A prompt and added burst spreading (`>= 8s` separation) in `index_store.py`.
  4. **Audit Verification Fixes:** Exposed `start_sec`/`end_sec` time-range inputs in `SearchLogsTab.tsx`, synced hardcoded UI test/benchmark figures (`27` tests, `484.2 ms` / `367.7 ms`), and padded uploaded video telemetry by `+2s` so fractional-second clips never fail `_match_telemetry`.

---

## 8. New Tools Learned & Next Steps

### New Tools Explored
* **`google-genai` Structured Outputs:** Using `response_json_schema=VisionExtraction.model_json_schema()` to enforce Pydantic v2 schemas directly at generation time.
* **`faiss-cpu` Hybrid Indexing:** Combining per-mission `IndexFlatIP` cosine similarity with SQLite relational filtering and lazy cold-start rebuilds.
* **Next.js 16 App Router + Tailwind v4:** Building a responsive dark-mode telemetry HUD and interactive timeline scrubber.

### Next Steps (With More Time)
1. **Safety Telemetry Rules:** Extend `DeterministicAlertEngine` with drone health rules (`LOW_BATTERY_RETURN_TO_DOCK` on `battery_pct <= 20%`, altitude-ceiling violations, dock disconnect faults).
2. **Real-Time RTSP / WebRTC Stream Ingestion:** Replace batch MP4 upload with an async frame buffer consuming live docked-drone RTSP feeds and WebSocket alert push.
3. **License-Plate & Re-ID Crop Pipeline:** Run targeted high-res crop zoom/OCR on vehicles triggering `REPEAT_VEHICLE_ENTRY` for higher-confidence plate tracking across days.
4. **Multi-Drone / Multi-Day Persistence:** Move from single-container SQLite to Postgres + `pgvector` so entity histories persist across weeks of daily patrols.
