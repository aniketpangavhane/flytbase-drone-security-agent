# Video Walkthrough Script (6–7 Minutes, Own Voice)

> **Target Split (per assignment rubric):** ~80% Live Deployed Demo (~5 min) · ~20% Process & Prompts (~1.5 min)
> **Requirement:** Record with your own microphone voiceover (videos without voiceover are rejected).

---

## Part 1: Live Deployed Demo (~80% — 0:00 to 5:15)

### 0:00 – 0:40 | Hook & Overview (Top Command Bar)
* Show the **deployed live URL** in the browser (`API Online (Live Gemini)` badge visible).
* Point out the 4 KPI cards on `Midnight Perimeter Patrol (Demo)`:
  * `60` frames sampled at 1 FPS → only `16` keyframes sent to Gemini (**73.3% API cost saved** via OpenCV motion gatekeeper).
  * Highlight the **1-sentence AI Mission Summary** banner summarizing the `CRITICAL` loitering and `WARNING` repeat truck first.

### 0:40 – 1:45 | Frame Inspector & 3-Zone Telemetry HUD
* Scrub through keyframes in the **Visual Frame Inspector**:
  * Click `t=8s` (`23:59:38`): show the `"blue Ford F150"` in `DRIVEWAY` + live Telemetry HUD (coordinates, altitude, battery, `IN_FLIGHT`).
  * Click `t=28s` (`23:59:58`): show `"blue pickup truck"` returning — explain how `EpisodicMemoryEngine` links `"Ford F150"` and `"pickup truck"` to the same entity (`visit_count = 2`).
  * Click `t=42s–54s` (`00:00:12+`): show the dark figure at `MAIN_GATE` — note the `MAIN_GATE` card in the **3-Zone Property Grid** turning `CRITICAL` rose.

### 1:45 – 2:40 | Deterministic Alerts & Autonomous Drone Actions (`Alerts & Actions` tab)
* Explain the core architectural rule: **VLM = perception only; deterministic Python = alert decisions**.
* Show the 3 deduplicated alerts:
  1. `WARNING` `REPEAT_VEHICLE_ENTRY` → `TRACK_AND_CAPTURE_LICENSE_PLATE`
  2. `WARNING` `AFTER_HOURS_PERIMETER_PRESENCE` → `HOLD_POSITION_AND_MONITOR`
  3. `CRITICAL` `AFTER_HOURS_LOITERING` → `HOLD_HOVER_ZOOM_AND_ACTIVATE_SPOTLIGHT`
* Click a `frame_id` pill on an alert to jump straight to that evidence frame.
* Briefly switch the top mission dropdown to **Daytime Routine Operations** (`12:00` delivery van) to prove **0 false-positive alerts** during daytime.

### 2:40 – 3:45 | Hybrid Search (`Search & Logs` tab) & Grounded Q&A (`Q&A Chat` tab)
* Switch back to `Midnight Perimeter Patrol`.
* In **Search & Logs**:
  * Click `truck` chip (SQLite structured + synonym match).
  * Enter `Start s = 40`, `End s = 55` (or semantic query `"suspicious midnight gate"`) to show both **time-range** and **FAISS semantic vector search** + formatted security logs (`"Blue Ford F150 spotted at..."`).
* In **Q&A Chat**:
  * Ask `"How many times did the blue truck appear?"` → point out how the grounded analyst distinguishes **2 distinct visits** from total keyframes and cites clickable evidence frames from both crossings.

### 3:45 – 4:40 | Live Simulator (`Simulator` tab) & Scale/Benchmarks (`Benchmarks` tab)
* Switch to `Daytime Routine Operations` (0 alerts) → open **Simulator** → click **Simulate Midnight Gate Loitering** (`00:00:15`, `MAIN_GATE`, `15s` dwell).
* Show the new log line, instant `CRITICAL` alert escalation, and updated KPI badge.
* Open **Benchmarks** tab → walk through Baseline (`60` calls, `19.68s`, `0%` repeat/loitering recall) vs. Optimized (`16` calls, `5.49s`, `100%` recall) and the **27 passing pytest cases**.

### 4:40 – 5:15 | Scalability Reflection
* Briefly explain how this scales to real 24/7 properties: edge motion gatekeeper discards 70%+ static frames before hitting the cloud VLM, slim `<512 MB` container uses `gemini-embedding-001` instead of heavy PyTorch, and SQLite+FAISS cleanly upgrades to Postgres + `pgvector` for multi-drone, multi-day retention.

---

## Part 2: Your Engineering Process (~20% — 5:15 to 6:45)

### 5:15 – 5:55 | Pre-Prompt Thinking & First Prompt
* Open `docs/process_log.md` and `AGENTS.md` in your IDE.
* Explain what you did **before** writing your first prompt: identified the 4 bottlenecks (VLM cost, LLM alert hallucination, stateless blindness, hybrid search).
* Show your `AGENTS.md` rules and describe your **first prompt** (strict Pydantic v2 contracts + 60s midnight-crossing telemetry + OpenCV gatekeeper).

### 5:55 – 6:45 | AI Direction, Debugging & Verification
* Highlight 2 real bugs you caught and fixed instead of blindly trusting AI output:
  1. `"blue Ford F150"` vs `"blue pickup truck"` synonym mismatch → built `VEHICLE_SYNONYMS` in `memory_engine.py`.
  2. Live `/chat` CORS 500 + `gemini-3.8-flash` 4-minute latency → benchmarked `gemini-3.5-flash-lite` (6.60s) and added global CORS error handling.
* Show terminal output running `pytest -v` (27/27 passing) and `run_experiments.py` to close cleanly.
