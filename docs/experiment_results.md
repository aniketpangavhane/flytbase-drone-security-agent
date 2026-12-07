# FlytBase Drone Security Analyst — Experiment Benchmark

Evaluated on the 60-second `demo_patrol.mp4` synthetic midnight patrol (`t=0..59s`, crossing `23:59:30` -> `00:00:29`) with two blue truck crossings (`t=8-14s`, `t=28-34s`) and a main-gate loitering figure (`t=42-55s`).

| Metric | (A) Baseline (1-FPS Naive, Stateless) | (B) Optimized (OpenCV Gatekeeper + Episodic Memory) |
| --- | --- | --- |
| Frames Analyzed (VLM Calls) | 60 | 16 |
| API Calls Saved | 0.0% | 73.33% |
| Local Pipeline Latency | 484.2 ms | 367.7 ms |
| Est. End-to-End VLM Latency (@320ms/call) | 19.68 s | 5.49 s |
| Estimated VLM Cost Reduction | 0.0% | 73.33% |
| Repeat-Vehicle Recall (`blue Ford F150`) | 0% (Missed — stateless) | 100% (WARNING fired once) |
| Midnight Loitering Detection (`MAIN_GATE`) | 0% (Missed — no dwell state) | 100% (CRITICAL + spotlight/zoom) |

- **Baseline alerts emitted:** 1 (stateless perimeter presence only, zero repeat/loitering correlation)
- **Optimized alerts emitted:** 3 (deduplicated across ongoing events)
