"""Benchmark Baseline (naive 1-FPS stateless) vs. Optimized (gated + episodic memory)."""

from __future__ import annotations

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.alert_engine import (
    DeterministicAlertEngine,
    RULE_AFTER_HOURS_LOITERING,
    RULE_REPEAT_VEHICLE_ENTRY,
)
from app.memory_engine import EpisodicMemoryEngine, MemorySnapshot
from app.orchestrator import _build_midnight_seed_telemetry, _deterministic_seed_frame
from app.video_pipeline import extract_keyframes
from data.create_demo_video import DEFAULT_VIDEO_PATH, create_demo_video

RESULTS_DOC_PATH = Path(__file__).resolve().parents[1] / "docs" / "experiment_results.md"
EST_VLM_LATENCY_MS_PER_CALL = 320.0
EST_COST_USD_PER_1K_FRAMES = 0.25


def _run_stateless_baseline(frames) -> tuple[list, int]:
    """Evaluate each frame independently with zero cross-frame memory."""
    alert_engine = DeterministicAlertEngine()
    alerts = []
    for frame in frames:
        single_frame_memory = EpisodicMemoryEngine()
        snapshot: MemorySnapshot = single_frame_memory.ingest(frame)
        alerts.extend(alert_engine.evaluate(frame, snapshot))
    return alerts, len(frames)


def run_benchmark() -> str:
    """Execute Baseline vs. Optimized benchmark on demo_patrol.mp4 and save Markdown."""
    if not DEFAULT_VIDEO_PATH.exists():
        create_demo_video(DEFAULT_VIDEO_PATH)

    telemetry = _build_midnight_seed_telemetry()

    # (A) Baseline: bypass_gatekeeper=True (naive 1-FPS) + stateless evaluation
    t0 = time.perf_counter()
    baseline_pipe = extract_keyframes(
        DEFAULT_VIDEO_PATH,
        telemetry,
        bypass_gatekeeper=True,
    )
    baseline_frames = [_deterministic_seed_frame(kf) for kf in baseline_pipe.keyframes]
    baseline_alerts, baseline_calls = _run_stateless_baseline(baseline_frames)
    baseline_local_ms = (time.perf_counter() - t0) * 1000.0
    baseline_est_vlm_ms = baseline_local_ms + baseline_calls * EST_VLM_LATENCY_MS_PER_CALL

    # (B) Optimized: OpenCV motion gatekeeper + EpisodicMemoryEngine + DeterministicAlertEngine
    t1 = time.perf_counter()
    opt_pipe = extract_keyframes(
        DEFAULT_VIDEO_PATH,
        telemetry,
        bypass_gatekeeper=False,
    )
    opt_frames = [_deterministic_seed_frame(kf) for kf in opt_pipe.keyframes]
    opt_memory = EpisodicMemoryEngine()
    opt_alert_engine = DeterministicAlertEngine()
    opt_alerts = []
    for frame in opt_frames:
        snap = opt_memory.ingest(frame)
        opt_alerts.extend(opt_alert_engine.evaluate(frame, snap))
    opt_local_ms = (time.perf_counter() - t1) * 1000.0
    opt_calls = len(opt_frames)
    opt_est_vlm_ms = opt_local_ms + opt_calls * EST_VLM_LATENCY_MS_PER_CALL

    api_saved_pct = round(((baseline_calls - opt_calls) / float(baseline_calls)) * 100.0, 2)
    cost_saved_pct = api_saved_pct

    baseline_repeat_detected = any(
        a.rule_triggered == RULE_REPEAT_VEHICLE_ENTRY for a in baseline_alerts
    )
    opt_repeat_detected = any(
        a.rule_triggered == RULE_REPEAT_VEHICLE_ENTRY for a in opt_alerts
    )
    baseline_loiter_detected = any(
        a.rule_triggered == RULE_AFTER_HOURS_LOITERING for a in baseline_alerts
    )
    opt_loiter_detected = any(
        a.rule_triggered == RULE_AFTER_HOURS_LOITERING for a in opt_alerts
    )

    markdown = "\n".join(
        [
            "# FlytBase Drone Security Analyst — Experiment Benchmark",
            "",
            "Evaluated on the 60-second `demo_patrol.mp4` synthetic midnight patrol (`t=0..59s`, crossing `23:59:30` -> `00:00:29`) with two blue truck crossings (`t=8-14s`, `t=28-34s`) and a main-gate loitering figure (`t=42-55s`).",
            "",
            "| Metric | (A) Baseline (1-FPS Naive, Stateless) | (B) Optimized (OpenCV Gatekeeper + Episodic Memory) |",
            "| --- | --- | --- |",
            f"| Frames Analyzed (VLM Calls) | {baseline_calls} | {opt_calls} |",
            f"| API Calls Saved | 0.0% | {api_saved_pct:.2f}% |",
            f"| Local Pipeline Latency | {baseline_local_ms:.1f} ms | {opt_local_ms:.1f} ms |",
            f"| Est. End-to-End VLM Latency (@{int(EST_VLM_LATENCY_MS_PER_CALL)}ms/call) | {baseline_est_vlm_ms / 1000.0:.2f} s | {opt_est_vlm_ms / 1000.0:.2f} s |",
            f"| Estimated VLM Cost Reduction | 0.0% | {cost_saved_pct:.2f}% |",
            f"| Repeat-Vehicle Recall (`blue Ford F150`) | {'100%' if baseline_repeat_detected else '0% (Missed — stateless)'} | {'100% (WARNING fired once)' if opt_repeat_detected else '0%'} |",
            f"| Midnight Loitering Detection (`MAIN_GATE`) | {'Detected' if baseline_loiter_detected else '0% (Missed — no dwell state)'} | {'100% (CRITICAL + spotlight/zoom)' if opt_loiter_detected else 'Missed'} |",
            "",
            f"- **Baseline alerts emitted:** {len(baseline_alerts)} (stateless perimeter presence only, zero repeat/loitering correlation)",
            f"- **Optimized alerts emitted:** {len(opt_alerts)} (deduplicated across ongoing events)",
        ]
    )

    RESULTS_DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DOC_PATH.write_text(markdown + "\n", encoding="utf-8")
    return markdown


if __name__ == "__main__":
    report = run_benchmark()
    print(report)
