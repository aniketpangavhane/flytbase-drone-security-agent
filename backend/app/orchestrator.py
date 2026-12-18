"""End-to-end mission orchestrator, live event simulator, and demo seeder."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta
import os
from pathlib import Path
import sqlite3
from typing import Any, Final, Sequence, TypedDict
import uuid

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from app.alert_engine import DeterministicAlertEngine
from app.index_store import HybridFrameIndex
from app.memory_engine import EpisodicMemoryEngine, MemorySnapshot
from app.observability import trace_span
from app.qa_agent import QAAgent, sort_alerts_by_severity
from app.schemas import DetectedObject, FrameAnalysis, SecurityAlert, TelemetryPacket
from app.video_pipeline import Keyframe, extract_keyframes
from app.vision_agent import VisionAgent
from data.create_demo_video import DEFAULT_VIDEO_PATH, create_demo_video
from data.sample_telemetry import generate_sample_telemetry


class MissionState(TypedDict, total=False):
    """Typed LangGraph state for the end-to-end drone mission pipeline."""

    mission_id: str
    mission_name: str
    video_path: str
    telemetry_packets: list[dict[str, Any]]
    bypass_gatekeeper: bool
    mock_mode: bool
    max_keyframes: int | None
    vision_max_retries: int
    keyframes: list[dict[str, Any]]
    frame_thumbnails: dict[str, str]
    metrics: dict[str, Any]
    analyses: list[dict[str, Any]]
    memory_snapshot: dict[str, Any]
    memory_snapshots_per_frame: list[dict[str, Any]]
    alerts: list[dict[str, Any]]
    logs: list[str]
    summary: str
    completed_nodes: list[str]


def _encode_thumbnails(keyframes: Sequence[Keyframe]) -> dict[str, str]:
    """Encode keyframe JPEG bytes into base64 strings keyed by frame_id."""
    return {
        kf.frame_id: base64.b64encode(kf.jpeg_bytes).decode("ascii")
        for kf in keyframes
    }


def _run_memory_and_alerts(
    analyses: Sequence[FrameAnalysis],
) -> tuple[list[SecurityAlert], MemorySnapshot]:
    """Run EpisodicMemoryEngine and DeterministicAlertEngine sequentially."""
    memory = EpisodicMemoryEngine()
    alert_engine = DeterministicAlertEngine()
    alerts: list[SecurityAlert] = []
    snapshot = memory.snapshot()

    for frame in analyses:
        snapshot = memory.ingest(frame)
        alerts.extend(alert_engine.evaluate(frame, snapshot))

    return alerts, snapshot


def _motion_gate_node(state: MissionState) -> dict[str, Any]:
    """LangGraph node wrapping OpenCV 1-FPS sampling and motion gatekeeper."""
    with trace_span(
        "node.motion_gate",
        as_type="span",
        input={"mission_id": state.get("mission_id"), "bypass_gatekeeper": state.get("bypass_gatekeeper", False)},
    ) as span:
        telemetry = [TelemetryPacket.model_validate(pkt) for pkt in state["telemetry_packets"]]
        pipeline_result = extract_keyframes(
            state["video_path"],
            telemetry,
            bypass_gatekeeper=bool(state.get("bypass_gatekeeper", False)),
            max_keyframes=state.get("max_keyframes"),
        )
        frame_thumbnails = _encode_thumbnails(pipeline_result.keyframes)
        serialized_keyframes = [
            {
                "frame_id": kf.frame_id,
                "timestamp_sec": kf.timestamp_sec,
                "jpeg_b64": frame_thumbnails[kf.frame_id],
                "motion_score": kf.motion_score,
                "telemetry": kf.telemetry.model_dump(),
            }
            for kf in pipeline_result.keyframes
        ]
        completed = list(state.get("completed_nodes", []))
        completed.append("motion_gate")
        span.update(output={"keyframes_kept": len(serialized_keyframes)})
        return {
            "keyframes": serialized_keyframes,
            "frame_thumbnails": frame_thumbnails,
            "metrics": pipeline_result.metrics.model_dump(),
            "completed_nodes": completed,
        }


def _vision_analysis_node(state: MissionState) -> dict[str, Any]:
    """LangGraph node wrapping VisionAgent perception extraction."""
    with trace_span(
        "node.vision_analysis",
        as_type="span",
        input={"mission_id": state.get("mission_id"), "keyframe_count": len(state.get("keyframes", []))},
    ) as span:
        keyframes = [
            Keyframe(
                frame_id=kf["frame_id"],
                timestamp_sec=kf["timestamp_sec"],
                jpeg_bytes=base64.b64decode(kf["jpeg_b64"]),
                motion_score=kf["motion_score"],
                telemetry=TelemetryPacket.model_validate(kf["telemetry"]),
            )
            for kf in state.get("keyframes", [])
        ]
        vision_agent = VisionAgent(
            mock_mode=bool(state.get("mock_mode", False)),
            max_retries=int(state.get("vision_max_retries", 3)),
        )
        analyses = vision_agent.analyze_keyframes(keyframes)
        completed = list(state.get("completed_nodes", []))
        completed.append("vision_analysis")
        span.update(output={"analyses_count": len(analyses)})
        return {
            "analyses": [frame.model_dump() for frame in analyses],
            "completed_nodes": completed,
        }


def _memory_update_node(state: MissionState) -> dict[str, Any]:
    """LangGraph node wrapping EpisodicMemoryEngine across analyzed frames."""
    with trace_span(
        "node.memory_update",
        as_type="span",
        input={"mission_id": state.get("mission_id"), "frame_count": len(state.get("analyses", []))},
    ) as span:
        analyses = _reconstruct_frame_analyses(state.get("analyses", []))
        memory = EpisodicMemoryEngine()
        snapshot = memory.snapshot()
        per_frame_snapshots: list[dict[str, Any]] = []

        for frame in analyses:
            snapshot = memory.ingest(frame)
            per_frame_snapshots.append(snapshot.model_dump())

        completed = list(state.get("completed_nodes", []))
        completed.append("memory_update")
        span.update(output={"entities_tracked": len(snapshot.entities), "log_count": len(snapshot.security_logs)})
        return {
            "memory_snapshot": snapshot.model_dump(),
            "memory_snapshots_per_frame": per_frame_snapshots,
            "logs": list(snapshot.security_logs),
            "completed_nodes": completed,
        }


def _alert_generation_node(state: MissionState) -> dict[str, Any]:
    """LangGraph node wrapping DeterministicAlertEngine rule evaluation."""
    with trace_span(
        "node.alert_generation",
        as_type="span",
        input={"mission_id": state.get("mission_id")},
    ) as span:
        analyses = _reconstruct_frame_analyses(state.get("analyses", []))
        per_frame_raw = state.get("memory_snapshots_per_frame", [])
        alert_engine = DeterministicAlertEngine()
        alerts: list[SecurityAlert] = []

        for frame, snap_dict in zip(analyses, per_frame_raw):
            snap = MemorySnapshot.model_validate(snap_dict)
            alerts.extend(alert_engine.evaluate(frame, snap))

        completed = list(state.get("completed_nodes", []))
        completed.append("alert_generation")
        span.update(output={"alert_count": len(alerts)})
        return {
            "alerts": [alert.model_dump() for alert in alerts],
            "completed_nodes": completed,
        }


DEFAULT_CHECKPOINT_DB_PATH: Final[Path] = (
    Path(__file__).resolve().parents[1] / "data" / "checkpoints.db"
)


def open_sqlite_checkpointer(
    db_path: Path | str | None = None,
) -> tuple[SqliteSaver, sqlite3.Connection]:
    """Open a thread-safe SQLite connection and initialize a LangGraph SqliteSaver."""
    resolved = str(db_path or os.getenv("CHECKPOINT_DB_PATH") or DEFAULT_CHECKPOINT_DB_PATH)
    if resolved != ":memory:":
        Path(resolved).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn


def build_mission_graph(
    *,
    index_store: HybridFrameIndex | None = None,
    checkpointer: Any | None = None,
    interrupt_before: Sequence[str] | None = None,
    interrupt_after: Sequence[str] | None = None,
) -> Any:
    """Compile the 5-node LangGraph StateGraph for the drone security pipeline."""

    def _index_events_node(
        state: MissionState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        with trace_span(
            "node.index_events",
            as_type="span",
            input={"mission_id": state.get("mission_id")},
        ) as span:
            analyses = _reconstruct_frame_analyses(state.get("analyses", []))
            alerts = [SecurityAlert.model_validate(a) for a in state.get("alerts", [])]
            memory_snapshot = MemorySnapshot.model_validate(state["memory_snapshot"])

            qa_agent = QAAgent(mock_mode=bool(state.get("mock_mode", False)))
            summary = qa_agent.generate_mission_summary(
                analyses,
                sort_alerts_by_severity(alerts),
                memory_snapshot,
            )

            configurable = (config or {}).get("configurable", {})
            resolved_store = configurable.get("index_store", index_store)
            if resolved_store is not None:
                resolved_store.index_mission(
                    mission_id=state["mission_id"],
                    name=state["mission_name"],
                    frames=analyses,
                    alerts=alerts,
                    log_lines=memory_snapshot.security_logs,
                    metrics=state["metrics"],
                    summary=summary,
                    frame_thumbnails=state.get("frame_thumbnails", {}),
                )

            completed = list(state.get("completed_nodes", []))
            completed.append("index_events")
            span.update(output={"indexed": resolved_store is not None, "summary": summary})
            return {
                "summary": summary,
                "completed_nodes": completed,
            }

    builder = StateGraph(MissionState)
    builder.add_node("motion_gate", _motion_gate_node)
    builder.add_node("vision_analysis", _vision_analysis_node)
    builder.add_node("memory_update", _memory_update_node)
    builder.add_node("alert_generation", _alert_generation_node)
    builder.add_node("index_events", _index_events_node)

    builder.add_edge(START, "motion_gate")
    builder.add_edge("motion_gate", "vision_analysis")
    builder.add_edge("vision_analysis", "memory_update")
    builder.add_edge("memory_update", "alert_generation")
    builder.add_edge("alert_generation", "index_events")
    builder.add_edge("index_events", END)

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=list(interrupt_before) if interrupt_before else None,
        interrupt_after=list(interrupt_after) if interrupt_after else None,
    )


def _format_pipeline_output(
    final_state: dict[str, Any],
    *,
    thread_id: str,
    interrupted: bool = False,
    resumed: bool = False,
) -> dict[str, Any]:
    """Rehydrate typed Pydantic outputs from final or checkpointed MissionState."""
    analyses = _reconstruct_frame_analyses(final_state.get("analyses", []))
    alerts = [SecurityAlert.model_validate(a) for a in final_state.get("alerts", [])]
    raw_snapshot = final_state.get("memory_snapshot")
    memory_snapshot = (
        MemorySnapshot.model_validate(raw_snapshot)
        if raw_snapshot is not None
        else MemorySnapshot()
    )
    return {
        "mission_id": final_state["mission_id"],
        "thread_id": thread_id,
        "name": final_state["mission_name"],
        "summary": final_state.get("summary", ""),
        "metrics": final_state.get("metrics", {}),
        "frames": analyses,
        "alerts": alerts,
        "logs": final_state.get("logs", []),
        "memory_snapshot": memory_snapshot,
        "frame_thumbnails": final_state.get("frame_thumbnails", {}),
        "completed_nodes": final_state.get("completed_nodes", []),
        "interrupted": interrupted,
        "resumed": resumed,
    }


def run_mission_pipeline(
    video_path: Path | str,
    telemetry_packets: Sequence[TelemetryPacket],
    mission_name: str,
    *,
    mission_id: str | None = None,
    thread_id: str | None = None,
    bypass_gatekeeper: bool = False,
    mock_mode: bool = False,
    index_store: HybridFrameIndex | None = None,
    checkpointer: Any | None = None,
    checkpoint_db_path: Path | str | None = None,
    interrupt_before: Sequence[str] | None = None,
    max_keyframes: int | None = None,
    vision_max_retries: int = 3,
) -> dict[str, Any]:
    """Execute the full drone security pipeline via LangGraph with SQLite checkpointing."""
    resolved_id = mission_id or f"mission_{uuid.uuid4().hex[:8]}"
    resolved_thread_id = thread_id or f"thread_{resolved_id}"

    owned_conn: sqlite3.Connection | None = None
    active_checkpointer = checkpointer
    if active_checkpointer is None:
        active_checkpointer, owned_conn = open_sqlite_checkpointer(checkpoint_db_path)

    try:
        graph = build_mission_graph(
            index_store=index_store,
            checkpointer=active_checkpointer,
            interrupt_before=interrupt_before,
        )
        initial_state: MissionState = {
            "mission_id": resolved_id,
            "mission_name": mission_name,
            "video_path": str(video_path),
            "telemetry_packets": [
                pkt.model_dump() if isinstance(pkt, TelemetryPacket) else dict(pkt)
                for pkt in telemetry_packets
            ],
            "bypass_gatekeeper": bypass_gatekeeper,
            "mock_mode": mock_mode,
            "max_keyframes": max_keyframes,
            "vision_max_retries": vision_max_retries,
        }
        config: RunnableConfig = {
            "configurable": {
                "thread_id": resolved_thread_id,
                "index_store": index_store,
            }
        }
        with trace_span(
            "mission_graph_run",
            as_type="chain",
            input={
                "mission_id": resolved_id,
                "mission_name": mission_name,
                "thread_id": resolved_thread_id,
            },
            metadata={"thread_id": resolved_thread_id, "mock_mode": mock_mode},
            flush_on_exit=True,
        ) as span:
            final_state = graph.invoke(initial_state, config=config)
            snapshot_state = graph.get_state(config)
            interrupted = bool(snapshot_state and snapshot_state.next)
            span.update(
                output={
                    "completed_nodes": final_state.get("completed_nodes", []),
                    "interrupted": interrupted,
                    "alert_count": len(final_state.get("alerts", [])),
                }
            )
        return _format_pipeline_output(
            final_state,
            thread_id=resolved_thread_id,
            interrupted=interrupted,
            resumed=False,
        )
    finally:
        if owned_conn is not None:
            owned_conn.close()


def resume_mission_pipeline(
    thread_id: str,
    *,
    checkpointer: Any,
    index_store: HybridFrameIndex | None = None,
) -> dict[str, Any]:
    """Resume an interrupted LangGraph mission run from its last SQLite checkpoint."""
    graph = build_mission_graph(
        index_store=index_store,
        checkpointer=checkpointer,
    )
    config: RunnableConfig = {
        "configurable": {
            "thread_id": thread_id,
            "index_store": index_store,
        }
    }
    state_snapshot = graph.get_state(config)
    if state_snapshot is None or not state_snapshot.values:
        raise KeyError(f"No checkpoint found for thread_id '{thread_id}'.")

    with trace_span(
        "mission_graph_resume",
        as_type="chain",
        input={"thread_id": thread_id},
        metadata={"thread_id": thread_id},
        flush_on_exit=True,
    ) as span:
        if state_snapshot.next:
            final_state = graph.invoke(None, config=config)
        else:
            final_state = dict(state_snapshot.values)

        updated_snapshot = graph.get_state(config)
        interrupted = bool(updated_snapshot and updated_snapshot.next)
        span.update(
            output={
                "completed_nodes": final_state.get("completed_nodes", []),
                "interrupted": interrupted,
                "alert_count": len(final_state.get("alerts", [])),
            }
        )
    return _format_pipeline_output(
        final_state,
        thread_id=thread_id,
        interrupted=interrupted,
        resumed=True,
    )


def _reconstruct_frame_analyses(frame_dicts: Sequence[dict[str, Any]]) -> list[FrameAnalysis]:
    """Rehydrate strict FrameAnalysis objects from stored SQLite frame dictionaries."""
    analyses: list[FrameAnalysis] = []
    for item in frame_dicts:
        analyses.append(
            FrameAnalysis(
                frame_id=item["frame_id"],
                telemetry=TelemetryPacket.model_validate(item["telemetry"]),
                objects=[DetectedObject.model_validate(obj) for obj in item["objects"]],
                activity=item["activity"],
                caption=item["caption"],
                risk_signals=list(item["risk_signals"]),
            )
        )
    return analyses


def simulate_custom_event(
    mission_id: str,
    clock_time: str,
    zone: str,
    object_type: str,
    description: str,
    activity: str,
    dwell_duration_sec: float = 0.0,
    *,
    index_store: HybridFrameIndex,
    mock_mode: bool = True,
) -> dict[str, Any]:
    """Inject a live custom event into an indexed mission and return new logs & alerts."""
    overview = index_store.get_mission_overview(mission_id)
    if overview is None:
        raise KeyError(f"Mission '{mission_id}' not found.")

    stored_frames = index_store.get_mission_frames(mission_id)
    existing_analyses = _reconstruct_frame_analyses(stored_frames)
    thumbnails: dict[str, str] = {
        f["frame_id"]: f["frame_thumbnail_b64"]
        for f in stored_frames
        if f.get("frame_thumbnail_b64")
    }

    # Replay baseline frames to capture prior alerts & logs before injecting the event.
    prior_alerts, prior_snapshot = _run_memory_and_alerts(existing_analyses)
    prior_alert_count = len(prior_alerts)
    prior_log_count = len(prior_snapshot.security_logs)

    max_ts = max(
        (f.telemetry.timestamp_sec for f in existing_analyses),
        default=-10.0,
    )
    base_ts = max(0.0, max_ts + 10.0) if existing_analyses else 0.0

    last_telemetry = existing_analyses[-1].telemetry if existing_analyses else None
    lat = last_telemetry.lat if last_telemetry else 37.7749
    lon = last_telemetry.lon if last_telemetry else -122.4194
    altitude_m = last_telemetry.altitude_m if last_telemetry else 16.0
    battery_pct = max(0.0, (last_telemetry.battery_pct - 0.5) if last_telemetry else 88.0)

    target_dt = datetime.strptime(clock_time, "%H:%M:%S")
    obj = DetectedObject(object_type=object_type, description=description, confidence=0.93)
    norm_zone = zone.strip().upper()
    risk_signals = ["simulated_event"]
    if object_type.strip().lower() == "person":
        risk_signals.append("person_detected")
    elif object_type.strip().lower() in {"vehicle", "truck", "car", "van", "suv"}:
        risk_signals.append("vehicle_movement")

    added_frames: list[FrameAnalysis] = []
    if dwell_duration_sec > 0.0:
        start_clock = (target_dt - timedelta(seconds=dwell_duration_sec)).strftime("%H:%M:%S")
        entry_id = f"sim_{uuid.uuid4().hex[:6]}_start"
        added_frames.append(
            FrameAnalysis(
                frame_id=entry_id,
                telemetry=TelemetryPacket(
                    timestamp_sec=base_ts,
                    clock_time=start_clock,
                    lat=lat,
                    lon=lon,
                    altitude_m=altitude_m,
                    zone=norm_zone,
                    battery_pct=round(battery_pct, 2),
                    dock_status="IN_FLIGHT",
                ),
                objects=[obj],
                activity=activity,
                caption=f"{description.capitalize()} entered {norm_zone} at {start_clock}.",
                risk_signals=risk_signals,
            )
        )

    final_ts = base_ts + max(0.0, float(dwell_duration_sec))
    final_id = f"sim_{uuid.uuid4().hex[:6]}"
    added_frames.append(
        FrameAnalysis(
            frame_id=final_id,
            telemetry=TelemetryPacket(
                timestamp_sec=final_ts,
                clock_time=clock_time,
                lat=lat,
                lon=lon,
                altitude_m=altitude_m,
                zone=norm_zone,
                battery_pct=round(max(0.0, battery_pct - 0.2), 2),
                dock_status="IN_FLIGHT",
            ),
            objects=[obj],
            activity=activity,
            caption=f"{description.capitalize()} observed in {norm_zone} at {clock_time} ({activity}).",
            risk_signals=risk_signals,
        )
    )

    updated_analyses = [*existing_analyses, *added_frames]
    all_alerts, updated_snapshot = _run_memory_and_alerts(updated_analyses)
    qa_agent = QAAgent(mock_mode=mock_mode)
    updated_summary = qa_agent.generate_mission_summary(
        updated_analyses,
        sort_alerts_by_severity(all_alerts),
        updated_snapshot,
    )

    updated_metrics = dict(overview["metrics"])
    updated_metrics["keyframes_sent"] = len(updated_analyses)

    index_store.index_mission(
        mission_id=mission_id,
        name=overview["name"],
        frames=updated_analyses,
        alerts=all_alerts,
        log_lines=updated_snapshot.security_logs,
        metrics=updated_metrics,
        summary=updated_summary,
        frame_thumbnails=thumbnails,
    )

    new_logs = updated_snapshot.security_logs[prior_log_count:]
    new_alerts = all_alerts[prior_alert_count:]

    return {
        "mission_id": mission_id,
        "added_frames": [f.model_dump() for f in added_frames],
        "new_logs": new_logs,
        "new_alerts": [a.model_dump() for a in new_alerts],
        "all_alerts": [a.model_dump() for a in all_alerts],
        "summary": updated_summary,
    }


def _build_midnight_seed_telemetry() -> list[TelemetryPacket]:
    """Generate 60s midnight patrol telemetry covering MAIN_GATE, DRIVEWAY, GARAGE."""
    base_packets = generate_sample_telemetry(duration_sec=60, start_clock_time="23:59:30")
    adjusted: list[TelemetryPacket] = []
    for pkt in base_packets:
        sec = int(pkt.timestamp_sec)
        if 35 <= sec <= 41:
            zone = "GARAGE"
        elif sec >= 42:
            # Drone returns to hover over MAIN_GATE to inspect the perimeter figure.
            zone = "MAIN_GATE"
        else:
            zone = pkt.zone
        adjusted.append(
            TelemetryPacket(
                timestamp_sec=pkt.timestamp_sec,
                clock_time=pkt.clock_time,
                lat=pkt.lat,
                lon=pkt.lon,
                altitude_m=pkt.altitude_m,
                zone=zone,
                battery_pct=pkt.battery_pct,
                dock_status=pkt.dock_status,
            )
        )
    return adjusted


def _deterministic_seed_frame(keyframe: Keyframe) -> FrameAnalysis:
    """Create realistic deterministic FrameAnalysis for instant server startup seeding."""
    ts = keyframe.timestamp_sec
    t = keyframe.telemetry

    if 8.0 <= ts <= 14.0:
        return FrameAnalysis(
            frame_id=keyframe.frame_id,
            telemetry=t,
            objects=[
                DetectedObject(
                    object_type="vehicle",
                    description="blue Ford F150",
                    confidence=0.95,
                )
            ],
            activity="Blue Ford F150 entering driveway",
            caption=f"Blue Ford F150 observed crossing {t.zone} at {t.clock_time}.",
            risk_signals=["after_hours_presence", "vehicle_movement"],
        )

    if 28.0 <= ts <= 34.0:
        return FrameAnalysis(
            frame_id=keyframe.frame_id,
            telemetry=t,
            objects=[
                DetectedObject(
                    object_type="vehicle",
                    description="blue pickup truck",
                    confidence=0.93,
                )
            ],
            activity="Blue pickup truck returning across driveway",
            caption=f"Blue pickup truck observed in {t.zone} at {t.clock_time}.",
            risk_signals=["after_hours_presence", "vehicle_movement"],
        )

    if 42.0 <= ts <= 55.0:
        return FrameAnalysis(
            frame_id=keyframe.frame_id,
            telemetry=t,
            objects=[
                DetectedObject(
                    object_type="person",
                    description="dark figure near main gate",
                    confidence=0.91,
                )
            ],
            activity="Person lingering near main gate",
            caption=f"Dark figure standing near the main gate ({t.zone}) at {t.clock_time}.",
            risk_signals=["after_hours_presence", "person_near_gate"],
        )

    return FrameAnalysis(
        frame_id=keyframe.frame_id,
        telemetry=t,
        objects=[],
        activity="Routine quiet yard patrol",
        caption=f"Quiet perimeter in {t.zone} at {t.clock_time}.",
        risk_signals=[],
    )


def seed_demo_missions(index_store: HybridFrameIndex) -> list[str]:
    """Pre-populate two deterministic demo missions if SQLite has zero missions."""
    if index_store.list_missions():
        return []

    if not DEFAULT_VIDEO_PATH.exists():
        create_demo_video(DEFAULT_VIDEO_PATH)

    qa_agent = QAAgent(mock_mode=True)

    # Mission 1: Midnight Patrol (60s demo_patrol.mp4 + midnight telemetry)
    midnight_telemetry = _build_midnight_seed_telemetry()
    midnight_pipeline = extract_keyframes(DEFAULT_VIDEO_PATH, midnight_telemetry)
    midnight_frames = [_deterministic_seed_frame(kf) for kf in midnight_pipeline.keyframes]
    midnight_thumbs = _encode_thumbnails(midnight_pipeline.keyframes)
    midnight_alerts, midnight_snapshot = _run_memory_and_alerts(midnight_frames)
    midnight_summary = qa_agent.generate_mission_summary(
        midnight_frames,
        sort_alerts_by_severity(midnight_alerts),
        midnight_snapshot,
    )
    index_store.index_mission(
        mission_id="mission_midnight_patrol",
        name="Midnight Perimeter Patrol (Demo)",
        frames=midnight_frames,
        alerts=midnight_alerts,
        log_lines=midnight_snapshot.security_logs,
        metrics=midnight_pipeline.metrics.model_dump(),
        summary=midnight_summary,
        frame_thumbnails=midnight_thumbs,
    )

    # Mission 2: Benign Daytime Ops (12:00 single delivery van + routine garage patrol)
    daytime_base = generate_sample_telemetry(duration_sec=20, start_clock_time="12:00:00")
    daytime_idle_kf = midnight_pipeline.keyframes[0]
    daytime_thumbs: dict[str, str] = {}
    daytime_frames: list[FrameAnalysis] = []

    sample_seconds = [0, 4, 8, 12, 16, 19]
    for sec in sample_seconds:
        pkt = daytime_base[sec]
        frame_id = f"day_frame_{sec:04d}"
        daytime_thumbs[frame_id] = base64.b64encode(daytime_idle_kf.jpeg_bytes).decode("ascii")
        if sec == 8:
            daytime_frames.append(
                FrameAnalysis(
                    frame_id=frame_id,
                    telemetry=TelemetryPacket(
                        timestamp_sec=pkt.timestamp_sec,
                        clock_time=pkt.clock_time,
                        lat=pkt.lat,
                        lon=pkt.lon,
                        altitude_m=pkt.altitude_m,
                        zone="DRIVEWAY",
                        battery_pct=pkt.battery_pct,
                        dock_status="IN_FLIGHT",
                    ),
                    objects=[
                        DetectedObject(
                            object_type="vehicle",
                            description="white delivery van",
                            confidence=0.96,
                        )
                    ],
                    activity="Single daytime parcel delivery",
                    caption=f"White delivery van parked briefly in DRIVEWAY at {pkt.clock_time}.",
                    risk_signals=[],
                )
            )
        else:
            zone = "GARAGE" if sec >= 12 else "MAIN_GATE"
            daytime_frames.append(
                FrameAnalysis(
                    frame_id=frame_id,
                    telemetry=TelemetryPacket(
                        timestamp_sec=pkt.timestamp_sec,
                        clock_time=pkt.clock_time,
                        lat=pkt.lat,
                        lon=pkt.lon,
                        altitude_m=pkt.altitude_m,
                        zone=zone,
                        battery_pct=pkt.battery_pct,
                        dock_status=pkt.dock_status,
                    ),
                    objects=[],
                    activity="Routine daytime garage & perimeter patrol",
                    caption=f"Clear daytime view at {zone}, {pkt.clock_time}.",
                    risk_signals=[],
                )
            )

    daytime_alerts, daytime_snapshot = _run_memory_and_alerts(daytime_frames)
    daytime_summary = qa_agent.generate_mission_summary(
        daytime_frames,
        daytime_alerts,
        daytime_snapshot,
    )
    index_store.index_mission(
        mission_id="mission_daytime_ops",
        name="Daytime Routine Operations",
        frames=daytime_frames,
        alerts=daytime_alerts,
        log_lines=daytime_snapshot.security_logs,
        metrics={
            "total_frames_sampled": 20,
            "keyframes_sent": len(daytime_frames),
            "frames_skipped": 20 - len(daytime_frames),
            "reduction_pct": round(((20 - len(daytime_frames)) / 20.0) * 100.0, 2),
        },
        summary=daytime_summary,
        frame_thumbnails=daytime_thumbs,
    )

    return ["mission_midnight_patrol", "mission_daytime_ops"]
