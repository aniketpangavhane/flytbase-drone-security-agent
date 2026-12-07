"""Gemini-powered one-sentence mission summary and grounded follow-up Q&A."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Final, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.index_store import HybridFrameIndex
from app.memory_engine import EpisodicMemoryEngine, MemorySnapshot
from app.schemas import DetectedObject, FrameAnalysis, SecurityAlert, TelemetryPacket

DEFAULT_QA_MODEL: Final[str] = "gemini-3.5-flash-lite"
DEFAULT_ENV_PATH: Final[Path] = Path(__file__).resolve().parents[1] / ".env"
SEVERITY_PRIORITY: Final[dict[str, int]] = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}

logger = logging.getLogger(__name__)

SUMMARY_SYSTEM_INSTRUCTION: Final[str] = (
    "You are a drone security operations analyst. Summarize the mission in ONE sharp, "
    "factual sentence using only the provided frames, alerts, and memory state. "
    "Do not invent events, times, or severities."
)

QA_SYSTEM_INSTRUCTION: Final[str] = (
    "You are a grounded drone security analyst. Answer the operator's specific question directly "
    "in 2 to 4 crisp, conversational operator sentences using ONLY the retrieved Episodic Memory "
    "visit summaries, mission summary, alerts, and top keyframes below. "
    "Explicitly distinguish distinct entity visits from total keyframes when relevant (e.g., 2 distinct visits "
    "across 9 keyframes). Cite exact clock times and frame_id values inline (e.g., 23:59:40 at frame_0010). "
    "Never dump raw Python dicts or JSON (such as {'vehicle': 9}), never list unrelated alerts unless asked, "
    "and never invent events, objects, or timestamps outside the evidence."
)


def sort_alerts_by_severity(alerts: Sequence[SecurityAlert]) -> list[SecurityAlert]:
    """Return alerts sorted from highest severity (CRITICAL -> WARNING -> INFO)."""
    return sorted(alerts, key=lambda alert: SEVERITY_PRIORITY.get(alert.severity, 99))


def _rehydrate_frames(frame_dicts: Sequence[dict[str, Any]]) -> list[FrameAnalysis]:
    """Convert stored frame dicts into ordered FrameAnalysis objects for memory replay."""
    analyses: list[FrameAnalysis] = []
    for item in frame_dicts:
        analyses.append(
            FrameAnalysis(
                frame_id=item["frame_id"],
                telemetry=TelemetryPacket.model_validate(item["telemetry"]),
                objects=[DetectedObject.model_validate(obj) for obj in item.get("objects", [])],
                activity=item["activity"],
                caption=item["caption"],
                risk_signals=list(item.get("risk_signals", [])),
            )
        )
    return sorted(analyses, key=lambda f: f.telemetry.timestamp_sec)


def _split_entity_visits(
    timestamps: Sequence[float],
    clock_times: Sequence[str],
    zones: Sequence[str],
    frame_ids: Sequence[str],
    *,
    revisit_gap_sec: float = 8.0,
) -> list[dict[str, Any]]:
    """Group an entity's sightings into distinct visits separated by revisit_gap_sec."""
    if not timestamps:
        return []
    visits: list[dict[str, Any]] = []
    start_idx = 0
    for idx in range(1, len(timestamps)):
        if timestamps[idx] - timestamps[idx - 1] >= revisit_gap_sec:
            visits.append(
                {
                    "start_time": clock_times[start_idx],
                    "end_time": clock_times[idx - 1],
                    "start_frame_id": frame_ids[min(start_idx, len(frame_ids) - 1)],
                    "end_frame_id": frame_ids[min(idx - 1, len(frame_ids) - 1)],
                    "zone": zones[min(start_idx, len(zones) - 1)] if zones else "UNKNOWN",
                    "keyframe_count": idx - start_idx,
                }
            )
            start_idx = idx
    visits.append(
        {
            "start_time": clock_times[start_idx],
            "end_time": clock_times[-1],
            "start_frame_id": frame_ids[min(start_idx, len(frame_ids) - 1)],
            "end_frame_id": frame_ids[-1],
            "zone": zones[-1] if zones else "UNKNOWN",
            "keyframe_count": len(timestamps) - start_idx,
        }
    )
    return visits


def _build_episodic_visit_context(overview: dict[str, Any]) -> dict[str, Any]:
    """Replay EpisodicMemoryEngine over stored frames to summarize distinct visits vs keyframes."""
    frames = overview.get("frames") or []
    if not frames:
        return {"entity_visits": [], "summary_lines": []}

    analyses = _rehydrate_frames(frames)
    memory = EpisodicMemoryEngine()
    snapshot = memory.snapshot()
    for frame in analyses:
        snapshot = memory.ingest(frame)

    frame_zone_by_id = {f.frame_id: f.telemetry.zone for f in analyses}
    entity_visits: list[dict[str, Any]] = []
    summary_lines: list[str] = []

    for entity in snapshot.entities.values():
        sighting_zones = [frame_zone_by_id.get(fid, entity.zones[0]) for fid in entity.frame_ids]
        visits = _split_entity_visits(
            entity.timestamps,
            entity.clock_times,
            sighting_zones,
            entity.frame_ids,
        )
        # Align reported visit count with EpisodicMemoryEngine's visit_count.
        visit_count = max(entity.visit_count, len(visits))
        visit_desc = ", ".join(
            f"visit {i + 1} at {v['start_time']} in {v['zone']} ({v['start_frame_id']})"
            for i, v in enumerate(visits)
        )
        keyframe_total = len(entity.timestamps)
        if entity.object_type == "person":
            line = (
                f"{entity.canonical_label} (person at {', '.join(entity.zones)}): "
                f"{visit_count} incident(s) from {entity.clock_times[0]} to {entity.clock_times[-1]} "
                f"across {keyframe_total} keyframes ({entity.frame_ids[0]} to {entity.frame_ids[-1]})."
            )
        else:
            alias_note = f" [aliases: {', '.join(entity.aliases)}]" if len(entity.aliases) > 1 else ""
            line = (
                f"{entity.canonical_label}{alias_note}: {visit_count} distinct visit(s) "
                f"({visit_desc}) across {keyframe_total} keyframes."
            )
        summary_lines.append(line)
        entity_visits.append(
            {
                "entity_id": entity.entity_id,
                "object_type": entity.object_type,
                "canonical_label": entity.canonical_label,
                "aliases": entity.aliases,
                "distinct_visits": visit_count,
                "keyframe_count": keyframe_total,
                "zones": entity.zones,
                "first_clock_time": entity.clock_times[0],
                "last_clock_time": entity.clock_times[-1],
                "frame_ids": entity.frame_ids,
                "visits": visits,
                "summary_line": line,
            }
        )

    return {
        "entity_visits": entity_visits,
        "summary_lines": summary_lines,
    }


def _normalize_single_sentence(text: str) -> str:
    """Collapse whitespace and enforce a single concise sentence."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return "Patrol completed with no recorded observations."
    # Take up to the first sentence-ending period/exclamation/question mark if multiple exist.
    match = re.search(r"^(.+?[.!?])(?:\s|$)", cleaned)
    sentence = match.group(1) if match else cleaned
    if sentence[-1] not in ".!?":
        sentence += "."
    return sentence


class QAAgent:
    """Mission summarization and grounded follow-up Q&A agent."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_QA_MODEL,
        mock_mode: bool = False,
        env_path: Path | str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.mock_mode = mock_mode

        if mock_mode:
            self._client = None
            return

        if client is not None:
            self._client = client
            return

        resolved_env = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
        load_dotenv(dotenv_path=resolved_env)
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                f"GEMINI_API_KEY is missing. Set it in {resolved_env} or use mock_mode=True."
            )
        self._client = genai.Client(api_key=api_key)

    def _generate_text(self, *, system_instruction: str, prompt: str) -> str:
        if self._client is None:
            raise RuntimeError("Gemini client is not initialized.")
        response = self._client.models.generate_content(
            model=self.model_name,
            contents=[prompt],
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
            ),
        )
        raw_text = getattr(response, "text", None)
        if not raw_text or not str(raw_text).strip():
            raise ValueError("Gemini returned an empty response.")
        return str(raw_text).strip()

    def generate_mission_summary(
        self,
        frames: Sequence[FrameAnalysis],
        alerts: Sequence[SecurityAlert],
        memory_snapshot: MemorySnapshot,
    ) -> str:
        """Produce a sharp, factual one-sentence security summary of the mission."""
        sorted_alerts = sort_alerts_by_severity(alerts)
        if self.mock_mode:
            return self._mock_summary(frames, sorted_alerts, memory_snapshot)

        time_span = (
            f"{frames[0].telemetry.clock_time} to {frames[-1].telemetry.clock_time}"
            if frames
            else "N/A"
        )
        entities_brief = [
            {
                "label": entity.canonical_label,
                "type": entity.object_type,
                "visits": entity.visit_count,
                "zones": entity.zones,
            }
            for entity in memory_snapshot.entities.values()
        ]
        alerts_brief = [
            {
                "severity": a.severity,
                "rule": a.rule_triggered,
                "zone": a.zone,
                "timestamp": a.timestamp,
                "message": a.message,
            }
            for a in sorted_alerts
        ]
        prompt = (
            f"Frames analyzed: {len(frames)} (time span: {time_span})\n"
            f"Tracked entities: {json.dumps(entities_brief)}\n"
            f"Security alerts (ordered CRITICAL -> WARNING -> INFO): {json.dumps(alerts_brief)}\n"
            f"Recent security logs: {json.dumps(memory_snapshot.security_logs[-10:])}\n\n"
            "Write exactly one crisp factual sentence summarizing the patrol findings, "
            "highlighting the highest-severity alert first."
        )
        try:
            return _normalize_single_sentence(
                self._generate_text(
                    system_instruction=SUMMARY_SYSTEM_INSTRUCTION,
                    prompt=prompt,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Gemini mission summary generation failed [%s: %s]; falling back to deterministic summary.",
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            return self._mock_summary(frames, sorted_alerts, memory_snapshot)

    def _mock_summary(
        self,
        frames: Sequence[FrameAnalysis],
        alerts: Sequence[SecurityAlert],
        memory_snapshot: MemorySnapshot,
    ) -> str:
        sorted_alerts = sort_alerts_by_severity(alerts)
        frame_count = len(frames)
        span = (
            f"{frames[0].telemetry.clock_time}-{frames[-1].telemetry.clock_time}"
            if frames
            else "empty mission"
        )
        if sorted_alerts:
            critical_count = sum(1 for a in sorted_alerts if a.severity == "CRITICAL")
            warning_count = sum(1 for a in sorted_alerts if a.severity == "WARNING")
            highlights = "; ".join(
                f"{a.severity} {a.rule_triggered.lower()} at {a.zone} ({a.timestamp})"
                for a in sorted_alerts[:2]
            )
            return _normalize_single_sentence(
                f"Patrol across {frame_count} keyframes ({span}) triggered "
                f"{critical_count} CRITICAL and {warning_count} WARNING alert(s), "
                f"highlighted by {highlights}"
            )

        if memory_snapshot.entities:
            labels = ", ".join(
                f"{e.canonical_label} ({e.visit_count}x)"
                for e in list(memory_snapshot.entities.values())[:3]
            )
            return _normalize_single_sentence(
                f"Routine patrol across {frame_count} keyframes ({span}) logged {labels} with zero alerts"
            )

        return _normalize_single_sentence(
            f"Routine patrol across {frame_count} keyframes ({span}) recorded no suspicious activity or alerts"
        )

    def answer_followup(
        self,
        question: str,
        mission_id: str,
        index_store: HybridFrameIndex,
    ) -> dict[str, Any]:
        """Answer a follow-up question grounded in SQLite counts/alerts + FAISS top-5 frames."""
        overview = index_store.get_mission_overview(mission_id)
        if overview is None:
            return {
                "answer": f"Mission '{mission_id}' was not found in the mission index.",
                "cited_frames": [],
                "retrieved_alerts": [],
                "source": "fallback",
            }

        retrieved_frames = index_store.query_semantic(mission_id, question, top_k=5)
        retrieved_alerts = overview["alerts"]
        episodic_context = _build_episodic_visit_context(overview)

        if self.mock_mode:
            answer = self._mock_followup_answer(
                question,
                overview,
                retrieved_frames,
                retrieved_alerts,
                episodic_context=episodic_context,
            )
            return {
                "answer": answer,
                "cited_frames": retrieved_frames,
                "retrieved_alerts": retrieved_alerts,
                "source": "fallback",
            }

        frames_context = [
            {
                "frame_id": f["frame_id"],
                "clock_time": f["clock_time"],
                "timestamp_sec": f["timestamp_sec"],
                "zone": f["zone"],
                "activity": f["activity"],
                "caption": f["caption"],
                "objects": f["objects"],
                "risk_signals": f["risk_signals"],
                "score": f.get("score"),
            }
            for f in retrieved_frames
        ]
        prompt = (
            f"Operator question: {question}\n\n"
            f"Mission summary: {overview['summary']}\n"
            f"Indexed frame count: {overview['frame_count']}\n"
            f"Episodic Memory visit summary (distinct visits vs. total keyframes):\n"
            + ("\n".join(f"- {line}" for line in episodic_context["summary_lines"]) or "- None recorded")
            + "\n"
            f"Zone coverage: {json.dumps(overview['zone_counts'])}\n"
            f"Alerts: {json.dumps(retrieved_alerts)}\n"
            f"Top retrieved keyframes (FAISS): {json.dumps(frames_context)}\n\n"
            "Answer the operator's question directly in 2-4 crisp, conversational operator sentences. "
            "Cite exact clock times and frame_ids inline, distinguish distinct visits from total keyframes, "
            "and never output raw dicts/JSON or unrelated alerts."
        )
        try:
            answer = self._generate_text(
                system_instruction=QA_SYSTEM_INSTRUCTION,
                prompt=prompt,
            )
            source = "gemini"
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Gemini follow-up Q&A failed for mission '%s' [%s: %s]; falling back to intent-aware answer.",
                mission_id,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            answer = self._mock_followup_answer(
                question,
                overview,
                retrieved_frames,
                retrieved_alerts,
                episodic_context=episodic_context,
            )
            source = "fallback"
        return {
            "answer": answer,
            "cited_frames": retrieved_frames,
            "retrieved_alerts": retrieved_alerts,
            "source": source,
        }

    def _mock_followup_answer(
        self,
        question: str,
        overview: dict[str, Any],
        retrieved_frames: list[dict[str, Any]],
        retrieved_alerts: list[dict[str, Any]],
        *,
        episodic_context: dict[str, Any] | None = None,
    ) -> str:
        if not retrieved_frames and not retrieved_alerts:
            return (
                f"No matching frames or alerts were found in mission '{overview['mission_id']}' "
                f"for your question."
            )

        context = episodic_context or _build_episodic_visit_context(overview)
        entity_visits = context.get("entity_visits", [])
        q_lower = question.lower()
        sorted_alert_dicts = sorted(
            retrieved_alerts,
            key=lambda a: SEVERITY_PRIORITY.get(str(a.get("severity", "INFO")), 99),
        )

        asks_vehicle = any(
            kw in q_lower
            for kw in ("truck", "vehicle", "car", "van", "suv", "pickup", "f150", "driveway", "times", "visit")
        )
        asks_person_or_alert = any(
            kw in q_lower
            for kw in ("person", "figure", "intruder", "loiter", "gate", "alert", "critical", "warning", "midnight")
        )
        asks_inventory = any(
            kw in q_lower
            for kw in ("what", "which", "list", "seen", "detected", "object", "entities", "happened", "summary")
        )

        vehicle_entities = [e for e in entity_visits if e["object_type"] == "vehicle"]
        person_entities = [e for e in entity_visits if e["object_type"] == "person"]

        if asks_vehicle and not asks_person_or_alert and vehicle_entities:
            ent = vehicle_entities[0]
            visit_phrases = [
                f"{v['zone']} at {v['start_time']} ({v['start_frame_id']})"
                for v in ent["visits"]
            ]
            visits_text = " and again in ".join(visit_phrases) if len(visit_phrases) > 1 else visit_phrases[0]
            sentence_1 = (
                f"The {ent['canonical_label']} made {ent['distinct_visits']} distinct visit(s) across "
                f"{ent['keyframe_count']} keyframes, appearing in {visits_text}."
            )
            vehicle_alert = next(
                (a for a in sorted_alert_dicts if "VEHICLE" in str(a.get("rule_triggered", ""))),
                None,
            )
            if vehicle_alert:
                sentence_2 = (
                    f"This repeat after-hours entry triggered a {vehicle_alert['severity']} alert in "
                    f"{vehicle_alert['zone']} at {vehicle_alert['timestamp']}."
                )
            else:
                sentence_2 = "No vehicle security alerts were triggered during this sighting."
            return f"{sentence_1} {sentence_2}"

        if asks_person_or_alert and (person_entities or sorted_alert_dicts):
            parts: list[str] = []
            if person_entities:
                p = person_entities[0]
                parts.append(
                    f"A {p['canonical_label']} was tracked at {', '.join(p['zones'])} from "
                    f"{p['first_clock_time']} ({p['frame_ids'][0]}) to {p['last_clock_time']} "
                    f"({p['frame_ids'][-1]}) across {p['keyframe_count']} keyframes."
                )
            if sorted_alert_dicts:
                top_alert = sorted_alert_dicts[0]
                related = top_alert.get("related_frame_ids") or []
                frame_ref = f" ({related[-1]})" if related else ""
                parts.append(
                    f"This triggered a {top_alert['severity']} {top_alert['rule_triggered'].replace('_', ' ').lower()} "
                    f"alert at {top_alert['zone']} at {top_alert['timestamp']}{frame_ref}."
                )
            elif retrieved_frames:
                f0 = retrieved_frames[0]
                parts.append(
                    f"Supporting evidence was captured at {f0['clock_time']} in {f0['zone']} ({f0['frame_id']})."
                )
            return " ".join(parts[:2])

        if asks_inventory and entity_visits:
            descriptions = []
            for ent in entity_visits[:3]:
                if ent["object_type"] == "person":
                    descriptions.append(
                        f"a {ent['canonical_label']} at {', '.join(ent['zones'])} from "
                        f"{ent['first_clock_time']} ({ent['frame_ids'][0]}) to {ent['last_clock_time']} ({ent['frame_ids'][-1]})"
                    )
                else:
                    first_v = ent["visits"][0]
                    descriptions.append(
                        f"a {ent['canonical_label']} ({ent['distinct_visits']} distinct visit(s) across "
                        f"{ent['keyframe_count']} keyframes, first seen at {first_v['start_time']} in {first_v['start_frame_id']})"
                    )
            sentence_1 = f"During this patrol, the drone tracked {' and '.join(descriptions)}."
            if sorted_alert_dicts:
                top_alert = sorted_alert_dicts[0]
                sentence_2 = (
                    f"The highest-severity finding was a {top_alert['severity']} "
                    f"{top_alert['rule_triggered'].replace('_', ' ').lower()} alert at "
                    f"{top_alert['zone']} ({top_alert['timestamp']})."
                )
            else:
                sentence_2 = "No security alerts were triggered during this mission."
            return f"{sentence_1} {sentence_2}"

        # General grounded 2-sentence fallback using top diverse keyframes
        top_refs = ", ".join(
            f"{f['frame_id']} at {f['clock_time']} in {f['zone']} ({f['caption'].rstrip('.')})"
            for f in retrieved_frames[:2]
        )
        sentence_1 = f"The most relevant patrol evidence comes from {top_refs}." if top_refs else overview["summary"]
        if sorted_alert_dicts:
            top_alert = sorted_alert_dicts[0]
            sentence_2 = (
                f"The mission's top alert is {top_alert['severity']} ({top_alert['rule_triggered'].replace('_', ' ').lower()}) "
                f"at {top_alert['zone']} at {top_alert['timestamp']}."
            )
        else:
            sentence_2 = "No security alerts were triggered during the patrol."
        return f"{sentence_1} {sentence_2}"
