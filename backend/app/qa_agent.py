"""Gemini-powered one-sentence mission summary and grounded follow-up Q&A."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Final, Sequence, TypedDict

from dotenv import load_dotenv
from google import genai
from google.genai import types
from langgraph.graph import END, START, StateGraph

from app.index_store import HybridFrameIndex
from app.mcp_server import SecurityMCPClient
from app.memory_engine import MemorySnapshot
from app.observability import trace_span
from app.schemas import FrameAnalysis, QueryPlan, SecurityAlert

DEFAULT_QA_MODEL: Final[str] = "gemini-3.5-flash-lite"
DEFAULT_PLANNER_MODEL: Final[str] = "gemini-2.5-pro"
DEFAULT_PLANNER_THINKING_BUDGET: Final[int] = 1024
DEFAULT_ENV_PATH: Final[Path] = Path(__file__).resolve().parents[1] / ".env"
SEVERITY_PRIORITY: Final[dict[str, int]] = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}

logger = logging.getLogger(__name__)

PLANNER_SYSTEM_INSTRUCTION: Final[str] = (
    "You are a drone security query planner. Given an operator's question and mission_id, "
    "produce a concise JSON execution plan with fields: "
    '{"goal": "<string>", "steps": [{"step_number": 1, "tool_name": "<tool>", "arguments": {...}, "rationale": "<string>"}]}. '
    "Allowed tool_name values ONLY: "
    "1) search_events(query: str, mission_id: str, k: int) - semantic FAISS + overview search; "
    "2) get_alerts(mission_id: str) - retrieve all security alerts for the mission; "
    "3) get_entity_timeline(entity_id: str) - retrieve episodic visit timeline for an entity (e.g. 'mission_id::vehicle_001' or 'vehicle_001'). "
    "Return valid JSON only."
)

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


class QAState(TypedDict, total=False):
    """Typed LangGraph state for planned Q&A execution over MCP tools."""

    question: str
    mission_id: str
    plan: dict[str, Any] | None
    planner_fallback: bool
    mcp_tools_used: list[str]
    search_result: dict[str, Any]
    alerts_result: dict[str, Any]
    entity_timelines: list[dict[str, Any]]
    mission_found: bool
    answer: str
    cited_frames: list[dict[str, Any]]
    retrieved_alerts: list[dict[str, Any]]
    source: str


def _strip_json_fences(raw_text: str) -> str:
    """Strip optional Markdown code fences from LLM JSON output."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


class QAAgent:
    """Mission summarization and planned, MCP-grounded follow-up Q&A agent."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_QA_MODEL,
        planner_model: str | None = None,
        planner_thinking_budget: int | None = None,
        mock_mode: bool = False,
        env_path: Path | str | None = None,
        client: Any | None = None,
        planner_client: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.mock_mode = mock_mode
        resolved_env = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
        if planner_model is None or planner_thinking_budget is None:
            load_dotenv(dotenv_path=resolved_env)

        self.planner_model = (
            planner_model
            or os.getenv("PLANNER_MODEL", "").strip()
            or DEFAULT_PLANNER_MODEL
        )
        if planner_thinking_budget is not None:
            self.planner_thinking_budget = planner_thinking_budget
        else:
            raw_budget = os.getenv("PLANNER_THINKING_BUDGET", "").strip()
            self.planner_thinking_budget = (
                int(raw_budget) if raw_budget.isdigit() else DEFAULT_PLANNER_THINKING_BUDGET
            )

        self.last_state: QAState | None = None

        if mock_mode and client is None and planner_client is None:
            self._client = None
            self._planner_client = None
            return

        if client is not None:
            self._client = client
            self._planner_client = planner_client or client
            return

        if planner_client is not None:
            self._client = None
            self._planner_client = planner_client
            return

        load_dotenv(dotenv_path=resolved_env)
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                f"GEMINI_API_KEY is missing. Set it in {resolved_env} or use mock_mode=True."
            )
        self._client = genai.Client(api_key=api_key)
        self._planner_client = self._client

    def _generate_plan(self, question: str, mission_id: str) -> QueryPlan:
        """Invoke the reasoning planner model (with thinking) to build a validated QueryPlan."""
        planner_client = self._planner_client or self._client
        if planner_client is None:
            raise RuntimeError("Planner Gemini client is not initialized.")

        prompt = (
            f"Operator question: {question}\n"
            f"Mission ID: {mission_id}\n\n"
            "Create an ordered QueryPlan selecting the MCP tools needed to answer this question."
        )
        with trace_span(
            "qa_planner",
            as_type="generation",
            model=self.planner_model,
            input={"question": question, "mission_id": mission_id},
            metadata={"thinking_budget": self.planner_thinking_budget},
        ) as span:
            response = planner_client.models.generate_content(
                model=self.planner_model,
                contents=[prompt],
                config=types.GenerateContentConfig(
                    system_instruction=PLANNER_SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=self.planner_thinking_budget,
                    ),
                ),
            )
            raw_text = getattr(response, "text", None)
            if not raw_text or not str(raw_text).strip():
                raise ValueError("Planner returned an empty response.")
            plan = QueryPlan.model_validate_json(_strip_json_fences(str(raw_text)))
            ordered_steps = sorted(plan.steps, key=lambda s: s.step_number)
            validated = QueryPlan(goal=plan.goal, steps=ordered_steps)
            span.update(output=validated.model_dump())
            return validated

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

    def _execute_default_mcp_sequence(
        self,
        question: str,
        mission_id: str,
        client: SecurityMCPClient,
    ) -> dict[str, Any]:
        """Fallback Phase 3 MCP retrieval sequence when planning is disabled or fails."""
        tools_used: list[str] = ["search_events"]
        search_res = client.search_events(query=question, mission_id=mission_id, k=5)
        if not search_res.get("found"):
            return {
                "mission_found": False,
                "mcp_tools_used": tools_used,
                "search_result": search_res,
                "alerts_result": {"found": False, "alerts": []},
                "entity_timelines": [],
            }

        tools_used.append("get_alerts")
        alerts_res = client.get_alerts(mission_id=mission_id)

        timelines: list[dict[str, Any]] = []
        for eid in search_res.get("entity_ids", []):
            tools_used.append("get_entity_timeline")
            tl_res = client.get_entity_timeline(f"{mission_id}::{eid}")
            timelines.extend(tl_res.get("timelines", []))

        return {
            "mission_found": True,
            "mcp_tools_used": tools_used,
            "search_result": search_res,
            "alerts_result": alerts_res,
            "entity_timelines": timelines,
        }

    def _execute_planned_mcp_steps(
        self,
        plan: dict[str, Any],
        question: str,
        mission_id: str,
        client: SecurityMCPClient,
    ) -> dict[str, Any]:
        """Execute a validated QueryPlan's MCP tool steps in exact step order."""
        tools_used: list[str] = []
        search_res: dict[str, Any] = {}
        alerts_res: dict[str, Any] = {}
        timelines: list[dict[str, Any]] = []
        mission_found = True

        ordered_steps = sorted(plan.get("steps", []), key=lambda s: s.get("step_number", 0))
        for step in ordered_steps:
            tool_name = step["tool_name"]
            args = dict(step.get("arguments") or {})

            if tool_name == "search_events":
                args.setdefault("query", question)
                args.setdefault("mission_id", mission_id)
                args.setdefault("k", 5)
                res = client.call_tool_sync("search_events", args)
                tools_used.append("search_events")
                search_res = res
                if res.get("found") is False:
                    mission_found = False
            elif tool_name == "get_alerts":
                args.setdefault("mission_id", mission_id)
                res = client.call_tool_sync("get_alerts", args)
                tools_used.append("get_alerts")
                alerts_res = res
                if res.get("found") is False:
                    mission_found = False
            elif tool_name == "get_entity_timeline":
                raw_eid = str(args.get("entity_id", "")).strip()
                if raw_eid:
                    scoped_eid = raw_eid if "::" in raw_eid else f"{mission_id}::{raw_eid}"
                    res = client.call_tool_sync("get_entity_timeline", {"entity_id": scoped_eid})
                    tools_used.append("get_entity_timeline")
                    timelines.extend(res.get("timelines", []))

        return {
            "mission_found": mission_found,
            "mcp_tools_used": tools_used,
            "search_result": search_res,
            "alerts_result": alerts_res,
            "entity_timelines": timelines,
        }

    def _build_qa_graph(self, mcp_client: SecurityMCPClient) -> Any:
        """Build the 3-node LangGraph Q&A workflow: planner -> execute_tools -> synthesize."""

        def _planner_node(state: QAState) -> dict[str, Any]:
            if self.mock_mode and self._planner_client is None:
                return {"plan": None, "planner_fallback": True}

            try:
                plan = self._generate_plan(state["question"], state["mission_id"])
                return {
                    "plan": plan.model_dump(),
                    "planner_fallback": False,
                }
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Reasoning planner failed for mission '%s' [%s: %s]; falling back to default MCP retrieval.",
                    state["mission_id"],
                    type(exc).__name__,
                    exc,
                    exc_info=True,
                )
                return {"plan": None, "planner_fallback": True}

        def _execute_tools_node(state: QAState) -> dict[str, Any]:
            plan = state.get("plan")
            if plan:
                return self._execute_planned_mcp_steps(
                    plan,
                    state["question"],
                    state["mission_id"],
                    mcp_client,
                )
            return self._execute_default_mcp_sequence(
                state["question"],
                state["mission_id"],
                mcp_client,
            )

        def _synthesize_node(state: QAState) -> dict[str, Any]:
            question = state["question"]
            mission_id = state["mission_id"]

            if not state.get("mission_found", True):
                return {
                    "answer": f"Mission '{mission_id}' was not found in the mission index.",
                    "cited_frames": [],
                    "retrieved_alerts": [],
                    "source": "fallback",
                }

            search_res = state.get("search_result") or {}
            alerts_res = state.get("alerts_result") or {}
            timelines = state.get("entity_timelines") or []

            retrieved_frames = list(search_res.get("events", []))
            retrieved_alerts = list(alerts_res.get("alerts", []))
            summary_lines = [
                tl["summary_line"]
                for tl in timelines
                if isinstance(tl, dict) and tl.get("summary_line")
            ]
            episodic_context = {
                "entity_visits": timelines,
                "summary_lines": summary_lines,
            }
            overview = {
                "mission_id": mission_id,
                "summary": search_res.get("summary", ""),
                "frame_count": search_res.get("frame_count", len(retrieved_frames)),
                "zone_counts": search_res.get("zone_counts", {}),
                "entity_counts": search_res.get("entity_counts", {}),
                "alerts": retrieved_alerts,
                "frames": retrieved_frames,
            }

            if self.mock_mode or self._client is None:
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

        builder = StateGraph(QAState)
        builder.add_node("planner", _planner_node)
        builder.add_node("execute_tools", _execute_tools_node)
        builder.add_node("synthesize", _synthesize_node)
        builder.add_edge(START, "planner")
        builder.add_edge("planner", "execute_tools")
        builder.add_edge("execute_tools", "synthesize")
        builder.add_edge("synthesize", END)
        return builder.compile()

    def answer_followup(
        self,
        question: str,
        mission_id: str,
        index_store: HybridFrameIndex | None = None,
        *,
        mcp_client: SecurityMCPClient | None = None,
    ) -> dict[str, Any]:
        """Answer a follow-up question via planner -> ordered MCP tool calls -> grounded synthesis."""
        client = mcp_client or (
            SecurityMCPClient(index_store=index_store) if index_store is not None else None
        )
        if client is None:
            raise ValueError("Provide either index_store or mcp_client to answer_followup.")

        qa_graph = self._build_qa_graph(client)
        with trace_span(
            "qa_graph_run",
            as_type="chain",
            input={"question": question, "mission_id": mission_id},
            metadata={"planner_model": self.planner_model},
            flush_on_exit=True,
        ) as span:
            final_state: QAState = qa_graph.invoke(
                {"question": question, "mission_id": mission_id}
            )
            span.update(
                output={
                    "source": final_state.get("source", "fallback"),
                    "planner_fallback": bool(final_state.get("planner_fallback", False)),
                    "mcp_tools_used": final_state.get("mcp_tools_used", []),
                }
            )
        self.last_state = final_state
        return {
            "answer": final_state["answer"],
            "cited_frames": final_state.get("cited_frames", []),
            "retrieved_alerts": final_state.get("retrieved_alerts", []),
            "source": final_state.get("source", "fallback"),
            "mcp_tools_used": final_state.get("mcp_tools_used", []),
            "plan": final_state.get("plan"),
            "planner_fallback": bool(final_state.get("planner_fallback", False)),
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

        context = episodic_context or {"entity_visits": [], "summary_lines": []}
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
