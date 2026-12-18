"""Official MCP server & client exposing drone security search, alerts, and entity timelines."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from typing import Any, Coroutine, Sequence, TypeVar

from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters
from mcp.server.mcpserver import MCPServer

from app.index_store import DEFAULT_DB_PATH, HybridFrameIndex
from app.memory_engine import EpisodicMemoryEngine
from app.observability import trace_span
from app.schemas import DetectedObject, FrameAnalysis, TelemetryPacket

_T = TypeVar("_T")


def rehydrate_frames(frame_dicts: Sequence[dict[str, Any]]) -> list[FrameAnalysis]:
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


def split_entity_visits(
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


def build_episodic_visit_context(frames: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Replay EpisodicMemoryEngine over stored frames to summarize distinct visits vs keyframes."""
    if not frames:
        return {"entity_visits": [], "summary_lines": []}

    analyses = rehydrate_frames(frames)
    memory = EpisodicMemoryEngine()
    snapshot = memory.snapshot()
    for frame in analyses:
        snapshot = memory.ingest(frame)

    frame_zone_by_id = {f.frame_id: f.telemetry.zone for f in analyses}
    entity_visits: list[dict[str, Any]] = []
    summary_lines: list[str] = []

    for entity in snapshot.entities.values():
        sighting_zones = [frame_zone_by_id.get(fid, entity.zones[0]) for fid in entity.frame_ids]
        visits = split_entity_visits(
            entity.timestamps,
            entity.clock_times,
            sighting_zones,
            entity.frame_ids,
        )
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


def create_mcp_server(index_store: HybridFrameIndex) -> MCPServer:
    """Create an official MCPServer backed by HybridFrameIndex."""
    server = MCPServer(
        name="flytbase-drone-security",
        instructions="Drone security mission search, alerts, and entity timeline tools.",
    )

    @server.tool()
    def search_events(query: str, mission_id: str, k: int = 5) -> dict[str, Any]:
        """Search mission frames semantically via FAISS + SQLite overview."""
        overview = index_store.get_mission_overview(mission_id)
        if overview is None:
            return {
                "found": False,
                "mission_id": mission_id,
                "summary": "",
                "frame_count": 0,
                "zone_counts": {},
                "entity_counts": {},
                "entity_ids": [],
                "events": [],
            }

        events = (
            index_store.query_semantic(mission_id, query, top_k=max(1, k))
            if query.strip()
            else overview["frames"][: max(1, k)]
        )
        episodic = build_episodic_visit_context(overview["frames"])
        return {
            "found": True,
            "mission_id": mission_id,
            "summary": overview["summary"],
            "frame_count": overview["frame_count"],
            "zone_counts": overview["zone_counts"],
            "entity_counts": overview["entity_counts"],
            "entity_ids": [ent["entity_id"] for ent in episodic["entity_visits"]],
            "events": events,
        }

    @server.tool()
    def get_alerts(mission_id: str) -> dict[str, Any]:
        """Return all persisted security alerts and severity counts for a mission."""
        overview = index_store.get_mission_overview(mission_id)
        if overview is None:
            return {
                "found": False,
                "mission_id": mission_id,
                "alerts": [],
                "alert_counts_by_severity": {},
            }
        return {
            "found": True,
            "mission_id": mission_id,
            "alerts": overview["alerts"],
            "alert_counts_by_severity": overview["alert_counts_by_severity"],
        }

    @server.tool()
    def get_entity_timeline(entity_id: str) -> dict[str, Any]:
        """Return chronological episodic visit timeline(s) for an entity_id or 'mission_id::entity_id'."""
        scoped_mission_id: str | None = None
        target_entity = entity_id.strip()
        if "::" in target_entity:
            scoped_mission_id, target_entity = target_entity.split("::", 1)
            scoped_mission_id = scoped_mission_id.strip() or None
            target_entity = target_entity.strip()

        if scoped_mission_id is not None:
            mission_ids = [scoped_mission_id]
        else:
            mission_ids = [m["mission_id"] for m in index_store.list_missions()]

        timelines: list[dict[str, Any]] = []
        target_lower = target_entity.lower()
        for mid in mission_ids:
            frames = index_store.get_mission_frames(mid)
            if not frames:
                continue
            episodic = build_episodic_visit_context(frames)
            for ent in episodic["entity_visits"]:
                if (
                    ent["entity_id"].lower() == target_lower
                    or ent["canonical_label"].lower() == target_lower
                    or any(alias.lower() == target_lower for alias in ent.get("aliases", []))
                ):
                    timelines.append({"mission_id": mid, **ent})

        return {
            "found": bool(timelines),
            "entity_id": entity_id,
            "timelines": timelines,
        }

    return server


def _run_coro_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Execute an async coroutine safely from either sync code or an active event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _decode_tool_result(result: Any) -> dict[str, Any]:
    """Extract JSON dict payload from an MCP CallToolResult."""
    if getattr(result, "is_error", False):
        error_text = ""
        if getattr(result, "content", None):
            error_text = getattr(result.content[0], "text", "") or ""
        raise RuntimeError(f"MCP tool execution failed: {error_text}")

    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured

    content = getattr(result, "content", None) or []
    for block in content:
        text = getattr(block, "text", None)
        if text:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
            return {"result": parsed}
    return {}


class SecurityMCPClient:
    """MCP client calling tools on the FlytBase MCPServer (in-memory or stdio transport)."""

    def __init__(
        self,
        *,
        index_store: HybridFrameIndex | None = None,
        server: MCPServer | None = None,
        server_params: StdioServerParameters | None = None,
    ) -> None:
        if server is not None:
            self._target: MCPServer | StdioServerParameters = server
        elif server_params is not None:
            self._target = server_params
        elif index_store is not None:
            self._target = create_mcp_server(index_store)
        else:
            raise ValueError("Provide index_store, server, or server_params to SecurityMCPClient.")

    async def list_tools(self) -> list[str]:
        """List registered MCP tool names from the server."""
        async with Client(self._target) as client:
            result = await client.list_tools()
            return [tool.name for tool in result.tools]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke a named MCP tool asynchronously and return its decoded JSON dict."""
        with trace_span(
            f"mcp.{name}",
            as_type="tool",
            input=arguments,
            metadata={"mcp_tool": name},
        ) as span:
            async with Client(self._target) as client:
                result = await client.call_tool(name, arguments)
                decoded = _decode_tool_result(result)
                span.update(output={"found": decoded.get("found")})
                return decoded

    def list_tools_sync(self) -> list[str]:
        """Synchronous wrapper for list_tools."""
        return _run_coro_sync(self.list_tools())

    def call_tool_sync(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Synchronous wrapper for call_tool."""
        return _run_coro_sync(self.call_tool(name, arguments))

    def search_events(self, query: str, mission_id: str, k: int = 5) -> dict[str, Any]:
        """Call the search_events MCP tool."""
        return self.call_tool_sync(
            "search_events",
            {"query": query, "mission_id": mission_id, "k": k},
        )

    def get_alerts(self, mission_id: str) -> dict[str, Any]:
        """Call the get_alerts MCP tool."""
        return self.call_tool_sync("get_alerts", {"mission_id": mission_id})

    def get_entity_timeline(self, entity_id: str) -> dict[str, Any]:
        """Call the get_entity_timeline MCP tool."""
        return self.call_tool_sync("get_entity_timeline", {"entity_id": entity_id})


def main() -> None:
    """Run the FlytBase Drone Security MCP server over stdio."""
    db_path = os.getenv("MISSIONS_DB_PATH", str(DEFAULT_DB_PATH))
    store = HybridFrameIndex(db_path)
    try:
        server = create_mcp_server(store)
        server.run(transport="stdio")
    finally:
        store.close()


if __name__ == "__main__":
    main()
