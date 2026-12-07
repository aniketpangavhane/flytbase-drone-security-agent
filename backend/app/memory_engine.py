"""Stateful episodic memory engine for cross-frame entity and dwell tracking."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Final

from pydantic import Field

from app.schemas import DetectedObject, FrameAnalysis, StrictSchema

COLOR_ALIASES: Final[dict[str, str]] = {
    "black": "black",
    "white": "white",
    "silver": "silver",
    "gray": "gray",
    "grey": "gray",
    "red": "red",
    "blue": "blue",
    "green": "green",
    "yellow": "yellow",
    "orange": "orange",
    "brown": "brown",
    "tan": "tan",
    "gold": "gold",
    "dark": "dark",
    "light": "light",
}

HUE_COLORS: Final[frozenset[str]] = frozenset(
    set(COLOR_ALIASES.values()) - {"dark", "light"}
)

VEHICLE_SYNONYMS: Final[dict[str, str]] = {
    "f150": "truck",
    "f250": "truck",
    "silverado": "truck",
    "tacoma": "truck",
    "tundra": "truck",
    "pickup": "truck",
    "truck": "truck",
    "lorry": "truck",
    "sedan": "car",
    "coupe": "car",
    "hatchback": "car",
    "car": "car",
    "civic": "car",
    "camry": "car",
    "accord": "car",
    "suv": "suv",
    "crossover": "suv",
    "jeep": "suv",
    "van": "van",
    "minivan": "van",
    "sprinter": "van",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "bike": "motorcycle",
}

VEHICLE_OBJECT_TYPES: Final[frozenset[str]] = frozenset(
    {"vehicle", *VEHICLE_SYNONYMS.keys()}
)
PERSON_OBJECT_TYPES: Final[frozenset[str]] = frozenset(
    {"person", "pedestrian", "human", "figure", "intruder", "man", "woman"}
)
STOPWORDS: Final[frozenset[str]] = frozenset(
    {"a", "an", "the", "near", "at", "in", "on", "by", "of", "and", "with", "parked", "moving", "standing"}
)


class EntityRecord(StrictSchema):
    """Cross-frame identity and visit history for a detected object."""

    entity_id: str = Field(min_length=1)
    object_type: str = Field(min_length=1)
    canonical_label: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    visit_count: int = Field(ge=1)
    first_seen_sec: float = Field(ge=0.0)
    last_seen_sec: float = Field(ge=0.0)
    timestamps: list[float] = Field(default_factory=list)
    clock_times: list[str] = Field(default_factory=list)
    zones: list[str] = Field(default_factory=list)
    frame_ids: list[str] = Field(default_factory=list)


class ZoneDwellState(StrictSchema):
    """Continuous person dwell-time state within a single patrol zone."""

    zone: str = Field(min_length=1)
    person_present: bool
    first_seen_sec: float = Field(ge=0.0)
    last_seen_sec: float = Field(ge=0.0)
    dwell_time_sec: float = Field(ge=0.0)
    visit_episode: int = Field(ge=1)
    frame_ids: list[str] = Field(default_factory=list)


class MemorySnapshot(StrictSchema):
    """Immutable snapshot of episodic memory returned after frame ingestion."""

    entities: dict[str, EntityRecord] = Field(default_factory=dict)
    zone_dwells: dict[str, ZoneDwellState] = Field(default_factory=dict)
    security_logs: list[str] = Field(default_factory=list)
    latest_frame_entity_ids: list[str] = Field(default_factory=list)


def _normalize_object_type(object_type: str) -> str:
    lowered = object_type.strip().lower()
    if lowered in VEHICLE_OBJECT_TYPES:
        return "vehicle"
    if lowered in PERSON_OBJECT_TYPES:
        return "person"
    return lowered


def _tokenize_description(description: str) -> list[str]:
    collapsed = re.sub(r"\bf[\s-]+(150|250)\b", r"f\1", description.lower())
    cleaned = re.sub(r"[^a-z0-9\s]", " ", collapsed)
    return [tok for tok in cleaned.split() if tok and tok not in STOPWORDS]


def _extract_signature(
    object_type: str,
    description: str,
) -> tuple[str, str | None, str | None, frozenset[str]]:
    """Extract normalized (type, color, category, normalized_tokens)."""
    norm_type = _normalize_object_type(object_type)
    raw_tokens = _tokenize_description(description)

    colors_found: list[str] = []
    category: str | None = None
    canonical_tokens: set[str] = set()

    for tok in raw_tokens:
        if tok in COLOR_ALIASES:
            colors_found.append(COLOR_ALIASES[tok])
            canonical_tokens.add(COLOR_ALIASES[tok])
        elif tok in VEHICLE_SYNONYMS:
            mapped = VEHICLE_SYNONYMS[tok]
            if category is None:
                category = mapped
            canonical_tokens.add(mapped)
        else:
            canonical_tokens.add(tok)

    # Prefer explicit hue over generic dark/light modifier when both appear.
    hue = next((c for c in colors_found if c in HUE_COLORS), None)
    color = hue or (colors_found[0] if colors_found else None)

    if norm_type == "vehicle" and category is None and object_type.strip().lower() in VEHICLE_SYNONYMS:
        category = VEHICLE_SYNONYMS[object_type.strip().lower()]

    return norm_type, color, category, frozenset(canonical_tokens)


def _format_security_log(description: str, zone: str, clock_time: str) -> str:
    """Format a single sighting in FlytBase's readable security log style."""
    clean = description.strip().rstrip(".")
    formatted = clean[0].upper() + clean[1:] if clean else "Object"
    return f"{formatted} spotted at {zone}, {clock_time}."


class EpisodicMemoryEngine:
    """Tracks recurring entities, zone dwell times, and readable security logs."""

    def __init__(
        self,
        *,
        revisit_gap_sec: float = 8.0,
        dwell_reset_gap_sec: float = 20.0,
    ) -> None:
        if revisit_gap_sec < 0.0:
            raise ValueError("revisit_gap_sec must be non-negative.")
        if dwell_reset_gap_sec < 0.0:
            raise ValueError("dwell_reset_gap_sec must be non-negative.")

        self.revisit_gap_sec = revisit_gap_sec
        self.dwell_reset_gap_sec = dwell_reset_gap_sec
        self._entities: dict[str, EntityRecord] = {}
        self._signatures: dict[str, tuple[str, str | None, str | None, frozenset[str]]] = {}
        self._zone_dwells: dict[str, ZoneDwellState] = {}
        self._security_logs: list[str] = []
        self._entity_counter = 0
        self._last_timestamp_sec: float | None = None

    def _find_matching_entity(self, obj: DetectedObject) -> str | None:
        sig = _extract_signature(obj.object_type, obj.description)
        norm_type, color, category, tokens = sig

        best_id: str | None = None
        best_score = 0.0

        for entity_id, existing_sig in self._signatures.items():
            ex_type, ex_color, ex_cat, ex_tokens = existing_sig
            if ex_type != norm_type:
                continue

            # Reject conflicting explicit colors or vehicle categories.
            if color and ex_color and color != ex_color:
                continue
            if category and ex_cat and category != ex_cat:
                continue

            if norm_type == "vehicle" and color and category and color == ex_color and category == ex_cat:
                return entity_id

            union = tokens | ex_tokens
            jaccard = len(tokens & ex_tokens) / float(len(union)) if union else 0.0
            seq_ratio = SequenceMatcher(
                None,
                obj.description.lower(),
                self._entities[entity_id].canonical_label.lower(),
            ).ratio()
            score = max(jaccard, seq_ratio)
            if (jaccard >= 0.5 or seq_ratio >= 0.72) and score > best_score:
                best_score = score
                best_id = entity_id

        return best_id

    def _record_entity_sighting(
        self,
        obj: DetectedObject,
        frame: FrameAnalysis,
    ) -> str:
        ts = frame.telemetry.timestamp_sec
        zone = frame.telemetry.zone
        clock_time = frame.telemetry.clock_time
        matched_id = self._find_matching_entity(obj)

        if matched_id is None:
            self._entity_counter += 1
            norm_type = _normalize_object_type(obj.object_type)
            entity_id = f"{norm_type}_{self._entity_counter:03d}"
            self._entities[entity_id] = EntityRecord(
                entity_id=entity_id,
                object_type=norm_type,
                canonical_label=obj.description,
                aliases=[obj.description],
                visit_count=1,
                first_seen_sec=ts,
                last_seen_sec=ts,
                timestamps=[ts],
                clock_times=[clock_time],
                zones=[zone],
                frame_ids=[frame.frame_id],
            )
            self._signatures[entity_id] = _extract_signature(obj.object_type, obj.description)
            return entity_id

        record = self._entities[matched_id]
        gap = ts - record.last_seen_sec
        new_visits = record.visit_count + (1 if gap >= self.revisit_gap_sec else 0)

        aliases = list(record.aliases)
        if obj.description not in aliases:
            aliases.append(obj.description)

        zones = list(record.zones)
        if not zones or zones[-1] != zone:
            zones.append(zone)

        timestamps = [*record.timestamps, ts]
        clock_times = [*record.clock_times, clock_time]
        frame_ids = (
            [*record.frame_ids, frame.frame_id]
            if frame.frame_id not in record.frame_ids
            else list(record.frame_ids)
        )

        self._entities[matched_id] = EntityRecord(
            entity_id=record.entity_id,
            object_type=record.object_type,
            canonical_label=record.canonical_label,
            aliases=aliases,
            visit_count=new_visits,
            first_seen_sec=record.first_seen_sec,
            last_seen_sec=ts,
            timestamps=timestamps,
            clock_times=clock_times,
            zones=zones,
            frame_ids=frame_ids,
        )
        return matched_id

    def _update_zone_dwell(self, frame: FrameAnalysis) -> None:
        zone = frame.telemetry.zone
        ts = frame.telemetry.timestamp_sec
        has_person = any(
            _normalize_object_type(obj.object_type) == "person"
            for obj in frame.objects
        )
        existing = self._zone_dwells.get(zone)

        if has_person:
            if (
                existing is None
                or not existing.person_present
                or (ts - existing.last_seen_sec) > self.dwell_reset_gap_sec
            ):
                next_episode = (existing.visit_episode + 1) if existing is not None else 1
                self._zone_dwells[zone] = ZoneDwellState(
                    zone=zone,
                    person_present=True,
                    first_seen_sec=ts,
                    last_seen_sec=ts,
                    dwell_time_sec=0.0,
                    visit_episode=next_episode,
                    frame_ids=[frame.frame_id],
                )
            else:
                dwell_sec = round(ts - existing.first_seen_sec, 3)
                frame_ids = (
                    [*existing.frame_ids, frame.frame_id]
                    if frame.frame_id not in existing.frame_ids
                    else list(existing.frame_ids)
                )
                self._zone_dwells[zone] = ZoneDwellState(
                    zone=zone,
                    person_present=True,
                    first_seen_sec=existing.first_seen_sec,
                    last_seen_sec=ts,
                    dwell_time_sec=dwell_sec,
                    visit_episode=existing.visit_episode,
                    frame_ids=frame_ids,
                )
            return

        # Reset dwell state if a subsequent frame in this same zone has no person.
        if existing is not None and existing.person_present:
            self._zone_dwells[zone] = ZoneDwellState(
                zone=zone,
                person_present=False,
                first_seen_sec=ts,
                last_seen_sec=ts,
                dwell_time_sec=0.0,
                visit_episode=existing.visit_episode,
                frame_ids=[],
            )

    def ingest(self, frame: FrameAnalysis) -> MemorySnapshot:
        """Ingest one FrameAnalysis sequentially and return the updated MemorySnapshot."""
        ts = frame.telemetry.timestamp_sec
        if self._last_timestamp_sec is not None and ts < self._last_timestamp_sec:
            raise ValueError(
                f"Frames must be ingested in non-decreasing timestamp_sec order ({ts} < {self._last_timestamp_sec})."
            )
        self._last_timestamp_sec = ts

        latest_ids: list[str] = []
        for obj in frame.objects:
            entity_id = self._record_entity_sighting(obj, frame)
            if entity_id not in latest_ids:
                latest_ids.append(entity_id)
            self._security_logs.append(
                _format_security_log(
                    obj.description,
                    frame.telemetry.zone,
                    frame.telemetry.clock_time,
                )
            )

        self._update_zone_dwell(frame)
        return self.snapshot(latest_frame_entity_ids=latest_ids)

    def snapshot(self, latest_frame_entity_ids: list[str] | None = None) -> MemorySnapshot:
        """Return a deep-copied MemorySnapshot of current episodic state."""
        return MemorySnapshot(
            entities={k: v.model_copy(deep=True) for k, v in self._entities.items()},
            zone_dwells={k: v.model_copy(deep=True) for k, v in self._zone_dwells.items()},
            security_logs=list(self._security_logs),
            latest_frame_entity_ids=list(latest_frame_entity_ids or []),
        )
