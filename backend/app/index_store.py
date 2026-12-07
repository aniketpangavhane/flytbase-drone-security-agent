"""Hybrid SQLite + per-mission FAISS frame index for structured & semantic search."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable, Final, Sequence

from dotenv import load_dotenv
import faiss
from google import genai
from google.genai import types
import numpy as np

from app.memory_engine import VEHICLE_SYNONYMS
from app.schemas import FrameAnalysis, SecurityAlert

DEFAULT_DB_PATH: Final[Path] = Path(__file__).resolve().parents[1] / "data" / "missions.db"
DEFAULT_ENV_PATH: Final[Path] = Path(__file__).resolve().parents[1] / ".env"
DEFAULT_EMBED_MODEL: Final[str] = "all-MiniLM-L6-v2"
DEFAULT_GEMINI_EMBED_MODEL: Final[str] = "gemini-embedding-001"
DEFAULT_GEMINI_EMBED_DIM: Final[int] = 768
FALLBACK_EMBED_DIM: Final[int] = 128

EmbedderFn = Callable[[Sequence[str]], np.ndarray]

logger = logging.getLogger(__name__)


def _extract_embedding_values(embedding_item: Any) -> list[float]:
    """Extract float vector values from a Gemini embedding object or dict."""
    values = getattr(embedding_item, "values", None)
    if values is None and isinstance(embedding_item, dict):
        values = embedding_item.get("values")
    if not values:
        raise RuntimeError("Gemini embedding response item is missing 'values'.")
    return [float(v) for v in values]


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Convert embeddings to float32 2D array and L2-normalize in place."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size > 0:
        faiss.normalize_L2(arr)
    return arr


def _expand_semantic_tokens(text: str) -> list[str]:
    """Tokenize text and expand lightweight vehicle synonyms for hash embeddings."""
    collapsed = re.sub(r"\bf[\s-]+(150|250)\b", r"f\1", text.lower())
    tokens = re.findall(r"[a-z0-9]+", collapsed)
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        if tok in VEHICLE_SYNONYMS:
            expanded.append(VEHICLE_SYNONYMS[tok])
    return expanded


class GeminiEmbedder:
    """Lightweight cloud embedder using gemini-embedding-001 at 768 dims."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_GEMINI_EMBED_MODEL,
        output_dimensionality: int = DEFAULT_GEMINI_EMBED_DIM,
        env_path: Path | str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.output_dimensionality = output_dimensionality

        if client is not None:
            self._client = client
            return

        resolved_env = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
        load_dotenv(dotenv_path=resolved_env)
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(f"GEMINI_API_KEY is missing in {resolved_env}.")
        self._client = genai.Client(api_key=api_key)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.output_dimensionality), dtype=np.float32)

        all_vectors: list[list[float]] = []
        chunk_size = 100
        text_list = list(texts)
        config = types.EmbedContentConfig(output_dimensionality=self.output_dimensionality)

        for start in range(0, len(text_list), chunk_size):
            batch = text_list[start : start + chunk_size]
            response = self._client.models.embed_content(
                model=self.model_name,
                contents=batch,
                config=config,
            )
            embeddings = getattr(response, "embeddings", None)
            if embeddings is None:
                single = getattr(response, "embedding", None)
                embeddings = [single] if single is not None else []
            if len(embeddings) != len(batch):
                raise RuntimeError("Unexpected embedding count returned by Gemini.")
            batch_vectors = [_extract_embedding_values(emb) for emb in embeddings]
            expected_dim = len(batch_vectors[0]) if batch_vectors else 0
            if expected_dim == 0 or any(len(vec) != expected_dim for vec in batch_vectors):
                raise RuntimeError("Gemini returned empty or mismatched embedding dimensions.")
            all_vectors.extend(batch_vectors)

        return _normalize_vectors(np.asarray(all_vectors, dtype=np.float32))


def deterministic_bow_embedder(
    texts: Sequence[str],
    *,
    dim: int = FALLBACK_EMBED_DIM,
) -> np.ndarray:
    """Fast, offline-safe deterministic feature-hashing embedder for tests/fallback."""
    matrix = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        tokens = _expand_semantic_tokens(text)
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            matrix[row_idx, bucket] += sign
    return _normalize_vectors(matrix)


def _frame_to_document(
    *,
    clock_time: str,
    zone: str,
    activity: str,
    caption: str,
    objects: list[dict[str, Any]],
    risk_signals: list[str],
    log_line: str,
) -> str:
    """Build searchable text representation of an indexed frame."""
    object_parts = [
        f"{obj.get('object_type', '')}: {obj.get('description', '')}".strip(": ")
        for obj in objects
    ]
    segments = [
        f"time {clock_time}",
        f"zone {zone}",
        f"activity {activity}",
        f"caption {caption}",
        f"objects {'; '.join(object_parts)}" if object_parts else "",
        f"risks {', '.join(risk_signals)}" if risk_signals else "",
        log_line,
    ]
    return " | ".join(part for part in segments if part)


def _row_to_frame_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite frames row into a structured Python dictionary."""
    return {
        "mission_id": row["mission_id"],
        "frame_id": row["frame_id"],
        "timestamp_sec": float(row["timestamp_sec"]),
        "clock_time": row["clock_time"],
        "zone": row["zone"],
        "objects": json.loads(row["objects_json"]),
        "activity": row["activity"],
        "caption": row["caption"],
        "risk_signals": json.loads(row["risk_signals_json"]),
        "telemetry": json.loads(row["telemetry_json"]),
        "log_line": row["log_line"],
        "frame_thumbnail_b64": row["frame_thumbnail_b64"],
    }


def _row_to_alert_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite alerts row into a structured Python dictionary."""
    return {
        "alert_id": row["alert_id"],
        "mission_id": row["mission_id"],
        "timestamp": row["timestamp"],
        "zone": row["zone"],
        "severity": row["severity"],
        "rule_triggered": row["rule_triggered"],
        "message": row["message"],
        "recommended_drone_action": row["recommended_drone_action"],
        "related_frame_ids": json.loads(row["related_frame_ids_json"]),
    }


def _matches_object_query(frame_dict: dict[str, Any], query: str) -> bool:
    """Case-insensitive match across object_type, description, caption, and vehicle synonyms."""
    q = query.strip().lower()
    if not q:
        return True

    q_canonical = VEHICLE_SYNONYMS.get(q)
    haystacks: list[str] = [frame_dict["caption"].lower()]
    for obj in frame_dict["objects"]:
        obj_type = str(obj.get("object_type", "")).lower()
        desc = str(obj.get("description", "")).lower()
        haystacks.extend((obj_type, desc))

    for text in haystacks:
        if q in text:
            return True
        if q_canonical is not None:
            for tok in _expand_semantic_tokens(text):
                if tok == q_canonical or VEHICLE_SYNONYMS.get(tok) == q_canonical:
                    return True
    return False


class HybridFrameIndex:
    """SQLite + per-mission FAISS IndexFlatIP store for drone security missions."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        *,
        embedder: EmbedderFn | None = None,
        model_name: str = DEFAULT_EMBED_MODEL,
        embedding_provider: str | None = None,
        use_hash_fallback: bool = False,
        env_path: Path | str | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.model_name = model_name
        self.use_hash_fallback = use_hash_fallback
        self.env_path = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
        if embedding_provider is None:
            load_dotenv(dotenv_path=self.env_path)
            embedding_provider = os.getenv("EMBEDDING_PROVIDER", "gemini")
        self.embedding_provider = embedding_provider.strip().lower()
        self._custom_embedder = embedder
        self._gemini_embedder: GeminiEmbedder | None = None
        self._st_model: Any | None = None
        self._faiss_indexes: dict[str, tuple[faiss.IndexFlatIP, list[dict[str, Any]]]] = {}

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS missions (
                    mission_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    log_lines_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS frames (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mission_id TEXT NOT NULL,
                    frame_id TEXT NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    clock_time TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    objects_json TEXT NOT NULL,
                    activity TEXT NOT NULL,
                    caption TEXT NOT NULL,
                    risk_signals_json TEXT NOT NULL,
                    telemetry_json TEXT NOT NULL,
                    log_line TEXT NOT NULL,
                    frame_thumbnail_b64 TEXT,
                    UNIQUE(mission_id, frame_id)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT NOT NULL,
                    mission_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    rule_triggered TEXT NOT NULL,
                    message TEXT NOT NULL,
                    recommended_drone_action TEXT NOT NULL,
                    related_frame_ids_json TEXT NOT NULL,
                    PRIMARY KEY (mission_id, alert_id)
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_frames_mission_ts ON frames (mission_id, timestamp_sec)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_frames_mission_zone ON frames (mission_id, zone)"
            )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, FALLBACK_EMBED_DIM), dtype=np.float32)

        if self._custom_embedder is not None:
            return _normalize_vectors(self._custom_embedder(texts))

        if self.use_hash_fallback or self.embedding_provider in {"hash", "bow", "local_hash"}:
            return deterministic_bow_embedder(texts)

        if self.embedding_provider == "gemini":
            try:
                if self._gemini_embedder is None:
                    self._gemini_embedder = GeminiEmbedder(env_path=self.env_path)
                return self._gemini_embedder(texts)
            except Exception as exc:  # noqa: BLE001
                # Fall back cleanly to deterministic BoW if unkeyed, rate-limited, or offline.
                logger.warning(
                    "Gemini embedding call failed (%s); falling back to deterministic BoW embedder.",
                    exc,
                    exc_info=True,
                )
                self.use_hash_fallback = True
                self._faiss_indexes.clear()
                return deterministic_bow_embedder(texts)

        try:
            if self._st_model is None:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(self.model_name)
            vectors = self._st_model.encode(list(texts), convert_to_numpy=True)
            return _normalize_vectors(vectors)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Local sentence-transformer embedding failed (%s); falling back to deterministic BoW embedder.",
                exc,
                exc_info=True,
            )
            self.use_hash_fallback = True
            self._faiss_indexes.clear()
            return deterministic_bow_embedder(texts)

    def _build_faiss_for_frames(
        self,
        mission_id: str,
        frame_dicts: list[dict[str, Any]],
    ) -> tuple[faiss.IndexFlatIP, list[dict[str, Any]]] | None:
        if not frame_dicts:
            self._faiss_indexes.pop(mission_id, None)
            return None

        documents = [
            _frame_to_document(
                clock_time=f["clock_time"],
                zone=f["zone"],
                activity=f["activity"],
                caption=f["caption"],
                objects=f["objects"],
                risk_signals=f["risk_signals"],
                log_line=f["log_line"],
            )
            for f in frame_dicts
        ]
        vectors = self._embed_texts(documents)
        dim = int(vectors.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        entry = (index, frame_dicts)
        self._faiss_indexes[mission_id] = entry
        return entry

    def _get_or_rebuild_faiss(
        self,
        mission_id: str,
    ) -> tuple[faiss.IndexFlatIP, list[dict[str, Any]]] | None:
        cached = self._faiss_indexes.get(mission_id)
        if cached is not None:
            return cached

        rows = self._conn.execute(
            """
            SELECT * FROM frames
            WHERE mission_id = ?
            ORDER BY timestamp_sec ASC, id ASC
            """,
            (mission_id,),
        ).fetchall()
        frame_dicts = [_row_to_frame_dict(row) for row in rows]
        return self._build_faiss_for_frames(mission_id, frame_dicts)

    def index_mission(
        self,
        mission_id: str,
        name: str,
        frames: Sequence[FrameAnalysis],
        alerts: Sequence[SecurityAlert],
        log_lines: Sequence[str],
        metrics: dict[str, Any],
        summary: str,
        *,
        frame_thumbnails: dict[str, str] | None = None,
    ) -> None:
        """Persist a mission, its frames, and its alerts to SQLite and per-mission FAISS."""
        created_at = datetime.now(timezone.utc).isoformat()
        thumbnails = frame_thumbnails or {}

        with self._conn:
            self._conn.execute("DELETE FROM frames WHERE mission_id = ?", (mission_id,))
            self._conn.execute("DELETE FROM alerts WHERE mission_id = ?", (mission_id,))
            self._conn.execute(
                """
                INSERT OR REPLACE INTO missions (
                    mission_id, name, summary, metrics_json, log_lines_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    mission_id,
                    name,
                    summary,
                    json.dumps(metrics),
                    json.dumps(list(log_lines)),
                    created_at,
                ),
            )

            frame_dicts: list[dict[str, Any]] = []
            for idx, frame in enumerate(frames):
                objects_payload = [obj.model_dump() for obj in frame.objects]
                telemetry_payload = frame.telemetry.model_dump()
                frame_log = (
                    log_lines[idx]
                    if len(log_lines) == len(frames)
                    else frame.caption
                )
                thumb_b64 = thumbnails.get(frame.frame_id)

                self._conn.execute(
                    """
                    INSERT INTO frames (
                        mission_id, frame_id, timestamp_sec, clock_time, zone,
                        objects_json, activity, caption, risk_signals_json,
                        telemetry_json, log_line, frame_thumbnail_b64
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mission_id,
                        frame.frame_id,
                        float(frame.telemetry.timestamp_sec),
                        frame.telemetry.clock_time,
                        frame.telemetry.zone,
                        json.dumps(objects_payload),
                        frame.activity,
                        frame.caption,
                        json.dumps(list(frame.risk_signals)),
                        json.dumps(telemetry_payload),
                        frame_log,
                        thumb_b64,
                    ),
                )
                frame_dicts.append(
                    {
                        "mission_id": mission_id,
                        "frame_id": frame.frame_id,
                        "timestamp_sec": float(frame.telemetry.timestamp_sec),
                        "clock_time": frame.telemetry.clock_time,
                        "zone": frame.telemetry.zone,
                        "objects": objects_payload,
                        "activity": frame.activity,
                        "caption": frame.caption,
                        "risk_signals": list(frame.risk_signals),
                        "telemetry": telemetry_payload,
                        "log_line": frame_log,
                        "frame_thumbnail_b64": thumb_b64,
                    }
                )

            for alert in alerts:
                self._conn.execute(
                    """
                    INSERT INTO alerts (
                        alert_id, mission_id, timestamp, zone, severity,
                        rule_triggered, message, recommended_drone_action,
                        related_frame_ids_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        alert.alert_id,
                        mission_id,
                        alert.timestamp,
                        alert.zone,
                        alert.severity,
                        alert.rule_triggered,
                        alert.message,
                        alert.recommended_drone_action,
                        json.dumps(list(alert.related_frame_ids)),
                    ),
                )

        self._build_faiss_for_frames(mission_id, frame_dicts)

    def list_missions(self) -> list[dict[str, Any]]:
        """Return all stored missions ordered newest-first."""
        rows = self._conn.execute(
            """
            SELECT
                m.*,
                (SELECT COUNT(*) FROM frames f WHERE f.mission_id = m.mission_id) AS frame_count,
                (SELECT COUNT(*) FROM alerts a WHERE a.mission_id = m.mission_id) AS alert_count
            FROM missions m
            ORDER BY m.created_at DESC
            """
        ).fetchall()
        return [
            {
                "mission_id": row["mission_id"],
                "name": row["name"],
                "summary": row["summary"],
                "metrics": json.loads(row["metrics_json"]),
                "created_at": row["created_at"],
                "frame_count": int(row["frame_count"]),
                "alert_count": int(row["alert_count"]),
            }
            for row in rows
        ]

    def query_structured(
        self,
        mission_id: str,
        *,
        object_type: str | None = None,
        zone: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        keyword: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query frames for a mission using exact SQL + object/keyword filters."""
        clauses = ["mission_id = ?"]
        params: list[Any] = [mission_id]

        if zone is not None:
            clauses.append("UPPER(zone) = UPPER(?)")
            params.append(zone.strip())
        if start_sec is not None:
            clauses.append("timestamp_sec >= ?")
            params.append(float(start_sec))
        if end_sec is not None:
            clauses.append("timestamp_sec <= ?")
            params.append(float(end_sec))

        sql = f"SELECT * FROM frames WHERE {' AND '.join(clauses)} ORDER BY timestamp_sec ASC, id ASC"
        rows = self._conn.execute(sql, params).fetchall()
        results = [_row_to_frame_dict(row) for row in rows]

        if object_type is not None:
            results = [f for f in results if _matches_object_query(f, object_type)]

        if keyword is not None and keyword.strip():
            kw = keyword.strip().lower()
            filtered: list[dict[str, Any]] = []
            for f in results:
                blob = " ".join(
                    [
                        f["caption"],
                        f["activity"],
                        f["log_line"],
                        f["zone"],
                        " ".join(f["risk_signals"]),
                        " ".join(
                            f"{obj.get('object_type', '')} {obj.get('description', '')}"
                            for obj in f["objects"]
                        ),
                    ]
                ).lower()
                if kw in blob:
                    filtered.append(f)
            results = filtered

        return results

    def query_semantic(
        self,
        mission_id: str,
        query: str,
        *,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Run FAISS cosine-similarity search within a single mission."""
        if top_k <= 0 or not query.strip():
            return []

        entry = self._get_or_rebuild_faiss(mission_id)
        if entry is None:
            return []

        index, frame_dicts = entry
        if index.ntotal == 0:
            return []

        candidate_k = min(max(top_k * 4, 20), index.ntotal)
        query_vec = self._embed_texts([query])
        if query_vec.size == 0 or query_vec.ndim != 2 or query_vec.shape[1] == 0:
            return []
        if query_vec.shape[1] != index.d:
            # Dimension changed (e.g., Gemini fallback activated); rebuild index cleanly.
            logger.warning(
                "FAISS vector dimension mismatch for mission '%s' (query=%d, index=%d); rebuilding index.",
                mission_id,
                query_vec.shape[1],
                index.d,
            )
            self._faiss_indexes.pop(mission_id, None)
            rebuilt = self._get_or_rebuild_faiss(mission_id)
            if rebuilt is None:
                return []
            index, frame_dicts = rebuilt
            candidate_k = min(max(top_k * 4, 20), index.ntotal)
            if query_vec.shape[1] != index.d:
                logger.warning(
                    "Persistent FAISS dimension mismatch for mission '%s' (query=%d, index=%d); switching to BoW fallback.",
                    mission_id,
                    query_vec.shape[1],
                    index.d,
                )
                self.use_hash_fallback = True
                self._faiss_indexes.pop(mission_id, None)
                rebuilt = self._get_or_rebuild_faiss(mission_id)
                if rebuilt is None:
                    return []
                index, frame_dicts = rebuilt
                candidate_k = min(max(top_k * 4, 20), index.ntotal)
                query_vec = deterministic_bow_embedder([query])

        try:
            scores, indices = index.search(query_vec, candidate_k)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "FAISS search failed for mission '%s' (%s); rebuilding with BoW fallback.",
                mission_id,
                exc,
                exc_info=True,
            )
            self.use_hash_fallback = True
            self._faiss_indexes.pop(mission_id, None)
            rebuilt = self._get_or_rebuild_faiss(mission_id)
            if rebuilt is None:
                return []
            index, frame_dicts = rebuilt
            candidate_k = min(max(top_k * 4, 20), index.ntotal)
            query_vec = deterministic_bow_embedder([query])
            scores, indices = index.search(query_vec, candidate_k)

        candidates: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(frame_dicts):
                continue
            item = dict(frame_dicts[idx])
            item["score"] = round(float(score), 6)
            candidates.append(item)

        # Spread top results across distinct event bursts (>= 8s apart or different zone/entity)
        # so multi-visit entities (e.g. two truck crossings) are both represented.
        def _burst_signature(frame_item: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
            obj_types = tuple(
                sorted(
                    {
                        str(obj.get("object_type", "")).strip().lower()
                        for obj in frame_item.get("objects", [])
                        if str(obj.get("object_type", "")).strip()
                    }
                )
            )
            return (str(frame_item.get("zone", "")), obj_types)

        selected: list[dict[str, Any]] = []
        selected_ids: set[str] = set()
        for item in candidates:
            sig = _burst_signature(item)
            ts = float(item["timestamp_sec"])
            in_same_burst = any(
                _burst_signature(prev) == sig and abs(ts - float(prev["timestamp_sec"])) < 8.0
                for prev in selected
            )
            if not in_same_burst:
                selected.append(item)
                selected_ids.add(item["frame_id"])
                if len(selected) >= top_k:
                    break

        if len(selected) < top_k:
            for item in candidates:
                if item["frame_id"] in selected_ids:
                    continue
                selected.append(item)
                selected_ids.add(item["frame_id"])
                if len(selected) >= top_k:
                    break

        return selected

    def get_mission_frames(self, mission_id: str) -> list[dict[str, Any]]:
        """Return all stored frames for a mission ordered by timestamp."""
        rows = self._conn.execute(
            "SELECT * FROM frames WHERE mission_id = ? ORDER BY timestamp_sec ASC, id ASC",
            (mission_id,),
        ).fetchall()
        return [_row_to_frame_dict(row) for row in rows]

    def get_mission_overview(self, mission_id: str) -> dict[str, Any] | None:
        """Return mission summary, metrics, logs, alerts, frames, and object counts."""
        mission_row = self._conn.execute(
            "SELECT * FROM missions WHERE mission_id = ?",
            (mission_id,),
        ).fetchone()
        if mission_row is None:
            return None

        frames = self.get_mission_frames(mission_id)
        alert_rows = self._conn.execute(
            "SELECT * FROM alerts WHERE mission_id = ? ORDER BY timestamp ASC",
            (mission_id,),
        ).fetchall()

        alerts = [_row_to_alert_dict(row) for row in alert_rows]

        object_counts: Counter[str] = Counter()
        zone_counts: Counter[str] = Counter()
        for f in frames:
            zone_counts[f["zone"]] += 1
            for obj in f["objects"]:
                obj_type = str(obj.get("object_type", "")).strip().lower()
                if obj_type:
                    object_counts[obj_type] += 1

        alert_counts: Counter[str] = Counter(a["severity"] for a in alerts)

        return {
            "mission_id": mission_row["mission_id"],
            "name": mission_row["name"],
            "summary": mission_row["summary"],
            "metrics": json.loads(mission_row["metrics_json"]),
            "created_at": mission_row["created_at"],
            "logs": json.loads(mission_row["log_lines_json"]),
            "alerts": alerts,
            "frames": frames,
            "frame_count": len(frames),
            "entity_counts": dict(object_counts),
            "zone_counts": dict(zone_counts),
            "alert_counts_by_severity": dict(alert_counts),
        }
