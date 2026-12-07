"use client";

import { useState, type FormEvent } from "react";
import { Filter, Loader2, Search, Terminal } from "lucide-react";
import { searchMissionFrames } from "@/lib/api";
import type { IndexedFrame } from "@/lib/types";

interface SearchLogsTabProps {
  missionId: string;
  logs: string[];
  onSelectFrame: (frameId: string) => void;
}

const EXAMPLE_CHIPS = [
  { label: "truck", q: "", object_type: "truck", zone: "" },
  {
    label: "suspicious midnight gate",
    q: "suspicious midnight gate",
    object_type: "",
    zone: "",
  },
  { label: "garage", q: "", object_type: "", zone: "GARAGE" },
] as const;

export function SearchLogsTab({
  missionId,
  logs,
  onSelectFrame,
}: SearchLogsTabProps) {
  const [queryText, setQueryText] = useState("");
  const [objectType, setObjectType] = useState("");
  const [zone, setZone] = useState("");
  const [startSec, setStartSec] = useState("");
  const [endSec, setEndSec] = useState("");
  const [results, setResults] = useState<IndexedFrame[] | null>(null);
  const [searchMode, setSearchMode] = useState<string | null>(null);
  const [isSearching, setIsSearching] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function executeSearch(
    nextQ: string,
    nextObj: string,
    nextZone: string,
    nextStartSec: string,
    nextEndSec: string
  ) {
    if (!missionId) return;
    setIsSearching(true);
    setError(null);
    const parsedStart =
      nextStartSec.trim() !== "" && !Number.isNaN(Number(nextStartSec))
        ? Number(nextStartSec)
        : undefined;
    const parsedEnd =
      nextEndSec.trim() !== "" && !Number.isNaN(Number(nextEndSec))
        ? Number(nextEndSec)
        : undefined;
    try {
      const res = await searchMissionFrames(missionId, {
        q: nextQ || undefined,
        object_type: nextObj || undefined,
        zone: nextZone || undefined,
        start_sec: parsedStart,
        end_sec: parsedEnd,
        top_k: 8,
      });
      setResults(res.results);
      setSearchMode(res.mode);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Search failed.");
    } finally {
      setIsSearching(false);
    }
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    void executeSearch(queryText, objectType, zone, startSec, endSec);
  }

  function handleChipClick(chip: (typeof EXAMPLE_CHIPS)[number]) {
    setQueryText(chip.q);
    setObjectType(chip.object_type);
    setZone(chip.zone);
    setStartSec("");
    setEndSec("");
    void executeSearch(chip.q, chip.object_type, chip.zone, "", "");
  }

  return (
    <div className="space-y-4">
      <form onSubmit={handleSubmit} className="space-y-2.5">
        <div className="flex gap-2">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
            <input
              type="text"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder="Semantic search (e.g. dark figure near main gate)..."
              className="w-full rounded-lg border border-slate-700/80 bg-slate-900 py-2 pl-9 pr-3 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-cyan-500/60"
            />
          </div>
          <button
            type="submit"
            disabled={isSearching}
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3.5 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-50"
          >
            {isSearching ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Search className="h-3.5 w-3.5" />
            )}
            Search
          </button>
        </div>

        {/* Structured Filters */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
            <Filter className="h-3 w-3" />
            Filters:
          </span>
          <select
            value={objectType}
            onChange={(e) => setObjectType(e.target.value)}
            className="rounded-md border border-slate-700/80 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 outline-none"
          >
            <option value="">All Object Types</option>
            <option value="truck">Truck / Pickup</option>
            <option value="vehicle">Any Vehicle</option>
            <option value="person">Person</option>
          </select>

          <select
            value={zone}
            onChange={(e) => setZone(e.target.value)}
            className="rounded-md border border-slate-700/80 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 outline-none"
          >
            <option value="">All Zones</option>
            <option value="MAIN_GATE">MAIN_GATE</option>
            <option value="DRIVEWAY">DRIVEWAY</option>
            <option value="GARAGE">GARAGE</option>
          </select>

          <input
            type="number"
            min={0}
            step={1}
            value={startSec}
            onChange={(e) => setStartSec(e.target.value)}
            placeholder="Start s"
            aria-label="Start time in seconds"
            className="w-20 rounded-md border border-slate-700/80 bg-slate-900 px-2 py-1 font-mono text-xs text-slate-200 placeholder-slate-500 outline-none focus:border-cyan-500/60"
          />
          <input
            type="number"
            min={0}
            step={1}
            value={endSec}
            onChange={(e) => setEndSec(e.target.value)}
            placeholder="End s"
            aria-label="End time in seconds"
            className="w-20 rounded-md border border-slate-700/80 bg-slate-900 px-2 py-1 font-mono text-xs text-slate-200 placeholder-slate-500 outline-none focus:border-cyan-500/60"
          />

          <div className="ml-auto flex flex-wrap gap-1.5">
            {EXAMPLE_CHIPS.map((chip) => (
              <button
                key={chip.label}
                type="button"
                onClick={() => handleChipClick(chip)}
                className="rounded-full border border-slate-700 bg-slate-900/80 px-2.5 py-0.5 text-[11px] text-cyan-300 transition hover:border-cyan-500/50 hover:bg-slate-800"
              >
                {chip.label}
              </button>
            ))}
          </div>
        </div>
      </form>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Search Results */}
      {results !== null && (
        <div className="space-y-2">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>
              Matched <strong className="text-slate-200">{results.length}</strong>{" "}
              frame(s) via <span className="font-mono text-cyan-300">{searchMode}</span>
            </span>
            <button
              type="button"
              onClick={() => {
                setResults(null);
                setSearchMode(null);
              }}
              className="text-slate-400 hover:text-slate-200"
            >
              Clear
            </button>
          </div>

          {results.length === 0 ? (
            <div className="rounded-lg border border-slate-800 bg-slate-900/40 p-4 text-center text-xs text-slate-400">
              No matching frames found for this query.
            </div>
          ) : (
            <div className="max-h-56 space-y-2 overflow-y-auto pr-1">
              {results.map((frame) => (
                <button
                  key={frame.frame_id}
                  type="button"
                  onClick={() => onSelectFrame(frame.frame_id)}
                  className="w-full rounded-lg border border-slate-800 bg-slate-900/70 p-2.5 text-left transition hover:border-cyan-500/50 hover:bg-slate-900"
                >
                  <div className="flex items-center justify-between font-mono text-[11px]">
                    <span className="text-cyan-300">
                      {frame.frame_id} · {frame.clock_time} · {frame.zone}
                    </span>
                    {typeof frame.score === "number" && (
                      <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-emerald-300">
                        sim {frame.score.toFixed(2)}
                      </span>
                    )}
                  </div>
                  <p className="mt-1 text-xs text-slate-200">{frame.caption}</p>
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Formatted Episodic Security Logs */}
      <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
        <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-slate-300">
          <Terminal className="h-3.5 w-3.5 text-emerald-400" />
          Mission Security Event Logs ({logs.length})
        </div>
        {logs.length === 0 ? (
          <p className="text-xs text-slate-500">
            No entity detections logged for this mission yet.
          </p>
        ) : (
          <ul className="max-h-48 space-y-1.5 overflow-y-auto pr-1 font-mono text-xs text-slate-300">
            {logs.map((line, idx) => (
              <li
                key={`${idx}-${line.slice(0, 20)}`}
                className="rounded border border-slate-800/70 bg-slate-900/60 px-2.5 py-1.5"
              >
                {line}
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
