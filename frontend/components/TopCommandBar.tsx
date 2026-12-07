"use client";

import {
  Activity,
  AlertTriangle,
  Cpu,
  Film,
  Radar,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Upload,
} from "lucide-react";
import type {
  HealthResponse,
  MissionListItem,
  MissionOverview,
} from "@/lib/types";

interface TopCommandBarProps {
  health: HealthResponse | null;
  healthError: boolean;
  missions: MissionListItem[];
  selectedMissionId: string;
  overview: MissionOverview | null;
  onSelectMission: (missionId: string) => void;
  onOpenUploadModal: () => void;
  onRetryConnection: () => void;
  isLoading: boolean;
}

export function TopCommandBar({
  health,
  healthError,
  missions,
  selectedMissionId,
  overview,
  onSelectMission,
  onOpenUploadModal,
  onRetryConnection,
  isLoading,
}: TopCommandBarProps) {
  const totalSampled =
    overview?.metrics?.total_frames_sampled ?? overview?.frame_count ?? 0;
  const keyframesSent =
    overview?.metrics?.keyframes_sent ?? overview?.frame_count ?? 0;
  const reductionPct = overview?.metrics?.reduction_pct ?? 0;
  const alertsTriggered = overview?.alerts?.length ?? 0;
  const criticalCount =
    overview?.alerts?.filter((a) => a.severity === "CRITICAL").length ?? 0;

  return (
    <header className="space-y-4">
      {/* Top Bar */}
      <div className="flex flex-col gap-3 rounded-xl border border-slate-800/90 bg-zinc-950/90 px-4 py-3.5 shadow-lg shadow-black/40 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border border-cyan-500/30 bg-cyan-500/10 text-cyan-400">
            <Radar className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2.5">
              <h1 className="text-base font-semibold tracking-tight text-slate-100 sm:text-lg">
                FlytBase Drone Security Analyst
              </h1>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                  healthError
                    ? "border-rose-500/40 bg-rose-500/10 text-rose-300"
                    : health
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                    : "border-amber-500/40 bg-amber-500/10 text-amber-300"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    healthError
                      ? "bg-rose-400"
                      : health
                      ? "bg-emerald-400 animate-pulse"
                      : "bg-amber-400 animate-pulse"
                  }`}
                />
                {healthError
                  ? "Backend Offline"
                  : health
                  ? health.mock_mode
                    ? "API Online (Mock VLM)"
                    : "API Online (Live Gemini)"
                  : "Connecting..."}
              </span>
            </div>
            <p className="text-xs text-slate-400 font-mono">
              {health
                ? `Vision: ${health.models.vision} · Q&A: ${health.models.qa} · Index: ${health.models.embedding}`
                : "Autonomous Perimeter Intelligence & Deterministic Alerting"}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2">
            <label
              htmlFor="mission-select"
              className="text-xs font-medium uppercase tracking-wider text-slate-400"
            >
              Mission
            </label>
            <select
              id="mission-select"
              value={selectedMissionId}
              onChange={(e) => onSelectMission(e.target.value)}
              disabled={missions.length === 0 || isLoading}
              className="rounded-lg border border-slate-700/80 bg-slate-900 px-3 py-1.5 text-sm text-slate-100 outline-none transition focus:border-cyan-500/60 focus:ring-1 focus:ring-cyan-500/40 disabled:opacity-50"
            >
              {missions.length === 0 ? (
                <option value="">No missions loaded</option>
              ) : (
                missions.map((m) => (
                  <option key={m.mission_id} value={m.mission_id}>
                    {m.name} ({m.alert_count} alerts)
                  </option>
                ))
              )}
            </select>
          </div>

          <button
            type="button"
            onClick={onRetryConnection}
            title="Refresh backend & mission state"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-slate-600 hover:bg-slate-800 hover:text-white"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`} />
            Refresh
          </button>

          <button
            type="button"
            onClick={onOpenUploadModal}
            className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3.5 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25 hover:text-white"
          >
            <Upload className="h-3.5 w-3.5" />
            Upload &amp; Analyze Clip
          </button>
        </div>
      </div>

      {/* 4 Compact KPI Cards */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800/80 bg-zinc-950/80 px-4 py-3">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Frames Sampled</span>
            <Film className="h-4 w-4 text-slate-500" />
          </div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-slate-100">
              {totalSampled}
            </span>
            <span className="text-[11px] text-slate-500">1 FPS stream</span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-zinc-950/80 px-4 py-3">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Keyframes Analyzed</span>
            <Cpu className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-cyan-300">
              {keyframesSent}
            </span>
            <span className="text-[11px] text-slate-500">VLM-inspected</span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-zinc-950/80 px-4 py-3">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>API Cost Saved</span>
            <Activity className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-emerald-400">
              {reductionPct.toFixed(1)}%
            </span>
            <span className="text-[11px] text-slate-500">Motion gated</span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-zinc-950/80 px-4 py-3">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Alerts Triggered</span>
            {criticalCount > 0 ? (
              <ShieldAlert className="h-4 w-4 text-rose-400" />
            ) : (
              <AlertTriangle className="h-4 w-4 text-amber-400" />
            )}
          </div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span
              className={`font-mono text-2xl font-semibold ${
                criticalCount > 0
                  ? "text-rose-400"
                  : alertsTriggered > 0
                  ? "text-amber-300"
                  : "text-emerald-400"
              }`}
            >
              {alertsTriggered}
            </span>
            <span className="text-[11px] text-slate-500">
              {criticalCount > 0
                ? `${criticalCount} CRITICAL`
                : alertsTriggered > 0
                ? "WARNING active"
                : "All clear"}
            </span>
          </div>
        </div>
      </div>

      {/* Full-Width 1-Sentence AI Mission Summary Banner */}
      <div className="flex items-start gap-3 rounded-xl border border-cyan-500/25 bg-gradient-to-r from-cyan-950/35 via-slate-900/90 to-zinc-950 px-4 py-3">
        <Sparkles className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />
        <div className="min-w-0 flex-1">
          <span className="mr-2 text-[11px] font-semibold uppercase tracking-wider text-cyan-400">
            AI Mission Summary
          </span>
          <span className="text-sm text-slate-200">
            {overview?.summary ??
              "Select or upload a patrol mission to inspect keyframes, telemetry, and deterministic alerts."}
          </span>
        </div>
      </div>
    </header>
  );
}
