"use client";

import { useState, type FormEvent } from "react";
import { Loader2, Play, Zap } from "lucide-react";
import { simulateMissionEvent } from "@/lib/api";
import type { SimulateRequest, SimulateResponse } from "@/lib/types";

interface SimulatorTabProps {
  missionId: string;
  onMissionUpdated: (selectFrameId?: string) => Promise<void>;
}

const PRESETS: Array<{ label: string; payload: SimulateRequest }> = [
  {
    label: "Simulate Midnight Gate Loitering",
    payload: {
      clock_time: "00:00:15",
      zone: "MAIN_GATE",
      object_type: "person",
      description: "suspicious person in dark hoodie",
      activity: "Loitering near main gate",
      dwell_duration_sec: 15,
    },
  },
  {
    label: "Simulate Repeat Blue Ford F150",
    payload: {
      clock_time: "23:59:58",
      zone: "DRIVEWAY",
      object_type: "vehicle",
      description: "blue Ford F150 pickup",
      activity: "Vehicle re-entering driveway",
      dwell_duration_sec: 0,
    },
  },
  {
    label: "Simulate Benign Daytime Delivery",
    payload: {
      clock_time: "12:15:00",
      zone: "DRIVEWAY",
      object_type: "vehicle",
      description: "white parcel delivery van",
      activity: "Routine daytime parcel drop-off",
      dwell_duration_sec: 0,
    },
  },
];

export function SimulatorTab({
  missionId,
  onMissionUpdated,
}: SimulatorTabProps) {
  const [form, setForm] = useState<SimulateRequest>(PRESETS[0].payload);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [lastResult, setLastResult] = useState<SimulateResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function runSimulation(payload: SimulateRequest) {
    if (!missionId) return;
    setIsSubmitting(true);
    setError(null);
    try {
      const res = await simulateMissionEvent(missionId, payload);
      setLastResult(res);
      const latestAddedId =
        res.added_frames[res.added_frames.length - 1]?.frame_id;
      await onMissionUpdated(latestAddedId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Simulation failed.");
    } finally {
      setIsSubmitting(false);
    }
  }

  function handlePreset(preset: (typeof PRESETS)[number]) {
    setForm(preset.payload);
    void runSimulation(preset.payload);
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    void runSimulation(form);
  }

  return (
    <div className="space-y-4">
      {/* 3 One-Click Preset Buttons */}
      <div>
        <div className="mb-2 flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-slate-400">
          <Zap className="h-3.5 w-3.5 text-amber-400" />
          One-Click Scenario Presets
        </div>
        <div className="flex flex-wrap gap-2">
          {PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              disabled={isSubmitting}
              onClick={() => handlePreset(preset)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-cyan-200 transition hover:border-cyan-500/60 hover:bg-slate-800 disabled:opacity-50"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      {/* Editable Form */}
      <form
        onSubmit={handleSubmit}
        className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/80 p-3.5"
      >
        <div className="grid grid-cols-2 gap-2.5">
          <div>
            <label className="block text-[11px] text-slate-400">
              Clock Time (HH:MM:SS)
            </label>
            <input
              type="text"
              value={form.clock_time}
              onChange={(e) =>
                setForm((prev) => ({ ...prev, clock_time: e.target.value }))
              }
              className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs text-slate-100 outline-none focus:border-cyan-500/60"
            />
          </div>

          <div>
            <label className="block text-[11px] text-slate-400">Zone</label>
            <select
              value={form.zone}
              onChange={(e) =>
                setForm((prev) => ({ ...prev, zone: e.target.value }))
              }
              className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs text-slate-100 outline-none"
            >
              <option value="MAIN_GATE">MAIN_GATE</option>
              <option value="RESTRICTED_PERIMETER">RESTRICTED_PERIMETER</option>
              <option value="DRIVEWAY">DRIVEWAY</option>
              <option value="GARAGE">GARAGE</option>
            </select>
          </div>

          <div>
            <label className="block text-[11px] text-slate-400">
              Object Type
            </label>
            <select
              value={form.object_type}
              onChange={(e) =>
                setForm((prev) => ({ ...prev, object_type: e.target.value }))
              }
              className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs text-slate-100 outline-none"
            >
              <option value="person">person</option>
              <option value="vehicle">vehicle</option>
            </select>
          </div>

          <div>
            <label className="block text-[11px] text-slate-400">
              Dwell Duration (sec)
            </label>
            <input
              type="number"
              min={0}
              step={1}
              value={form.dwell_duration_sec}
              onChange={(e) =>
                setForm((prev) => ({
                  ...prev,
                  dwell_duration_sec: Math.max(0, Number(e.target.value) || 0),
                }))
              }
              className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs text-slate-100 outline-none focus:border-cyan-500/60"
            />
          </div>
        </div>

        <div>
          <label className="block text-[11px] text-slate-400">
            Description
          </label>
          <input
            type="text"
            value={form.description}
            onChange={(e) =>
              setForm((prev) => ({ ...prev, description: e.target.value }))
            }
            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-500/60"
          />
        </div>

        <div>
          <label className="block text-[11px] text-slate-400">Activity</label>
          <input
            type="text"
            value={form.activity}
            onChange={(e) =>
              setForm((prev) => ({ ...prev, activity: e.target.value }))
            }
            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-500/60"
          />
        </div>

        <button
          type="submit"
          disabled={isSubmitting}
          className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-60"
        >
          {isSubmitting ? (
            <>
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Injecting Event...
            </>
          ) : (
            <>
              <Play className="h-3.5 w-3.5" />
              Inject Live Event
            </>
          )}
        </button>
      </form>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
          {error}
        </div>
      )}

      {lastResult && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-3 text-xs">
          <div className="font-semibold text-emerald-300">
            Event Injected — {lastResult.new_alerts.length} New Alert(s) Triggered
          </div>
          {lastResult.new_logs.map((log, idx) => (
            <div key={idx} className="mt-1 font-mono text-slate-300">
              {log}
            </div>
          ))}
          {lastResult.new_alerts.map((alert) => (
            <div
              key={alert.alert_id}
              className={`mt-2 rounded-md border px-2.5 py-1.5 font-mono ${
                alert.severity === "CRITICAL"
                  ? "border-rose-500/50 bg-rose-950/30 text-rose-200"
                  : "border-amber-500/50 bg-amber-950/30 text-amber-200"
              }`}
            >
              [{alert.severity}] {alert.rule_triggered} → {alert.recommended_drone_action}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
