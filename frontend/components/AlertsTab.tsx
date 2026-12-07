"use client";

import {
  AlertTriangle,
  CheckCircle2,
  Crosshair,
  ShieldAlert,
} from "lucide-react";
import type { SecurityAlert, SeverityLevel } from "@/lib/types";

interface AlertsTabProps {
  alerts: SecurityAlert[];
  onSelectFrame: (frameId: string) => void;
}

const SEVERITY_ORDER: Record<SeverityLevel, number> = {
  CRITICAL: 0,
  WARNING: 1,
  INFO: 2,
};

export function AlertsTab({ alerts, onSelectFrame }: AlertsTabProps) {
  const sorted = [...alerts].sort(
    (a, b) =>
      (SEVERITY_ORDER[a.severity] ?? 3) - (SEVERITY_ORDER[b.severity] ?? 3)
  );

  if (sorted.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center rounded-xl border border-emerald-500/25 bg-emerald-950/15 px-4 py-12 text-center">
        <CheckCircle2 className="h-8 w-8 text-emerald-400" />
        <h3 className="mt-2.5 text-sm font-semibold text-emerald-200">
          Zero Security Alerts Triggered
        </h3>
        <p className="mt-1 max-w-sm text-xs text-slate-400">
          Deterministic Python rules evaluated all keyframes and recorded no after-hours perimeter threats or repeat vehicle entries.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {sorted.map((alert) => {
        const isCritical = alert.severity === "CRITICAL";
        const isWarning = alert.severity === "WARNING";

        return (
          <div
            key={alert.alert_id}
            className={`rounded-xl border p-3.5 transition ${
              isCritical
                ? "border-rose-500/50 bg-rose-950/20"
                : isWarning
                ? "border-amber-500/45 bg-amber-950/15"
                : "border-slate-700 bg-slate-900/60"
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span
                  className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-mono text-[11px] font-bold ${
                    isCritical
                      ? "bg-rose-500/25 text-rose-300 border border-rose-500/40"
                      : isWarning
                      ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                      : "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                  }`}
                >
                  {isCritical ? (
                    <ShieldAlert className="h-3 w-3" />
                  ) : (
                    <AlertTriangle className="h-3 w-3" />
                  )}
                  {alert.severity}
                </span>
                <span className="font-mono text-xs text-slate-300">
                  {alert.rule_triggered}
                </span>
              </div>

              <div className="flex items-center gap-2 font-mono text-xs text-slate-400">
                <span className="rounded bg-slate-900 px-1.5 py-0.5 text-slate-200">
                  {alert.zone}
                </span>
                <span>{alert.timestamp}</span>
              </div>
            </div>

            <p className="mt-2 text-sm text-slate-100">{alert.message}</p>

            {/* Prominent Recommended Drone Action Pill */}
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-[11px] font-semibold ${
                  isCritical
                    ? "border-rose-400/50 bg-rose-500/20 text-rose-200"
                    : "border-cyan-500/40 bg-cyan-500/15 text-cyan-200"
                }`}
              >
                <Crosshair className="h-3.5 w-3.5" />
                {alert.recommended_drone_action}
              </span>

              {alert.related_frame_ids.length > 0 && (
                <div className="flex flex-wrap items-center gap-1">
                  {alert.related_frame_ids.slice(0, 4).map((fid) => (
                    <button
                      key={fid}
                      type="button"
                      onClick={() => onSelectFrame(fid)}
                      className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-cyan-300 transition hover:border-cyan-500/60 hover:bg-slate-800"
                    >
                      {fid}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
