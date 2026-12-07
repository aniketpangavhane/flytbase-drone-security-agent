"use client";

import {
  Battery,
  Clock,
  Compass,
  MapPin,
  Navigation,
  Radio,
} from "lucide-react";
import type { IndexedFrame, SecurityAlert, SeverityLevel } from "@/lib/types";

interface TelemetryHudProps {
  activeFrame: IndexedFrame | null;
  alerts: SecurityAlert[];
}

const PROPERTY_ZONES = [
  {
    id: "MAIN_GATE",
    label: "Main Gate",
    subtitle: "Perimeter Entry",
  },
  {
    id: "DRIVEWAY",
    label: "Driveway",
    subtitle: "Vehicle Approach",
  },
  {
    id: "GARAGE",
    label: "Garage",
    subtitle: "Residence Bay",
  },
] as const;

function highestZoneSeverity(
  zone: string,
  alerts: SecurityAlert[]
): SeverityLevel | null {
  const zoneAlerts = alerts.filter((a) => a.zone.toUpperCase() === zone);
  if (zoneAlerts.some((a) => a.severity === "CRITICAL")) return "CRITICAL";
  if (zoneAlerts.some((a) => a.severity === "WARNING")) return "WARNING";
  if (zoneAlerts.some((a) => a.severity === "INFO")) return "INFO";
  return null;
}

export function TelemetryHud({ activeFrame, alerts }: TelemetryHudProps) {
  const telemetry = activeFrame?.telemetry ?? null;
  const activeZone = telemetry?.zone?.toUpperCase() ?? "";

  return (
    <section className="rounded-xl border border-slate-800/90 bg-zinc-950/90 p-4 shadow-lg shadow-black/30">
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Compass className="h-4 w-4 text-emerald-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Drone Telemetry HUD &amp; Zone Map
          </h2>
        </div>
        {telemetry && (
          <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-[11px] text-emerald-300">
            <Radio className="h-3 w-3" />
            {telemetry.dock_status}
          </span>
        )}
      </div>

      {/* Telemetry Readout Grid */}
      {telemetry ? (
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
          <div className="rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
              <Clock className="h-3 w-3 text-cyan-400" />
              Clock Time
            </div>
            <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
              {telemetry.clock_time}
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
              <MapPin className="h-3 w-3 text-emerald-400" />
              Active Zone
            </div>
            <div className="mt-0.5 font-mono text-sm font-semibold text-emerald-300">
              {telemetry.zone}
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
              <Navigation className="h-3 w-3 text-cyan-400" />
              Altitude
            </div>
            <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
              {telemetry.altitude_m.toFixed(1)} m
            </div>
          </div>

          <div className="col-span-2 rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2 sm:col-span-2">
            <div className="text-[11px] text-slate-400">GPS Coordinates</div>
            <div className="mt-0.5 font-mono text-xs font-medium text-slate-200">
              {telemetry.lat.toFixed(5)}, {telemetry.lon.toFixed(5)}
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
              <Battery className="h-3 w-3 text-emerald-400" />
              Battery
            </div>
            <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
              {telemetry.battery_pct.toFixed(1)}%
            </div>
          </div>
        </div>
      ) : (
        <div className="rounded-lg border border-slate-800 bg-slate-900/40 p-3 text-xs text-slate-500">
          Select a frame to inspect live drone telemetry.
        </div>
      )}

      {/* Mini 3-Zone Property Map */}
      <div className="mt-4">
        <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
          <span className="font-medium uppercase tracking-wider">
            3-Zone Property Grid
          </span>
          <span className="font-mono text-[10px] text-slate-500">
            Cyan = Drone · Rose/Amber = Alert
          </span>
        </div>
        <div className="grid grid-cols-3 gap-2.5">
          {PROPERTY_ZONES.map((zone) => {
            const isDroneHere = activeZone === zone.id;
            const alertSev = highestZoneSeverity(zone.id, alerts);

            let cardClasses =
              "border-slate-800 bg-slate-900/50 text-slate-300";
            if (alertSev === "CRITICAL") {
              cardClasses =
                "border-rose-500/60 bg-rose-950/30 text-rose-100";
            } else if (alertSev === "WARNING") {
              cardClasses =
                "border-amber-500/50 bg-amber-950/25 text-amber-100";
            } else if (isDroneHere) {
              cardClasses =
                "border-cyan-500/60 bg-cyan-950/25 text-cyan-100";
            }

            return (
              <div
                key={zone.id}
                className={`relative rounded-lg border p-2.5 transition ${cardClasses} ${
                  isDroneHere ? "ring-1 ring-cyan-400/70" : ""
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="font-mono text-[11px] font-semibold">
                    {zone.label}
                  </span>
                  {alertSev && (
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[9px] font-bold ${
                        alertSev === "CRITICAL"
                          ? "bg-rose-500/25 text-rose-300"
                          : "bg-amber-500/25 text-amber-300"
                      }`}
                    >
                      {alertSev}
                    </span>
                  )}
                </div>
                <div className="mt-0.5 text-[10px] text-slate-400">
                  {zone.subtitle}
                </div>
                {isDroneHere && (
                  <div className="mt-2 inline-flex items-center gap-1 rounded bg-cyan-500/20 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
                    <span className="h-1.5 w-1.5 rounded-full bg-cyan-400 animate-pulse" />
                    DRONE ACTIVE
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
