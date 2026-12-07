"use client";

import { BarChart3, CheckCircle2, FlaskConical } from "lucide-react";
import type { TestsSummaryResponse } from "@/lib/types";

interface BenchmarksTestsTabProps {
  testsSummary: TestsSummaryResponse | null;
}

const BENCHMARK_ROWS = [
  {
    metric: "Frames Analyzed (VLM Calls)",
    baseline: "60",
    optimized: "16",
  },
  {
    metric: "API Calls Saved",
    baseline: "0.0%",
    optimized: "73.33%",
  },
  {
    metric: "Local Pipeline Latency",
    baseline: "484.2 ms",
    optimized: "367.7 ms",
  },
  {
    metric: "Est. End-to-End VLM Latency",
    baseline: "19.68 s",
    optimized: "5.49 s",
  },
  {
    metric: "Repeat-Vehicle Recall (Blue Ford F150)",
    baseline: "0% (Missed — stateless)",
    optimized: "100% (WARNING fired once)",
  },
  {
    metric: "Midnight Loitering Detection (MAIN_GATE)",
    baseline: "0% (Missed — no dwell)",
    optimized: "100% (CRITICAL + spotlight/zoom)",
  },
] as const;

export function BenchmarksTestsTab({
  testsSummary,
}: BenchmarksTestsTabProps) {
  return (
    <div className="space-y-4">
      {/* Baseline vs. Optimized Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3.5">
        <div className="mb-2.5 flex items-center gap-2 text-xs font-semibold text-slate-200">
          <BarChart3 className="h-4 w-4 text-cyan-400" />
          Baseline vs. Optimized Benchmark (60s demo_patrol.mp4)
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                <th className="py-2 pr-3">Metric</th>
                <th className="py-2 pr-3">Baseline (1-FPS Stateless)</th>
                <th className="py-2 text-emerald-300">
                  Optimized (Gated + Memory)
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {BENCHMARK_ROWS.map((row) => (
                <tr key={row.metric}>
                  <td className="py-2 pr-3 font-medium text-slate-200">
                    {row.metric}
                  </td>
                  <td className="py-2 pr-3 font-mono text-slate-400">
                    {row.baseline}
                  </td>
                  <td className="py-2 font-mono font-semibold text-emerald-300">
                    {row.optimized}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Live Automated Test Suite Results */}
      <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3.5">
        <div className="mb-2.5 flex items-center justify-between">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
            <FlaskConical className="h-4 w-4 text-emerald-400" />
            Automated Pytest Suite Coverage
          </div>
          {testsSummary && (
            <span className="rounded-full border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-emerald-300">
              {testsSummary.total_cases} cases · {testsSummary.total_suites} suites
            </span>
          )}
        </div>

        {testsSummary ? (
          <div className="space-y-2.5">
            {testsSummary.suites.map((suite) => (
              <div
                key={suite.suite}
                className="rounded-lg border border-slate-800/80 bg-slate-900/60 p-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-100">
                    {suite.milestone}
                  </span>
                  <span className="inline-flex items-center gap-1 font-mono text-[11px] text-emerald-300">
                    <CheckCircle2 className="h-3 w-3" />
                    {suite.cases} passed
                  </span>
                </div>
                <div className="mt-0.5 font-mono text-[10px] text-slate-400">
                  {suite.suite}
                </div>
                <ul className="mt-1.5 space-y-1 text-[11px] text-slate-300">
                  {suite.verified_behaviors.map((behavior) => (
                    <li key={behavior} className="flex items-start gap-1.5">
                      <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-cyan-400" />
                      <span>{behavior}</span>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        ) : (
          <p className="text-xs text-slate-500">
            Connect to the FastAPI backend to load live test-suite coverage.
          </p>
        )}
      </div>
    </div>
  );
}
