"use client";

import {
  AlertCircle,
  Camera,
  ChevronLeft,
  ChevronRight,
  Clock,
  Eye,
  Tag,
} from "lucide-react";
import { toThumbnailSrc, type IndexedFrame } from "@/lib/types";

interface FrameInspectorProps {
  frames: IndexedFrame[];
  selectedFrameId: string | null;
  onSelectFrame: (frameId: string) => void;
}

export function FrameInspector({
  frames,
  selectedFrameId,
  onSelectFrame,
}: FrameInspectorProps) {
  const activeIndex = Math.max(
    0,
    frames.findIndex((f) => f.frame_id === selectedFrameId)
  );
  const activeFrame = frames[activeIndex] ?? frames[0] ?? null;
  const thumbSrc = toThumbnailSrc(activeFrame?.frame_thumbnail_b64);

  function stepFrame(delta: number) {
    if (frames.length === 0) return;
    const nextIdx = Math.min(
      frames.length - 1,
      Math.max(0, activeIndex + delta)
    );
    onSelectFrame(frames[nextIdx].frame_id);
  }

  return (
    <section className="rounded-xl border border-slate-800/90 bg-zinc-950/90 p-4 shadow-lg shadow-black/30">
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Eye className="h-4 w-4 text-cyan-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Visual Frame Inspector
          </h2>
          {activeFrame && (
            <span className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-cyan-300">
              {activeFrame.frame_id}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => stepFrame(-1)}
            disabled={activeIndex <= 0}
            className="rounded-md border border-slate-800 bg-slate-900 p-1 text-slate-300 transition hover:bg-slate-800 disabled:opacity-40"
            aria-label="Previous keyframe"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <span className="min-w-[54px] text-center font-mono text-xs text-slate-400">
            {frames.length > 0 ? `${activeIndex + 1}/${frames.length}` : "0/0"}
          </span>
          <button
            type="button"
            onClick={() => stepFrame(1)}
            disabled={activeIndex >= frames.length - 1}
            className="rounded-md border border-slate-800 bg-slate-900 p-1 text-slate-300 transition hover:bg-slate-800 disabled:opacity-40"
            aria-label="Next keyframe"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Main Keyframe Viewport */}
      {activeFrame ? (
        <div className="space-y-3">
          <div className="relative aspect-video w-full overflow-hidden rounded-lg border border-slate-800 bg-slate-900">
            {thumbSrc ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={thumbSrc}
                alt={activeFrame.caption}
                className="h-full w-full object-cover"
              />
            ) : (
              <div className="flex h-full w-full flex-col items-center justify-center gap-2 bg-gradient-to-br from-slate-900 via-slate-950 to-zinc-950 text-slate-500">
                <Camera className="h-9 w-9 text-slate-600" />
                <span className="font-mono text-xs">
                  Simulated / Live Event Frame ({activeFrame.zone} @ {activeFrame.clock_time})
                </span>
              </div>
            )}

            {/* Tactical Corner Overlays */}
            <div className="pointer-events-none absolute inset-x-2.5 top-2.5 flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 rounded-md border border-slate-700/80 bg-slate-950/85 px-2.5 py-1 font-mono text-xs text-cyan-300 backdrop-blur">
                <Clock className="h-3 w-3" />
                {activeFrame.clock_time} (t={activeFrame.timestamp_sec}s)
              </span>
              <span className="rounded-md border border-emerald-500/40 bg-slate-950/85 px-2.5 py-1 font-mono text-xs font-semibold text-emerald-300 backdrop-blur">
                {activeFrame.zone}
              </span>
            </div>
          </div>

          {/* Caption + Activity */}
          <div className="rounded-lg border border-slate-800/80 bg-slate-900/50 p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              {activeFrame.activity}
            </div>
            <p className="mt-1 text-sm text-slate-100">{activeFrame.caption}</p>

            {/* Detected Objects + Risk Signals */}
            <div className="mt-3 flex flex-wrap gap-2">
              {activeFrame.objects.length > 0 ? (
                activeFrame.objects.map((obj, idx) => (
                  <span
                    key={`${obj.object_type}-${idx}`}
                    className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/35 bg-cyan-500/10 px-2.5 py-0.5 text-xs text-cyan-200"
                  >
                    <Tag className="h-3 w-3 text-cyan-400" />
                    <span className="font-medium">{obj.description}</span>
                    <span className="font-mono text-[10px] text-cyan-300/80">
                      {Math.round(obj.confidence * 100)}%
                    </span>
                  </span>
                ))
              ) : (
                <span className="rounded-full border border-slate-700/80 bg-slate-900 px-2.5 py-0.5 text-xs text-slate-400">
                  No objects detected
                </span>
              )}

              {activeFrame.risk_signals.map((sig) => (
                <span
                  key={sig}
                  className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/10 px-2.5 py-0.5 font-mono text-[11px] text-amber-300"
                >
                  <AlertCircle className="h-3 w-3" />
                  {sig}
                </span>
              ))}
            </div>
          </div>

          {/* Interactive Keyframe Filmstrip / Timeline Scrubber */}
          <div>
            <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-400">
              <span className="font-medium uppercase tracking-wider">
                Keyframe Timeline Scrubber
              </span>
              <span className="font-mono">{frames.length} keyframes indexed</span>
            </div>
            <div className="flex gap-2 overflow-x-auto pb-1.5">
              {frames.map((frame) => {
                const isSelected = frame.frame_id === activeFrame.frame_id;
                const miniThumb = toThumbnailSrc(frame.frame_thumbnail_b64);
                const hasRisk = frame.risk_signals.length > 0;
                return (
                  <button
                    key={frame.frame_id}
                    type="button"
                    onClick={() => onSelectFrame(frame.frame_id)}
                    className={`group relative flex w-24 shrink-0 flex-col overflow-hidden rounded-lg border text-left transition ${
                      isSelected
                        ? "border-cyan-400 ring-1 ring-cyan-400/50 bg-slate-900"
                        : hasRisk
                        ? "border-amber-500/40 bg-slate-900/70 hover:border-amber-400"
                        : "border-slate-800 bg-slate-900/60 hover:border-slate-600"
                    }`}
                  >
                    <div className="relative h-14 w-full bg-slate-950">
                      {miniThumb ? (
                        // eslint-disable-next-line @next/next/no-img-element
                        <img
                          src={miniThumb}
                          alt={frame.frame_id}
                          className="h-full w-full object-cover opacity-90 group-hover:opacity-100"
                        />
                      ) : (
                        <div className="flex h-full w-full items-center justify-center text-slate-600">
                          <Camera className="h-4 w-4" />
                        </div>
                      )}
                      {hasRisk && (
                        <span className="absolute right-1 top-1 h-2 w-2 rounded-full bg-amber-400 shadow" />
                      )}
                    </div>
                    <div className="px-1.5 py-1">
                      <div className="truncate font-mono text-[10px] font-medium text-slate-200">
                        {frame.clock_time}
                      </div>
                      <div className="truncate text-[9px] text-slate-400">
                        {frame.zone}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      ) : (
        <div className="flex h-56 items-center justify-center rounded-lg border border-dashed border-slate-800 text-sm text-slate-500">
          No frames available for this mission.
        </div>
      )}
    </section>
  );
}
