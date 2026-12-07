"use client";

import { useState, type FormEvent } from "react";
import { Loader2, Upload, X } from "lucide-react";
import { uploadAndAnalyzeVideo } from "@/lib/api";

interface UploadVideoModalProps {
  isOpen: boolean;
  onClose: () => void;
  onSuccess: (missionId: string) => Promise<void>;
}

export function UploadVideoModal({
  isOpen,
  onClose,
  onSuccess,
}: UploadVideoModalProps) {
  const [file, setFile] = useState<File | null>(null);
  const [missionName, setMissionName] = useState("Uploaded Patrol Clip");
  const [bypassGatekeeper, setBypassGatekeeper] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!isOpen) return null;

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!file) {
      setError("Please select an .mp4 video file first.");
      return;
    }
    setIsSubmitting(true);
    setError(null);
    try {
      const res = await uploadAndAnalyzeVideo(
        file,
        missionName,
        bypassGatekeeper
      );
      await onSuccess(res.mission_id);
      setFile(null);
      onClose();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to analyze uploaded video."
      );
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-zinc-950 p-5 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2">
            <Upload className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-slate-100">
              Upload &amp; Analyze Patrol Clip
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="mt-4 space-y-4">
          <div>
            <label className="block text-xs font-medium text-slate-300">
              Mission Name
            </label>
            <input
              type="text"
              value={missionName}
              onChange={(e) => setMissionName(e.target.value)}
              placeholder="e.g. Night Perimeter Check"
              className="mt-1.5 w-full rounded-lg border border-slate-700/80 bg-slate-900 px-3 py-2 text-sm text-slate-100 outline-none focus:border-cyan-500/60"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-300">
              Video File (.mp4)
            </label>
            <input
              type="file"
              accept="video/mp4,video/*"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="mt-1.5 block w-full rounded-lg border border-slate-700/80 bg-slate-900 px-3 py-2 text-xs text-slate-300 file:mr-3 file:rounded-md file:border-0 file:bg-cyan-500/20 file:px-2.5 file:py-1 file:text-xs file:font-semibold file:text-cyan-200 hover:file:bg-cyan-500/30"
            />
          </div>

          <label className="flex items-start gap-2.5 rounded-lg border border-slate-800 bg-slate-900/60 p-3 text-xs text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={bypassGatekeeper}
              onChange={(e) => setBypassGatekeeper(e.target.checked)}
              className="mt-0.5 rounded border-slate-600 bg-slate-950 text-cyan-500 focus:ring-cyan-500"
            />
            <span>
              <span className="font-semibold text-slate-100">
                Bypass OpenCV Gatekeeper
              </span>
              <span className="block text-slate-400">
                Send every 1-FPS frame (naive benchmark mode) instead of motion-gated keyframes.
              </span>
            </span>
          </label>

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              {error}
            </div>
          )}

          <div className="flex justify-end gap-2 pt-1">
            <button
              type="button"
              onClick={onClose}
              disabled={isSubmitting}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={isSubmitting}
              className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-60"
            >
              {isSubmitting ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Analyzing...
                </>
              ) : (
                "Run Pipeline"
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
