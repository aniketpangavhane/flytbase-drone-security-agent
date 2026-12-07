"use client";

import { useCallback, useEffect, useState } from "react";
import {
  BarChart3,
  Loader2,
  MessageSquare,
  RefreshCw,
  Search,
  ShieldAlert,
  Sliders,
  WifiOff,
} from "lucide-react";
import { AlertsTab } from "@/components/AlertsTab";
import { BenchmarksTestsTab } from "@/components/BenchmarksTestsTab";
import { ChatQaTab } from "@/components/ChatQaTab";
import { FrameInspector } from "@/components/FrameInspector";
import { SearchLogsTab } from "@/components/SearchLogsTab";
import { SimulatorTab } from "@/components/SimulatorTab";
import { TelemetryHud } from "@/components/TelemetryHud";
import { TopCommandBar } from "@/components/TopCommandBar";
import { UploadVideoModal } from "@/components/UploadVideoModal";
import {
  fetchHealth,
  fetchMissionOverview,
  fetchMissions,
  fetchTestsSummary,
} from "@/lib/api";
import type {
  HealthResponse,
  MissionListItem,
  MissionOverview,
  TestsSummaryResponse,
} from "@/lib/types";

type RightTabId = "alerts" | "search" | "chat" | "simulate" | "benchmarks";

export default function DroneCommandCenterPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [missions, setMissions] = useState<MissionListItem[]>([]);
  const [selectedMissionId, setSelectedMissionId] = useState<string>("");
  const [overview, setOverview] = useState<MissionOverview | null>(null);
  const [selectedFrameId, setSelectedFrameId] = useState<string | null>(null);
  const [testsSummary, setTestsSummary] =
    useState<TestsSummaryResponse | null>(null);

  const [activeTab, setActiveTab] = useState<RightTabId>("alerts");
  const [isInitialLoading, setIsInitialLoading] = useState(true);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [isUploadOpen, setIsUploadOpen] = useState(false);

  const loadMissionDetail = useCallback(
    async (missionId: string, preferredFrameId?: string) => {
      const detail = await fetchMissionOverview(missionId);
      setOverview(detail);
      setSelectedFrameId((prev) => {
        if (
          preferredFrameId &&
          detail.frames.some((f) => f.frame_id === preferredFrameId)
        ) {
          return preferredFrameId;
        }
        if (prev && detail.frames.some((f) => f.frame_id === prev)) {
          return prev;
        }
        return detail.frames[0]?.frame_id ?? null;
      });
    },
    []
  );

  const bootstrapDashboard = useCallback(
    async (preferredMissionId?: string, preferredFrameId?: string) => {
      setIsRefreshing(true);
      setErrorMessage(null);
      try {
        const [healthData, missionList, testsData] = await Promise.all([
          fetchHealth(),
          fetchMissions(),
          fetchTestsSummary(),
        ]);

        setHealth(healthData);
        setHealthError(false);
        setMissions(missionList);
        setTestsSummary(testsData);

        const targetId =
          preferredMissionId ||
          (missionList.some((m) => m.mission_id === "mission_midnight_patrol")
            ? "mission_midnight_patrol"
            : missionList[0]?.mission_id || "");

        setSelectedMissionId(targetId);
        if (targetId) {
          await loadMissionDetail(targetId, preferredFrameId);
        } else {
          setOverview(null);
          setSelectedFrameId(null);
        }
      } catch (err) {
        setHealthError(true);
        setErrorMessage(
          err instanceof Error
            ? err.message
            : "Unable to reach the FastAPI backend."
        );
      } finally {
        setIsInitialLoading(false);
        setIsRefreshing(false);
      }
    },
    [loadMissionDetail]
  );

  useEffect(() => {
    let active = true;
    async function init() {
      try {
        const [healthData, missionList, testsData] = await Promise.all([
          fetchHealth(),
          fetchMissions(),
          fetchTestsSummary(),
        ]);
        if (!active) return;

        setHealth(healthData);
        setHealthError(false);
        setMissions(missionList);
        setTestsSummary(testsData);

        const targetId = missionList.some(
          (m) => m.mission_id === "mission_midnight_patrol"
        )
          ? "mission_midnight_patrol"
          : missionList[0]?.mission_id || "";

        setSelectedMissionId(targetId);
        if (targetId) {
          await loadMissionDetail(targetId);
        } else {
          setOverview(null);
          setSelectedFrameId(null);
        }
      } catch (err) {
        if (!active) return;
        setHealthError(true);
        setErrorMessage(
          err instanceof Error
            ? err.message
            : "Unable to reach the FastAPI backend."
        );
      } finally {
        if (active) {
          setIsInitialLoading(false);
        }
      }
    }
    void init();
    return () => {
      active = false;
    };
  }, [loadMissionDetail]);

  async function handleSelectMission(missionId: string) {
    setSelectedMissionId(missionId);
    setIsRefreshing(true);
    setErrorMessage(null);
    try {
      await loadMissionDetail(missionId);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to load mission details."
      );
    } finally {
      setIsRefreshing(false);
    }
  }

  async function handleMissionUpdated(selectFrameId?: string) {
    if (!selectedMissionId) return;
    await bootstrapDashboard(selectedMissionId, selectFrameId);
  }

  const activeFrame =
    overview?.frames.find((f) => f.frame_id === selectedFrameId) ??
    overview?.frames[0] ??
    null;

  const tabs: Array<{
    id: RightTabId;
    label: string;
    icon: typeof ShieldAlert;
    badge?: number;
  }> = [
    {
      id: "alerts",
      label: "Alerts & Actions",
      icon: ShieldAlert,
      badge: overview?.alerts.length,
    },
    { id: "search", label: "Search & Logs", icon: Search },
    { id: "chat", label: "Q&A Chat", icon: MessageSquare },
    { id: "simulate", label: "Simulator", icon: Sliders },
    { id: "benchmarks", label: "Benchmarks", icon: BarChart3 },
  ];

  return (
    <main className="mx-auto w-full max-w-[1440px] flex-1 space-y-4 px-4 py-4 sm:px-6 lg:py-5">
      <TopCommandBar
        health={health}
        healthError={healthError}
        missions={missions}
        selectedMissionId={selectedMissionId}
        overview={overview}
        onSelectMission={(id) => void handleSelectMission(id)}
        onOpenUploadModal={() => setIsUploadOpen(true)}
        onRetryConnection={() => void bootstrapDashboard(selectedMissionId)}
        isLoading={isRefreshing}
      />

      {/* Initial Loading / Backend Wake-Up Banner */}
      {isInitialLoading && (
        <div className="flex items-center justify-between gap-3 rounded-xl border border-cyan-500/30 bg-cyan-950/25 px-4 py-3 text-xs text-cyan-200">
          <div className="flex items-center gap-2.5">
            <Loader2 className="h-4 w-4 animate-spin text-cyan-400" />
            <span>
              Connecting to FlytBase backend &amp; warming mission index (cloud cold starts may take a few seconds)...
            </span>
          </div>
        </div>
      )}

      {/* Backend Error / Wake-Up Retry Banner */}
      {!isInitialLoading && (healthError || errorMessage) && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-500/40 bg-rose-950/25 px-4 py-3 text-xs text-rose-200">
          <div className="flex items-center gap-2.5">
            <WifiOff className="h-4 w-4 shrink-0 text-rose-400" />
            <span>
              {errorMessage ||
                "Backend is waking up or unreachable. Verify FastAPI is running on port 8000 and retry."}
            </span>
          </div>
          <button
            type="button"
            onClick={() => void bootstrapDashboard(selectedMissionId)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-rose-400/50 bg-rose-500/20 px-3 py-1.5 font-semibold text-rose-100 transition hover:bg-rose-500/30"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Retry Connection
          </button>
        </div>
      )}

      {/* Main 2-Column Command Grid */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left Column: Visual Frame Timeline & Live Drone Telemetry HUD */}
        <div className="space-y-4 lg:col-span-7">
          <FrameInspector
            frames={overview?.frames ?? []}
            selectedFrameId={selectedFrameId}
            onSelectFrame={(fid) => setSelectedFrameId(fid)}
          />
          <TelemetryHud
            activeFrame={activeFrame}
            alerts={overview?.alerts ?? []}
          />
        </div>

        {/* Right Column: 5-Tab Operations Panel */}
        <section className="flex flex-col rounded-xl border border-slate-800/90 bg-zinc-950/90 shadow-lg shadow-black/30 lg:col-span-5">
          {/* Tab Bar */}
          <div className="flex flex-wrap gap-1 border-b border-slate-800 px-3 pt-3 pb-2">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                    isActive
                      ? "border border-cyan-500/40 bg-cyan-500/15 text-cyan-200"
                      : "border border-transparent text-slate-400 hover:bg-slate-900 hover:text-slate-200"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{tab.label}</span>
                  {typeof tab.badge === "number" && (
                    <span
                      className={`rounded-full px-1.5 py-0.2 font-mono text-[10px] ${
                        tab.badge > 0
                          ? "bg-rose-500/25 text-rose-300"
                          : "bg-slate-800 text-slate-400"
                      }`}
                    >
                      {tab.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          {/* Active Tab Content */}
          <div className="flex-1 p-4">
            {activeTab === "alerts" && (
              <AlertsTab
                alerts={overview?.alerts ?? []}
                onSelectFrame={(fid) => setSelectedFrameId(fid)}
              />
            )}
            {activeTab === "search" && (
              <SearchLogsTab
                missionId={selectedMissionId}
                logs={overview?.logs ?? []}
                onSelectFrame={(fid) => setSelectedFrameId(fid)}
              />
            )}
            {activeTab === "chat" && (
              <ChatQaTab
                missionId={selectedMissionId}
                onSelectFrame={(fid) => setSelectedFrameId(fid)}
              />
            )}
            {activeTab === "simulate" && (
              <SimulatorTab
                missionId={selectedMissionId}
                onMissionUpdated={handleMissionUpdated}
              />
            )}
            {activeTab === "benchmarks" && (
              <BenchmarksTestsTab testsSummary={testsSummary} />
            )}
          </div>
        </section>
      </div>

      <UploadVideoModal
        isOpen={isUploadOpen}
        onClose={() => setIsUploadOpen(false)}
        onSuccess={async (newMissionId) => {
          await bootstrapDashboard(newMissionId);
        }}
      />
    </main>
  );
}
