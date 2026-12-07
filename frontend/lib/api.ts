import type {
  AnalyzeVideoResponse,
  ChatResponse,
  HealthResponse,
  MissionListItem,
  MissionOverview,
  SearchResponse,
  SimulateRequest,
  SimulateResponse,
  TestsSummaryResponse,
} from "./types";

const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    cache: "no-store",
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody?.detail) {
        detail = errBody.detail;
      }
    } catch {
      // Preserve HTTP status detail if body is non-JSON.
    }
    throw new Error(detail);
  }

  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export async function fetchMissions(): Promise<MissionListItem[]> {
  const data = await requestJson<{ missions: MissionListItem[] }>("/api/missions");
  return data.missions;
}

export function fetchMissionOverview(missionId: string): Promise<MissionOverview> {
  return requestJson<MissionOverview>(
    `/api/missions/${encodeURIComponent(missionId)}`
  );
}

export function searchMissionFrames(
  missionId: string,
  params: {
    q?: string;
    object_type?: string;
    zone?: string;
    start_sec?: number;
    end_sec?: number;
    top_k?: number;
  }
): Promise<SearchResponse> {
  const query = new URLSearchParams();
  if (params.q && params.q.trim()) query.set("q", params.q.trim());
  if (params.object_type && params.object_type.trim()) {
    query.set("object_type", params.object_type.trim());
  }
  if (params.zone && params.zone.trim()) query.set("zone", params.zone.trim());
  if (typeof params.start_sec === "number") {
    query.set("start_sec", String(params.start_sec));
  }
  if (typeof params.end_sec === "number") {
    query.set("end_sec", String(params.end_sec));
  }
  if (typeof params.top_k === "number") {
    query.set("top_k", String(params.top_k));
  }
  const qs = query.toString();
  return requestJson<SearchResponse>(
    `/api/missions/${encodeURIComponent(missionId)}/search${qs ? `?${qs}` : ""}`
  );
}

export function askMissionFollowup(
  missionId: string,
  question: string
): Promise<ChatResponse> {
  return requestJson<ChatResponse>(
    `/api/missions/${encodeURIComponent(missionId)}/chat`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    }
  );
}

export function simulateMissionEvent(
  missionId: string,
  payload: SimulateRequest
): Promise<SimulateResponse> {
  return requestJson<SimulateResponse>(
    `/api/missions/${encodeURIComponent(missionId)}/simulate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}

export function uploadAndAnalyzeVideo(
  file: File,
  missionName: string,
  bypassGatekeeper: boolean
): Promise<AnalyzeVideoResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("mission_name", missionName.trim() || "Uploaded Patrol Clip");
  formData.append("bypass_gatekeeper", String(bypassGatekeeper));

  return requestJson<AnalyzeVideoResponse>("/api/missions/analyze-video", {
    method: "POST",
    body: formData,
  });
}

export function fetchTestsSummary(): Promise<TestsSummaryResponse> {
  return requestJson<TestsSummaryResponse>("/api/tests/summary");
}
