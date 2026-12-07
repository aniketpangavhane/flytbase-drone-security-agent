export type SeverityLevel = "INFO" | "WARNING" | "CRITICAL";

export interface TelemetryPacket {
  timestamp_sec: number;
  clock_time: string;
  lat: number;
  lon: number;
  altitude_m: number;
  zone: string;
  battery_pct: number;
  dock_status: string;
}

export interface DetectedObject {
  object_type: string;
  description: string;
  confidence: number;
}

export interface IndexedFrame {
  mission_id: string;
  frame_id: string;
  timestamp_sec: number;
  clock_time: string;
  zone: string;
  objects: DetectedObject[];
  activity: string;
  caption: string;
  risk_signals: string[];
  telemetry: TelemetryPacket;
  log_line: string;
  frame_thumbnail_b64: string | null;
  score?: number;
}

export interface SecurityAlert {
  alert_id: string;
  mission_id?: string;
  timestamp: string;
  zone: string;
  severity: SeverityLevel;
  rule_triggered: string;
  message: string;
  recommended_drone_action: string;
  related_frame_ids: string[];
}

export interface PipelineMetrics {
  total_frames_sampled?: number;
  keyframes_sent?: number;
  frames_skipped?: number;
  reduction_pct?: number;
}

export interface MissionListItem {
  mission_id: string;
  name: string;
  summary: string;
  metrics: PipelineMetrics;
  created_at: string;
  frame_count: number;
  alert_count: number;
}

export interface MissionOverview {
  mission_id: string;
  name: string;
  summary: string;
  metrics: PipelineMetrics;
  created_at: string;
  logs: string[];
  alerts: SecurityAlert[];
  frames: IndexedFrame[];
  frame_count: number;
  entity_counts: Record<string, number>;
  zone_counts: Record<string, number>;
  alert_counts_by_severity: Record<string, number>;
}

export interface HealthResponse {
  status: string;
  models: {
    vision: string;
    qa: string;
    embedding: string;
  };
  mock_mode: boolean;
}

export interface SearchResponse {
  mission_id: string;
  mode: "hybrid" | "semantic" | "structured";
  count: number;
  results: IndexedFrame[];
}

export interface ChatResponse {
  answer: string;
  cited_frames: IndexedFrame[];
  retrieved_alerts: SecurityAlert[];
}

export interface SimulateRequest {
  clock_time: string;
  zone: string;
  object_type: string;
  description: string;
  activity: string;
  dwell_duration_sec: number;
}

export interface SimulateResponse {
  mission_id: string;
  added_frames: Array<{
    frame_id: string;
    telemetry: TelemetryPacket;
    objects: DetectedObject[];
    activity: string;
    caption: string;
    risk_signals: string[];
  }>;
  new_logs: string[];
  new_alerts: SecurityAlert[];
  all_alerts: SecurityAlert[];
  summary: string;
}

export interface AnalyzeVideoResponse {
  mission_id: string;
  name: string;
  summary: string;
  metrics: PipelineMetrics;
  frame_count: number;
  alert_count: number;
}

export interface TestSuiteSummaryItem {
  suite: string;
  milestone: string;
  cases: number;
  verified_behaviors: string[];
}

export interface TestsSummaryResponse {
  total_suites: number;
  total_cases: number;
  suites: TestSuiteSummaryItem[];
}

export function toThumbnailSrc(b64: string | null | undefined): string | null {
  if (!b64) {
    return null;
  }
  const trimmed = b64.trim();
  if (!trimmed) {
    return null;
  }
  if (trimmed.startsWith("data:image/")) {
    return trimmed;
  }
  return `data:image/jpeg;base64,${trimmed}`;
}
