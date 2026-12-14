// Mirrors backend/app/models/schemas.py

export type ResponseType =
  | "answer"
  | "emergency"
  | "refusal"
  | "no_information"
  | "out_of_scope"
  | "greeting"
  | "error";

export interface SourceReference {
  id: number;
  document_id: string;
  chunk_id: string;
  title: string;
  source: string;
  publisher: string | null;
  url: string | null;
  page: number | null;
  score: number;
  excerpt: string;
}

export interface SafetyInfo {
  is_emergency: boolean;
  level: "emergency" | "urgent" | "caution" | "routine";
  categories: string[];
  notices: string[];
}

export interface ValidationInfo {
  status: "passed" | "revised" | "filtered" | "blocked" | "skipped";
  grounding_score: number | null;
  unsupported_claims: string[];
  citation_errors: string[];
  contradictions: string[];
  safety_violations: string[];
  revisions: number;
}

export interface AgentStep {
  agent: string;
  status: "completed" | "failed" | "skipped";
  duration_ms: number;
  detail?: string | null;
}

export interface ChatResponse {
  request_id: string;
  response_type: ResponseType;
  intent: string | null;
  answer: string;
  safety: SafetyInfo;
  sources: SourceReference[];
  validation: ValidationInfo;
  agent_trace: AgentStep[];
  disclaimer: string;
  total_ms: number;
  errors: string[];
}

export type StreamEvent =
  | { type: "start"; request_id: string }
  | { type: "agent"; node: string; label: string; status: string; duration_ms: number }
  | { type: "result"; response: ChatResponse }
  | { type: "error"; detail: string };

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  response?: ChatResponse;
  error?: boolean;
}

export interface LiveStep {
  node: string;
  label: string;
  status: string;
  duration_ms: number;
}
