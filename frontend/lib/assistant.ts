import { API_BASE_URL, ApiError } from "./api";

// Mirrors backend/app/assistant/schemas.py

export type Urgency = "self_care" | "see_doctor_soon" | "see_doctor_today" | "emergency";
export type Stage = "gathering" | "assessment" | "medicine_info" | "general_info" | "smalltalk" | "emergency" | "refusal";

export interface MedicineFacts {
  purpose: string | null;
  uses: string | null;
  warnings: string | null;
  do_not_use: string | null;
  source_url: string | null;
}

export interface MedicineCard {
  name: string;
  common_brands: string;
  purpose: string;
  how_to_take: string;
  cautions: string;
  otc: boolean;
  label: MedicineFacts | null;
}

export interface DoctorContact {
  phone: string | null;
  booking_url: string | null;
  label: string | null;
  emergency_number: string;
}

export interface AssistantResponse {
  reply: string;
  stage: Stage;
  urgency: Urgency;
  possible_conditions: string[];
  medicines: MedicineCard[];
  home_remedies: string[];
  recommend_doctor: boolean;
  end_call: boolean;
  doctor: DoctorContact;
  llm: string | null;
  audio_url: string | null;
  disclaimer: string;
  total_ms: number;
}

export interface ConversationMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  response?: AssistantResponse;
  error?: boolean;
  viaVoice?: boolean;
}

export interface VoiceConfig {
  stt: "browser" | "deepgram" | "groq";
  tts: "browser" | "deepgram" | "elevenlabs" | "groq";
  assistant_ready: boolean;
  live_stt?: boolean;
  agent_name?: string;
  hospital_name?: string | null;
}

async function detail(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
  } catch {
    /* ignore */
  }
  return res.status === 503 ? "The server is busy. Please try again." : `Request failed (${res.status})`;
}

export async function askAssistant(
  history: ConversationMessage[],
  mode: "chat" | "voice",
  signal?: AbortSignal,
  speak = false,
): Promise<AssistantResponse> {
  const messages = history
    .filter((m) => !m.error && m.content.trim())
    .slice(-40)
    .map((m) => ({ role: m.role, content: m.content.slice(0, 4000) }));
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}/api/assistant`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages, mode, speak }),
      signal,
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new ApiError("Cannot reach the assistant server.");
  }
  if (!res.ok) throw new ApiError(await detail(res), res.status);
  const body = (await res.json()) as AssistantResponse;
  if (body.audio_url) body.audio_url = `${API_BASE_URL}${body.audio_url}`;
  return body;
}

/** Websocket URL for live speech-to-text. */
export function liveSttUrl(): string {
  return `${API_BASE_URL.replace(/^http/, "ws")}/api/voice/live`;
}

export async function fetchVoiceConfig(): Promise<VoiceConfig | null> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/voice/config`, { cache: "no-store" });
    return res.ok ? res.json() : null;
  } catch {
    return null;
  }
}

export async function transcribeAudio(blob: Blob, signal?: AbortSignal): Promise<string> {
  const form = new FormData();
  const ext = blob.type.includes("mp4") ? "mp4" : blob.type.includes("ogg") ? "ogg" : "webm";
  form.append("audio", blob, `speech.${ext}`);
  const res = await fetch(`${API_BASE_URL}/api/voice/transcribe`, { method: "POST", body: form, signal });
  if (!res.ok) throw new ApiError(await detail(res), res.status);
  return (await res.json()).text as string;
}

export async function synthesizeSpeech(text: string, signal?: AbortSignal): Promise<Blob> {
  const res = await fetch(`${API_BASE_URL}/api/voice/speak`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
    signal,
  });
  if (!res.ok) throw new ApiError(await detail(res), res.status);
  return res.blob();
}

/** Returns an absolute one-time URL that streams MP3 speech (playback starts while it is generated). */
export async function prepareSpeechStream(text: string, signal?: AbortSignal): Promise<string> {
  const res = await fetch(`${API_BASE_URL}/api/voice/speak/prepare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
    signal,
  });
  if (!res.ok) throw new ApiError(await detail(res), res.status);
  return `${API_BASE_URL}${(await res.json()).url}`;
}
