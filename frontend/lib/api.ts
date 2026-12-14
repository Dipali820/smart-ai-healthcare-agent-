import type { ChatResponse, StreamEvent } from "./types";

export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(message: string, public status?: number) {
    super(message);
  }
}

async function errorMessage(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d: { msg: string }) => d.msg).join("; ");
  } catch {
    /* ignore non-JSON bodies */
  }
  if (res.status === 503) return "The server is busy. Please try again in a moment.";
  return `Request failed (${res.status})`;
}

/**
 * Streams agent progress from /api/chat/stream (NDJSON). Falls back to /api/chat
 * if the streaming endpoint is unavailable.
 */
export async function sendMessage(
  message: string,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<ChatResponse> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}/api/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
      signal,
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new ApiError("Cannot reach the assistant server. Check your connection or try again later.");
  }

  if (!res.ok || !res.body) {
    if (res.status === 404) return sendMessageNonStreaming(message, signal);
    throw new ApiError(await errorMessage(res), res.status);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let result: ChatResponse | null = null;

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let newline: number;
    while ((newline = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (!line) continue;
      const event = JSON.parse(line) as StreamEvent;
      onEvent(event);
      if (event.type === "result") result = event.response;
      if (event.type === "error") throw new ApiError(event.detail);
    }
  }
  if (!result) throw new ApiError("The response ended unexpectedly. Please try again.");
  return result;
}

async function sendMessageNonStreaming(message: string, signal?: AbortSignal): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE_URL}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message }),
    signal,
  });
  if (!res.ok) throw new ApiError(await errorMessage(res), res.status);
  return res.json();
}

export async function fetchHealth(): Promise<{ status: string; llm_provider: string } | null> {
  try {
    const res = await fetch(`${API_BASE_URL}/health`, { cache: "no-store" });
    return res.ok ? res.json() : null;
  } catch {
    return null;
  }
}
