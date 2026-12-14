"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, fetchHealth, sendMessage } from "@/lib/api";
import type { ChatMessage, LiveStep } from "@/lib/types";
import AgentStatus from "./AgentStatus";
import ChatInput from "./ChatInput";
import Disclaimer from "./Disclaimer";
import EmergencyBanner from "./EmergencyBanner";
import MessageBubble from "./MessageBubble";

const STORAGE_KEY = "healthcare-chat-history";
const EXAMPLES = [
  "What is the DASH eating plan?",
  "How does sodium affect blood pressure?",
  "What are the risk factors for type 2 diabetes?",
  "How do antiviral drugs help with the flu?",
];

function newId(): string {
  return Math.random().toString(36).slice(2, 10);
}

export default function Chat() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [steps, setSteps] = useState<LiveStep[]>([]);
  const [server, setServer] = useState<"checking" | "online" | "offline">("checking");
  const [mode, setMode] = useState<string>("");
  const scrollRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Session-only history: cleared when the tab closes (health data stays off disk).
  useEffect(() => {
    try {
      const saved = sessionStorage.getItem(STORAGE_KEY);
      if (saved) setMessages(JSON.parse(saved));
    } catch {
      /* storage unavailable */
    }
    fetchHealth().then((h) => {
      setServer(h ? "online" : "offline");
      if (h) setMode(h.llm_provider);
    });
  }, []);

  useEffect(() => {
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(messages.slice(-50)));
    } catch {
      /* storage unavailable */
    }
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, steps]);

  const submit = useCallback(
    async (text: string) => {
      if (!text.trim() || loading) return;
      const userMessage: ChatMessage = { id: newId(), role: "user", content: text.trim() };
      setMessages((m) => [...m, userMessage]);
      setLoading(true);
      setSteps([]);
      const controller = new AbortController();
      abortRef.current = controller;
      try {
        const response = await sendMessage(
          text.trim(),
          (event) => {
            if (event.type === "agent") {
              setSteps((s) => [...s, { node: event.node, label: event.label, status: event.status, duration_ms: event.duration_ms }]);
            }
          },
          controller.signal,
        );
        setMessages((m) => [...m, { id: newId(), role: "assistant", content: response.answer, response }]);
        setServer("online");
      } catch (err) {
        if ((err as Error).name === "AbortError") return;
        const message = err instanceof ApiError ? err.message : "Something went wrong. Please try again.";
        if (!(err instanceof ApiError) || err.status === undefined) setServer("offline");
        setMessages((m) => [...m, { id: newId(), role: "assistant", content: message, error: true }]);
      } finally {
        setLoading(false);
        abortRef.current = null;
      }
    },
    [loading],
  );

  const clear = () => {
    abortRef.current?.abort();
    setMessages([]);
    setSteps([]);
    setLoading(false);
  };

  const lastResponse = [...messages].reverse().find((m) => m.response)?.response;

  return (
    <div className="flex h-dvh flex-col">
      <EmergencyBanner />

      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-brand-700 text-lg font-bold text-white" aria-hidden>
              +
            </div>
            <div>
              <h1 className="text-base font-semibold text-slate-900 sm:text-lg">AI Healthcare Assistant</h1>
              <p className="text-xs text-slate-500">Health information from trusted sources · not medical advice</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <span
              className={`hidden items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium sm:inline-flex ${
                server === "online" ? "bg-emerald-50 text-emerald-700" : server === "offline" ? "bg-red-50 text-red-700" : "bg-slate-100 text-slate-600"
              }`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${server === "online" ? "bg-emerald-500" : server === "offline" ? "bg-red-500" : "bg-slate-400"}`} />
              {server === "online" ? `Online${mode ? ` · ${mode}` : ""}` : server === "offline" ? "Server offline" : "Connecting…"}
            </span>
            {messages.length > 0 && (
              <button
                onClick={clear}
                className="rounded-md border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
              >
                Clear chat
              </button>
            )}
          </div>
        </div>
      </header>

      <div className="mx-auto flex w-full max-w-6xl flex-1 gap-6 overflow-hidden px-4">
        <main className="flex min-w-0 flex-1 flex-col">
          <div ref={scrollRef} className="flex-1 space-y-4 overflow-y-auto py-6" aria-live="polite">
            {messages.length === 0 && (
              <div className="mx-auto max-w-xl py-10 text-center">
                <h2 className="text-xl font-semibold text-slate-900">How can I help you today?</h2>
                <p className="mt-2 text-sm text-slate-600">
                  Ask a general health question. Answers are built only from trusted documents in the knowledge base,
                  checked by a validation agent, and shown with their sources.
                </p>
                <div className="mt-6 grid gap-2 sm:grid-cols-2">
                  {EXAMPLES.map((q) => (
                    <button
                      key={q}
                      onClick={() => submit(q)}
                      className="rounded-lg border border-slate-200 bg-white px-4 py-3 text-left text-sm text-slate-700 shadow-sm transition hover:border-brand-600 hover:text-brand-800"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((m) => (
              <MessageBubble key={m.id} message={m} />
            ))}

            {loading && (
              <div className="flex items-start gap-3">
                <div className="rounded-2xl rounded-tl-sm border border-slate-200 bg-white px-4 py-3 shadow-sm">
                  <div className="flex items-center gap-1" aria-label="Assistant is working">
                    <span className="typing-dot h-2 w-2 rounded-full bg-brand-600" />
                    <span className="typing-dot h-2 w-2 rounded-full bg-brand-600" />
                    <span className="typing-dot h-2 w-2 rounded-full bg-brand-600" />
                  </div>
                  <p className="mt-2 text-xs text-slate-500">
                    {steps.length ? `${steps[steps.length - 1].label} finished…` : "Starting agents…"}
                  </p>
                </div>
              </div>
            )}
          </div>

          <div className="border-t border-slate-200 py-3">
            <ChatInput disabled={loading} onSubmit={submit} />
            <Disclaimer />
          </div>
        </main>

        <aside className="hidden w-72 shrink-0 overflow-y-auto py-6 lg:block">
          <AgentStatus steps={loading ? steps : undefined} response={loading ? undefined : lastResponse} loading={loading} />
        </aside>
      </div>
    </div>
  );
}
