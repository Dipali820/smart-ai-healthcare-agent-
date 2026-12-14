"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { ApiError } from "@/lib/api";
import {
  askAssistant,
  fetchVoiceConfig,
  type AssistantResponse,
  type ConversationMessage,
  type DoctorContact,
  type VoiceConfig,
} from "@/lib/assistant";
import { VoiceEngine, voiceSupported } from "@/lib/voice";
import AssistantMessage, { DoctorConnect } from "./AssistantMessage";
import { BookIcon, MicIcon, MiraAvatar, PhoneIcon, PillIcon, PlusIcon, SendIcon, ShieldIcon, SpeakerIcon, SpeakerOffIcon, StethoscopeIcon } from "./icons";
import VoiceCall from "./VoiceCall";

const STORAGE_KEY = "mira-conversation";
const EXAMPLES = [
  { emoji: "🤒", label: "Fever & body pain", text: "I have fever and body pain since yesterday" },
  { emoji: "🤧", label: "Sore throat & cough", text: "I have a sore throat and cough" },
  { emoji: "💊", label: "What is Dolo 650?", text: "What is Dolo 650 used for?" },
  { emoji: "🧪", label: "Blood sugar test prep", text: "How should I prepare for a fasting blood sugar test?" },
];
const FEATURES = [
  { icon: StethoscopeIcon, text: "Symptom check" },
  { icon: PillIcon, text: "Medicine info" },
  { icon: ShieldIcon, text: "Connect to a doctor" },
];

function newId() {
  return Math.random().toString(36).slice(2, 10);
}

export default function Assistant() {
  const [messages, setMessages] = useState<ConversationMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [input, setInput] = useState("");
  const [voiceConfig, setVoiceConfig] = useState<VoiceConfig | null>(null);
  const [server, setServer] = useState<"checking" | "online" | "offline">("checking");
  const [readAloud, setReadAloud] = useState(false);
  const [dictating, setDictating] = useState(false);
  const [callOpen, setCallOpen] = useState(false);
  const [doctor, setDoctor] = useState<DoctorContact | null>(null);
  const [support, setSupport] = useState({ listen: false, speak: false });
  const messagesRef = useRef<ConversationMessage[]>([]);
  const scrollRef = useRef<HTMLDivElement>(null);
  const dictateAbort = useRef<AbortController | null>(null);

  const engine = useMemo(() => new VoiceEngine(voiceConfig), [voiceConfig]);
  const name = voiceConfig?.agent_name || "Mira";
  useEffect(() => setSupport(voiceSupported(voiceConfig)), [voiceConfig]);

  useEffect(() => {
    try {
      const saved = sessionStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved) as ConversationMessage[];
        setMessages(parsed);
        messagesRef.current = parsed;
      }
    } catch {
      /* ignore */
    }
    fetchVoiceConfig().then((cfg) => {
      setServer(cfg ? "online" : "offline");
      setVoiceConfig(cfg);
    });
    if (typeof window !== "undefined" && "speechSynthesis" in window) window.speechSynthesis.getVoices();
  }, []);

  useEffect(() => {
    messagesRef.current = messages;
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(messages.slice(-60)));
    } catch {
      /* ignore */
    }
    if (messages.length) scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
    else scrollRef.current?.scrollTo({ top: 0 });
  }, [messages, loading]);

  const push = (m: ConversationMessage) => {
    messagesRef.current = [...messagesRef.current, m];
    setMessages(messagesRef.current);
  };

  const ask = useCallback(async (text: string, mode: "chat" | "voice", viaVoice = false): Promise<AssistantResponse | null> => {
    const trimmed = text.trim();
    if (!trimmed) return null;
    push({ id: newId(), role: "user", content: trimmed, viaVoice });
    setLoading(true);
    try {
      // Voice calls ask the server to start the speech together with the answer.
      const response = await askAssistant(messagesRef.current, mode, undefined, mode === "voice");
      push({ id: newId(), role: "assistant", content: response.reply, response });
      setDoctor(response.doctor);
      setServer("online");
      return response;
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : "Something went wrong. Please try again.";
      if (err instanceof ApiError && err.status === undefined) setServer("offline");
      push({ id: newId(), role: "assistant", content: msg, error: true });
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  const send = async (e?: FormEvent) => {
    e?.preventDefault();
    if (!input.trim() || loading) return;
    const text = input;
    setInput("");
    const response = await ask(text, "chat");
    if (response && readAloud) engine.speak(response.reply).catch(() => undefined);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  };

  const dictate = async () => {
    if (dictating) {
      dictateAbort.current?.abort();
      setDictating(false);
      return;
    }
    engine.stopSpeaking();
    const ctl = new AbortController();
    dictateAbort.current = ctl;
    setDictating(true);
    try {
      const text = await engine.listen({ signal: ctl.signal, onInterim: setInput });
      setDictating(false);
      if (text) {
        setInput("");
        const response = await ask(text, "chat", true);
        if (response && readAloud) engine.speak(response.reply).catch(() => undefined);
      }
    } catch (err) {
      setDictating(false);
      if ((err as Error).name !== "AbortError") alert((err as Error).message);
    }
  };

  const clear = () => {
    engine.stopSpeaking();
    setMessages([]);
    messagesRef.current = [];
  };

  const askVoice = useCallback((text: string) => ask(text, "voice", true), [ask]);
  const greeting = useCallback((text: string) => push({ id: newId(), role: "assistant", content: text }), []);

  const statusDot = server === "online" ? "bg-emerald-400" : server === "offline" ? "bg-red-400" : "bg-slate-300";
  const statusText =
    server === "offline" ? "Offline" : server === "checking" ? "Connecting…" : voiceConfig && !voiceConfig.assistant_ready ? "AI not configured" : "Online";

  return (
    <div className="relative flex h-dvh flex-col overflow-hidden bg-[radial-gradient(ellipse_at_top,_#e6fffb_0%,_#f8fafc_45%,_#eef2ff_100%)]">
      <div className="bg-gradient-to-r from-rose-600 to-red-500 px-4 py-1 text-center text-[11px] font-medium text-white sm:text-xs">
        Medical emergency? Call{" "}
        <a href="tel:112" className="font-bold underline underline-offset-2">
          112
        </a>{" "}
        now — don&apos;t wait for an online answer.
      </div>

      <header className="sticky top-0 z-10 border-b border-white/60 bg-white/70 backdrop-blur-xl">
        <div className="mx-auto flex max-w-4xl items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="relative">
              <MiraAvatar size={42} />
              <span className={`absolute -bottom-0.5 -right-0.5 h-3 w-3 rounded-full border-2 border-white ${statusDot}`} />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-slate-900 sm:text-lg">{name}</h1>
              <p className="text-xs text-slate-500">
                AI Health Assistant{voiceConfig?.hospital_name ? ` · ${voiceConfig.hospital_name}` : ""} · {statusText}
              </p>
            </div>
          </div>
          <div className="flex items-center gap-1.5">
            <Link
              href="/research"
              title="Research mode: answers with cited sources"
              className="hidden items-center gap-1.5 rounded-full px-3 py-2 text-xs font-medium text-slate-500 transition hover:bg-slate-100 hover:text-slate-800 sm:inline-flex"
            >
              <BookIcon className="h-4 w-4" /> Research
            </Link>
            {support.speak && (
              <button
                onClick={() => {
                  if (readAloud) engine.stopSpeaking();
                  setReadAloud((v) => !v);
                }}
                aria-pressed={readAloud}
                title={readAloud ? "Stop reading replies aloud" : "Read replies aloud"}
                className={`inline-flex h-9 w-9 items-center justify-center rounded-full transition ${
                  readAloud ? "bg-teal-600 text-white shadow" : "text-slate-500 hover:bg-slate-100"
                }`}
              >
                {readAloud ? <SpeakerIcon className="h-4 w-4" /> : <SpeakerOffIcon className="h-4 w-4" />}
              </button>
            )}
            {messages.length > 0 && (
              <button
                onClick={clear}
                title="New conversation"
                className="inline-flex items-center gap-1 rounded-full px-3 py-2 text-xs font-medium text-slate-600 transition hover:bg-slate-100"
              >
                <PlusIcon className="h-4 w-4" /> New
              </button>
            )}
            {support.listen && (
              <button
                onClick={() => setCallOpen(true)}
                className="inline-flex items-center gap-1.5 rounded-full bg-gradient-to-r from-teal-500 to-indigo-500 px-4 py-2 text-xs font-semibold text-white shadow-md shadow-teal-500/20 transition hover:shadow-lg hover:brightness-110"
              >
                <PhoneIcon className="h-4 w-4" /> Call {name}
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto flex min-h-0 w-full max-w-4xl flex-1 flex-col px-4">
        <div ref={scrollRef} className="flex-1 space-y-5 overflow-y-auto py-6" aria-live="polite">
          {messages.length === 0 && (
            <div className="mx-auto flex max-w-2xl flex-col items-center py-6 text-center sm:py-10">
              <div className="animate-float">
                <MiraAvatar size={88} glow />
              </div>
              <h2 className="mt-6 text-3xl font-semibold tracking-tight text-slate-900 sm:text-4xl">
                Hi, I&apos;m{" "}
                <span className="bg-gradient-to-r from-teal-600 to-indigo-600 bg-clip-text text-transparent">{name}</span> 👋
              </h2>
              <p className="mt-3 max-w-lg text-[15px] leading-relaxed text-slate-600">
                Tell me what&apos;s bothering you. I&apos;ll ask a quick question or two, suggest what can help — home care and
                common medicines — and connect you to a doctor when you need one.
              </p>
              <div className="mt-5 flex flex-wrap justify-center gap-2">
                {FEATURES.map(({ icon: Icon, text }) => (
                  <span key={text} className="inline-flex items-center gap-1.5 rounded-full border border-teal-100 bg-white/80 px-3 py-1 text-xs font-medium text-teal-800 shadow-sm">
                    <Icon className="h-3.5 w-3.5" /> {text}
                  </span>
                ))}
              </div>
              {support.listen && (
                <button
                  onClick={() => setCallOpen(true)}
                  className="group mt-8 inline-flex items-center gap-3 rounded-full bg-gradient-to-r from-teal-500 via-cyan-500 to-indigo-500 py-3 pl-3 pr-7 text-base font-semibold text-white shadow-xl shadow-teal-500/25 transition hover:scale-[1.02] hover:shadow-2xl"
                >
                  <span className="relative flex h-10 w-10 items-center justify-center rounded-full bg-white/20">
                    <span className="absolute inset-0 animate-ping rounded-full bg-white/25" />
                    <PhoneIcon className="relative h-5 w-5" />
                  </span>
                  Talk to {name}
                </button>
              )}
              <p className="mt-3 text-xs text-slate-400">or type below</p>
              <div className="mt-6 grid w-full gap-2.5 sm:grid-cols-2">
                {EXAMPLES.map((q) => (
                  <button
                    key={q.label}
                    onClick={() => ask(q.text, "chat")}
                    className="flex items-center gap-3 rounded-2xl border border-white bg-white/80 px-4 py-3 text-left text-sm text-slate-700 shadow-sm ring-1 ring-slate-200/60 backdrop-blur transition hover:-translate-y-0.5 hover:shadow-md hover:ring-teal-300"
                  >
                    <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-teal-50 text-lg">{q.emoji}</span>
                    <span className="font-medium">{q.label}</span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m) => (
            <AssistantMessage key={m.id} message={m} />
          ))}

          {loading && !callOpen && (
            <div className="flex items-center gap-2.5">
              <MiraAvatar size={30} />
              <div className="flex items-center gap-1 rounded-2xl rounded-tl-md bg-white px-4 py-3 shadow-sm ring-1 ring-slate-200/70" aria-label={`${name} is typing`}>
                <span className="typing-dot h-2 w-2 rounded-full bg-teal-500" />
                <span className="typing-dot h-2 w-2 rounded-full bg-cyan-500" />
                <span className="typing-dot h-2 w-2 rounded-full bg-indigo-500" />
              </div>
            </div>
          )}
        </div>

        <div className="pb-4 pt-2">
          <form
            onSubmit={send}
            className="flex items-end gap-1.5 rounded-3xl border border-white bg-white/90 p-1.5 shadow-lg shadow-slate-200/60 ring-1 ring-slate-200/70 backdrop-blur focus-within:ring-2 focus-within:ring-teal-400"
          >
            <label htmlFor="assistant-input" className="sr-only">
              Your message
            </label>
            <textarea
              id="assistant-input"
              rows={1}
              maxLength={1000}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={onKeyDown}
              placeholder={dictating ? "Listening…" : `Message ${name} — e.g. "I have a headache since morning"`}
              className="max-h-40 min-h-[44px] flex-1 resize-none bg-transparent px-3.5 py-3 text-sm outline-none placeholder:text-slate-400"
            />
            {support.listen && (
              <button
                type="button"
                onClick={dictate}
                disabled={loading}
                title={dictating ? "Stop listening" : "Speak your message"}
                aria-label={dictating ? "Stop listening" : "Speak your message"}
                className={`flex h-11 w-11 items-center justify-center rounded-full transition disabled:opacity-40 ${
                  dictating ? "animate-pulse bg-rose-500 text-white" : "text-slate-500 hover:bg-slate-100 hover:text-teal-700"
                }`}
              >
                <MicIcon className="h-5 w-5" />
              </button>
            )}
            <button
              type="submit"
              disabled={loading || !input.trim()}
              aria-label="Send"
              className="flex h-11 w-11 items-center justify-center rounded-full bg-gradient-to-br from-teal-500 to-indigo-500 text-white shadow transition hover:brightness-110 disabled:from-slate-200 disabled:to-slate-200 disabled:text-slate-400 disabled:shadow-none"
            >
              <SendIcon className="h-[18px] w-[18px]" />
            </button>
          </form>
          {doctor && messages.length > 0 && (
            <details className="mt-2 text-xs">
              <summary className="cursor-pointer text-center text-slate-500 hover:text-teal-700">Talk to a real doctor</summary>
              <div className="mt-2">
                <DoctorConnect doctor={doctor} />
              </div>
            </details>
          )}
          <p className="mt-2 text-center text-[11px] leading-snug text-slate-400">
            {name} is an AI assistant, not a doctor — guidance only, not a diagnosis or prescription. Always read the medicine
            label.
          </p>
        </div>
      </main>

      {callOpen && (
        <VoiceCall
          engine={engine}
          name={name}
          hospital={voiceConfig?.hospital_name ?? null}
          onAsk={askVoice}
          onGreeting={greeting}
          onClose={() => setCallOpen(false)}
          doctor={doctor}
        />
      )}
    </div>
  );
}
