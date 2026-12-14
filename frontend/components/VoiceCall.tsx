"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { AssistantResponse, DoctorContact } from "@/lib/assistant";
import type { VoiceEngine } from "@/lib/voice";
import { MiraAvatar, PhoneOffIcon } from "./icons";

type CallState = "connecting" | "listening" | "thinking" | "speaking" | "paused" | "ended";

const greetingFor = (name: string, hospital: string | null) =>
  `Hello, I'm ${name}, your AI health assistant${hospital ? ` from ${hospital}` : ""}. How can I help you today?`;

const STATUS: Record<CallState, string> = {
  connecting: "Connecting…",
  listening: "Listening…",
  thinking: "Thinking…",
  speaking: "Speaking — just talk to interrupt",
  paused: "Paused — tap the orb to talk",
  ended: "Call ended",
};

function formatTime(seconds: number) {
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export default function VoiceCall({
  engine,
  name,
  hospital,
  onAsk,
  onGreeting,
  onClose,
  doctor,
}: {
  engine: VoiceEngine;
  name: string;
  hospital: string | null;
  onAsk: (text: string) => Promise<AssistantResponse | null>;
  onGreeting: (text: string) => void;
  onClose: () => void;
  doctor: DoctorContact | null;
}) {
  const [state, setState] = useState<CallState>("connecting");
  const [level, setLevel] = useState(0);
  const [caption, setCaption] = useState("");
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setSeconds((v) => (endedRef.current ? v : v + 1)), 1000);
    return () => clearInterval(t);
  }, []);
  const [lastReply, setLastReply] = useState<AssistantResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const activeRef = useRef(true);
  const loopRunning = useRef(false);

  const endedRef = useRef(false);

  /** Hang up: stop audio, release the mic and close the call screen. */
  const finishCall = useCallback(
    (auto: boolean) => {
      if (endedRef.current) return;
      endedRef.current = true;
      activeRef.current = false;
      abortRef.current?.abort();
      engine.stopSpeaking();
      engine.closeMic();
      setLevel(0);
      setState("ended");
      if (auto) setTimeout(onClose, 2500); // let the caller see "Call ended" briefly
      else onClose();
    },
    [engine, onClose],
  );

  /** Speak a reply; if the caller talks over it, return what they said. */
  const say = useCallback(
    async (text: string, audioUrl?: string | null): Promise<{ interrupted: boolean; text: string }> => {
      const ctl = new AbortController();
      abortRef.current = ctl;
      setState("speaking");
      setCaption(text);
      try {
        return await engine.speakInterruptible(text, {
          signal: ctl.signal,
          audioUrl,
          onLevel: setLevel,
          onBargeIn: () => {
            setState("listening");
            setCaption("");
          },
        });
      } catch (err) {
        if ((err as Error).name !== "AbortError") console.warn(err);
        return { interrupted: true, text: "" };
      }
    },
    [engine],
  );

  const runLoop = useCallback(
    async (greet: boolean) => {
      if (loopRunning.current) return;
      loopRunning.current = true;
      let misses = 0;
      let pending = ""; // words said while interrupting Asha
      try {
        // Open the mic while the greeting plays, so the caller hears Mira straight away.
        setState("connecting");
        const micReady = engine.openMic().then(
          () => null,
          (err: Error) => err,
        );
        if (greet) {
          const greeting = greetingFor(name, hospital);
          onGreeting(greeting);
          pending = (await say(greeting)).text;
        }
        const micError = await micReady;
        if (micError) {
          setError(micError.message);
          setState("paused");
          return;
        }
        while (activeRef.current) {
          let text = pending;
          pending = "";
          if (!text) {
            const ctl = new AbortController();
            abortRef.current = ctl;
            setState("listening");
            setCaption("");
            try {
              text = await engine.listen({ signal: ctl.signal, onLevel: setLevel, onInterim: setCaption });
            } catch (err) {
              if ((err as Error).name === "AbortError") return;
              setError((err as Error).message);
              setState("paused");
              return;
            }
          }
          if (!activeRef.current) return;
          if (!text) {
            if (++misses >= 2) {
              setState("paused");
              return;
            }
            continue;
          }
          misses = 0;
          setCaption(text);
          setState("thinking");
          const response = await onAsk(text);
          if (!activeRef.current) return;
          if (!response) {
            setState("paused");
            setError("Sorry, something went wrong. Tap to try again.");
            return;
          }
          setLastReply(response);
          const spoken = await say(response.reply, response.audio_url);
          if (!activeRef.current) return;
          if (spoken.text) {
            pending = spoken.text; // caller talked over Asha: answer what they said
            continue;
          }
          if (response.end_call && !spoken.interrupted) {
            finishCall(true);
            return;
          }
          if (response.stage === "emergency") {
            setState("paused");
            return;
          }
        }
      } finally {
        loopRunning.current = false;
        setLevel(0);
      }
    },
    [engine, onAsk, onGreeting, say, finishCall, name, hospital],
  );

  useEffect(() => {
    activeRef.current = true;
    endedRef.current = false;
    // Start on the next tick: React (dev / StrictMode) mounts effects twice, and starting at once
    // would let the first, discarded mount cancel the greeting.
    const start = setTimeout(() => runLoop(true), 0);
    return () => {
      clearTimeout(start);
      activeRef.current = false;
      abortRef.current?.abort();
      engine.stopSpeaking();
      engine.closeMic();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const tapOrb = () => {
    setError(null);
    if (state === "speaking") {
      // Tap to interrupt: stop talking; the loop goes back to listening.
      abortRef.current?.abort();
      engine.stopSpeaking();
    } else if (state === "paused") {
      runLoop(false);
    }
  };

  const endCall = () => finishCall(false);

  const emergency = lastReply?.stage === "emergency";
  const speaker = state === "speaking" ? name : state === "listening" || state === "thinking" ? "You" : null;
  const ring = state === "listening" ? 1 + level * 0.6 : state === "speaking" ? 1.12 : 1;
  const tone =
    state === "listening"
      ? "from-emerald-300 via-teal-400 to-cyan-500"
      : state === "speaking"
        ? "from-teal-300 via-cyan-400 to-indigo-500"
        : state === "thinking"
          ? "from-indigo-300 via-violet-400 to-fuchsia-500"
          : "from-slate-400 via-slate-500 to-slate-600";

  return (
    <div className="fixed inset-0 z-50 flex flex-col overflow-hidden bg-slate-950 text-white">
      {/* Ambient background */}
      <div className="pointer-events-none absolute -left-32 -top-32 h-96 w-96 animate-blob rounded-full bg-teal-500/30 blur-3xl" />
      <div className="pointer-events-none absolute -bottom-40 -right-24 h-[28rem] w-[28rem] animate-blob rounded-full bg-indigo-600/30 blur-3xl [animation-delay:-6s]" />
      <div className="pointer-events-none absolute left-1/2 top-1/3 h-72 w-72 -translate-x-1/2 animate-blob rounded-full bg-cyan-400/10 blur-3xl [animation-delay:-3s]" />

      <header className="relative flex items-center justify-between px-6 pt-6 sm:px-10">
        <div className="flex items-center gap-3">
          <MiraAvatar size={40} />
          <div>
            <p className="text-sm font-semibold">{name}</p>
            <p className="text-xs text-white/60">AI Health Assistant{hospital ? ` · ${hospital}` : ""}</p>
          </div>
        </div>
        <span className="inline-flex items-center gap-2 rounded-full bg-white/10 px-3 py-1 text-xs font-medium tabular-nums text-white/80 ring-1 ring-white/15 backdrop-blur">
          <span className={`h-2 w-2 rounded-full ${state === "ended" ? "bg-slate-400" : "animate-pulse bg-emerald-400"}`} />
          {state === "ended" ? "Ended" : "Live"} · {formatTime(seconds)}
        </span>
      </header>

      <main className="relative flex flex-1 flex-col items-center justify-center px-6">
        <button onClick={tapOrb} aria-label={STATUS[state]} className="relative flex h-64 w-64 items-center justify-center rounded-full focus:outline-none">
          {/* Halo rings */}
          <span
            className={`absolute inset-0 rounded-full bg-gradient-to-br ${tone} opacity-20 blur-2xl transition-transform duration-150`}
            style={{ transform: `scale(${ring * 1.1})` }}
          />
          {(state === "speaking" || state === "thinking") && (
            <>
              <span className="absolute inset-6 animate-ring rounded-full border border-white/30" />
              <span className="absolute inset-6 animate-ring rounded-full border border-white/20 [animation-delay:0.8s]" />
            </>
          )}
          <span
            className={`absolute inset-10 rounded-full bg-gradient-to-br ${tone} opacity-40 transition-transform duration-100`}
            style={{ transform: `scale(${ring})` }}
          />
          <span
            className={`relative flex h-40 w-40 items-center justify-center rounded-full bg-gradient-to-br ${tone} shadow-[0_0_80px_-10px_rgba(45,212,191,0.6)] ring-1 ring-white/30 transition-transform duration-100 ${
              state === "thinking" ? "animate-pulse" : ""
            }`}
            style={{ transform: `scale(${state === "listening" ? 1 + level * 0.15 : 1})` }}
          >
            <svg viewBox="0 0 24 24" className="h-16 w-16" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
              <path d="M3 12h4l2-5 3 10 2-5h7" />
            </svg>
          </span>
        </button>

        <p className="mt-8 text-sm font-medium tracking-wide text-teal-200">{STATUS[state]}</p>

        <div className="mt-5 min-h-[5.5rem] w-full max-w-xl">
          {caption && (
            <div className="rounded-2xl bg-white/[0.07] px-5 py-4 text-center ring-1 ring-white/10 backdrop-blur-md">
              {speaker && <p className="mb-1 text-[11px] font-semibold uppercase tracking-widest text-white/50">{speaker}</p>}
              <p className="max-h-36 overflow-y-auto text-[15px] leading-relaxed text-white/90">{caption}</p>
            </div>
          )}
          {error && <p className="mt-3 text-center text-sm text-rose-300">{error}</p>}
        </div>
      </main>

      <footer className="relative flex flex-col items-center gap-4 px-6 pb-8">
        {(emergency || lastReply?.recommend_doctor) && doctor && state !== "ended" && (
          <div className="flex flex-wrap justify-center gap-2">
            <a href={`tel:${doctor.emergency_number}`} className="rounded-full bg-rose-600 px-4 py-2 text-sm font-semibold shadow-lg shadow-rose-900/40 hover:bg-rose-500">
              Call {doctor.emergency_number}
            </a>
            {doctor.phone && (
              <a href={`tel:${doctor.phone}`} className="rounded-full bg-white/10 px-4 py-2 text-sm font-semibold ring-1 ring-white/20 backdrop-blur hover:bg-white/20">
                Call doctor
              </a>
            )}
            {doctor.booking_url && (
              <a href={doctor.booking_url} target="_blank" rel="noreferrer" className="rounded-full bg-white/10 px-4 py-2 text-sm font-semibold ring-1 ring-white/20 backdrop-blur hover:bg-white/20">
                Consult a doctor online
              </a>
            )}
          </div>
        )}
        <button
          onClick={endCall}
          aria-label="End call"
          className="flex h-16 w-16 items-center justify-center rounded-full bg-rose-500 shadow-xl shadow-rose-900/50 transition hover:scale-105 hover:bg-rose-400"
        >
          <PhoneOffIcon className="h-7 w-7" />
        </button>
        <p className="max-w-md text-center text-[11px] text-white/40">
          {name} is an AI, not a doctor. In an emergency call {doctor?.emergency_number ?? "112"}. Headphones give the best experience.
        </p>
      </footer>
    </div>
  );
}
