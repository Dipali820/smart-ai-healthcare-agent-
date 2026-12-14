"use client";

import { liveSttUrl, prepareSpeechStream, transcribeAudio, type VoiceConfig } from "./assistant";

/* eslint-disable @typescript-eslint/no-explicit-any */
type SpeechRecognitionCtor = new () => any;

function recognitionCtor(): SpeechRecognitionCtor | null {
  if (typeof window === "undefined") return null;
  const w = window as any;
  return w.SpeechRecognition || w.webkitSpeechRecognition || null;
}

export function voiceSupported(config: VoiceConfig | null): { listen: boolean; speak: boolean } {
  if (typeof window === "undefined") return { listen: false, speak: false };
  const canRecord = !!navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== "undefined";
  const listen = config?.stt && config.stt !== "browser" ? canRecord : !!recognitionCtor();
  const speak = (config?.tts && config.tts !== "browser") || "speechSynthesis" in window;
  return { listen, speak };
}

/** Pick the most natural-sounding English voice the browser offers. */
function bestBrowserVoice(): SpeechSynthesisVoice | undefined {
  const voices = window.speechSynthesis.getVoices().filter((v) => v.lang.toLowerCase().startsWith("en"));
  const prefer = [/natural/i, /neural/i, /google uk english female/i, /samantha/i, /google us english/i, /en-in/i];
  for (const re of prefer) {
    const v = voices.find((x) => re.test(x.name) || re.test(x.lang));
    if (v) return v;
  }
  return voices[0];
}

const MIC_HELP =
  "Microphone access is blocked. Open this page in Chrome, Edge or Safari (not an in-app preview), " +
  "click the lock/microphone icon in the address bar and choose Allow, then reload. On a Mac also check " +
  "System Settings → Privacy & Security → Microphone and turn your browser on.";

/** Turn getUserMedia / speech-recognition failures into a message a user can act on. */
export function micErrorMessage(err: unknown): string {
  const name = (err as { name?: string })?.name || "";
  if (typeof window !== "undefined" && !window.isSecureContext) {
    return "The microphone only works on https:// or http://localhost. Open the app at http://localhost:3000 or over https.";
  }
  if (name === "NotAllowedError" || name === "SecurityError" || name === "not-allowed" || name === "service-not-allowed") return MIC_HELP;
  if (name === "NotFoundError" || name === "audio-capture") return "No microphone was found. Connect a microphone or headset and try again.";
  if (name === "NotReadableError") return "The microphone is being used by another app (Zoom, Teams…). Close it and try again.";
  return (err as Error)?.message || "Could not start the microphone.";
}

export interface ListenOptions {
  signal?: AbortSignal;
  onLevel?: (level: number) => void; // 0..1 microphone level, for animation
  onInterim?: (text: string) => void;
  silenceMs?: number;
  maxMs?: number;
}

/**
 * Speech in / speech out, using the server providers (Deepgram / Groq / ElevenLabs)
 * when configured, otherwise the browser's built-in Web Speech API.
 */
export class VoiceEngine {
  private audio: HTMLAudioElement | null = null;
  private audioUrl: string | null = null;

  constructor(private config: VoiceConfig | null, private lang = "en-IN") {}

  get usesServerStt() {
    return !!this.config && this.config.stt !== "browser";
  }

  get usesServerTts() {
    return !!this.config && this.config.tts !== "browser";
  }

  // ------------------------------------------------------------------ listen
  listen(opts: ListenOptions = {}): Promise<string> {
    return this.usesServerStt ? this.listenServer(opts) : this.listenBrowser(opts);
  }

  listenBrowser({ signal, onInterim, onLevel }: ListenOptions): Promise<string> {
    const Ctor = recognitionCtor();
    if (!Ctor) return Promise.reject(new Error("Speech recognition is not supported in this browser. Try Chrome or Edge."));
    return new Promise((resolve, reject) => {
      const rec = new Ctor();
      rec.lang = this.lang;
      rec.interimResults = true;
      rec.continuous = false;
      rec.maxAlternatives = 1;
      let finalText = "";
      let settled = false;
      const done = (fn: () => void) => {
        if (settled) return;
        settled = true;
        onLevel?.(0);
        fn();
      };
      rec.onresult = (e: any) => {
        let interim = "";
        for (let i = e.resultIndex; i < e.results.length; i++) {
          const r = e.results[i];
          if (r.isFinal) finalText += r[0].transcript;
          else interim += r[0].transcript;
        }
        onLevel?.(0.6);
        onInterim?.((finalText + " " + interim).trim());
      };
      rec.onerror = (e: any) => {
        if (e.error === "no-speech" || e.error === "aborted") done(() => resolve(finalText.trim()));
        else if (e.error === "not-allowed" || e.error === "service-not-allowed" || e.error === "audio-capture")
          done(() => reject(new Error(micErrorMessage({ name: e.error }))));
        else done(() => reject(new Error(`Speech recognition error: ${e.error}`)));
      };
      rec.onend = () => done(() => resolve(finalText.trim()));
      signal?.addEventListener("abort", () => {
        try {
          rec.abort();
        } catch {
          /* ignore */
        }
        done(() => reject(new DOMException("Aborted", "AbortError")));
      });
      rec.start();
    });
  }

  /** Record until the speaker pauses, then transcribe on the server. Uses the call's open mic if there is one. */
  private async listenServer({ signal, onLevel, onInterim, silenceMs = 700, maxMs = 30000 }: ListenOptions): Promise<string> {
    const temporary = !this.mic;
    const mic = this.mic ?? (await MicSession.open());
    try {
      const rec = mic.startRecorder();
      return await this.finishUtterance(mic, rec, false, { signal, onLevel, onInterim, silenceMs, maxMs });
    } finally {
      if (temporary) mic.close();
    }
  }

  get usesLiveStt() {
    return !!this.config?.live_stt;
  }

  /** Record until the caller pauses, then get the text (live stream if possible, else upload). */
  private async finishUtterance(
    mic: MicSession,
    rec: ActiveRecorder,
    heard: boolean,
    { signal, onLevel, onInterim, silenceMs = 700, maxMs = 30000 }: ListenOptions,
  ): Promise<string> {
    const live = this.usesLiveStt ? new LiveTranscriber(onInterim) : null;
    if (live) rec.attach((chunk) => live.send(chunk));
    let blob: Blob | null;
    try {
      blob = await mic.recordUtterance({ signal, onLevel, silenceMs, maxMs, recorder: rec, heard });
    } catch (err) {
      live?.close();
      throw err;
    }
    if (!blob) {
      live?.close();
      return "";
    }
    if (live) {
      const text = await live.finalize();
      if (text !== null) return text;
    }
    return transcribeAudio(blob, signal); // fallback: upload the recording
  }

  // --------------------------------------------------------------- call mic
  private mic: MicSession | null = null;

  /** Keep one microphone open for a whole call (faster turns, and needed for barge-in). */
  async openMic(): Promise<MicSession> {
    if (!this.mic) this.mic = await MicSession.open();
    return this.mic;
  }

  closeMic() {
    this.mic?.close();
    this.mic = null;
  }

  /**
   * Speak `text`, but stop as soon as the caller starts talking (barge-in).
   * Returns what the caller said while interrupting ("" if they were silent or tapped to interrupt).
   */
  async speakInterruptible(
    text: string,
    opts: { signal?: AbortSignal; onBargeIn?: () => void; onLevel?: (l: number) => void; audioUrl?: string | null } = {},
  ): Promise<{ interrupted: boolean; text: string }> {
    const mic = this.mic;
    const speakCtl = new AbortController();
    const watchCtl = new AbortController();
    const forward = () => speakCtl.abort();
    opts.signal?.addEventListener("abort", forward);

    const spoken = this.speak(text, speakCtl.signal, opts.audioUrl).then(
      () => "done" as const,
      (err) => ((err as Error).name === "AbortError" ? ("aborted" as const) : ("done" as const)),
    );
    const barge = mic
      ? mic.detectBargeIn({ signal: watchCtl.signal }).then(
          (rec) => ({ kind: "barge" as const, rec }),
          () => ({ kind: "none" as const, rec: null }),
        )
      : new Promise<{ kind: "none"; rec: null }>(() => undefined);

    try {
      const first = await Promise.race([spoken, barge]);
      if (typeof first === "object" && first.kind === "barge") {
        speakCtl.abort();
        this.stopSpeaking();
        opts.onBargeIn?.();
        if (this.usesServerStt && mic) {
          // The recorder started at the first syllable, so nothing the caller said is lost.
          const said = await this.finishUtterance(mic, first.rec, true, { signal: opts.signal, onLevel: opts.onLevel });
          return { interrupted: true, text: said };
        }
        first.rec?.discard();
        return { interrupted: true, text: await this.listenBrowser({ signal: opts.signal, onLevel: opts.onLevel }) };
      }
      watchCtl.abort();
      return { interrupted: first === "aborted", text: "" };
    } finally {
      watchCtl.abort();
      opts.signal?.removeEventListener("abort", forward);
    }
  }

  // ------------------------------------------------------------------- speak
  async speak(text: string, signal?: AbortSignal, audioUrl?: string | null): Promise<void> {
    this.stopSpeaking();
    if (!text.trim()) return;
    if (this.usesServerTts) {
      try {
        // The server may already have started this audio together with the answer.
        const url = audioUrl || (await prepareSpeechStream(text, signal));
        await this.playUrl(url, signal);
        return;
      } catch (err) {
        if ((err as Error).name === "AbortError") throw err;
        console.warn("Server TTS failed, using browser voice", err);
      }
    }
    await this.speakBrowser(text, signal);
  }

  /** Stream audio from the server: playback starts after the first chunk arrives. */
  private playUrl(url: string, signal?: AbortSignal): Promise<void> {
    return new Promise((resolve, reject) => {
      const audio = new Audio();
      audio.preload = "auto";
      audio.src = url;
      this.audio = audio;
      let started = false;
      audio.onplaying = () => (started = true);
      audio.onended = () => resolve();
      // If it fails before any sound played, the caller falls back to the browser voice.
      audio.onerror = () => (started ? resolve() : reject(new Error("Audio playback failed")));
      signal?.addEventListener("abort", () => {
        this.stopSpeaking();
        reject(new DOMException("Aborted", "AbortError"));
      });
      audio.play().catch(reject);
    });
  }

  private speakBrowser(text: string, signal?: AbortSignal): Promise<void> {
    if (!("speechSynthesis" in window)) return Promise.resolve();
    const synth = window.speechSynthesis;
    // Speak sentence by sentence: avoids Chrome cutting off long utterances.
    const parts = text.match(/[^.!?\n]+[.!?]?/g)?.map((s) => s.trim()).filter(Boolean) ?? [text];
    const voice = bestBrowserVoice();
    return new Promise((resolve, reject) => {
      let index = 0;
      const next = () => {
        if (signal?.aborted) return;
        if (index >= parts.length) return resolve();
        const u = new SpeechSynthesisUtterance(parts[index++]);
        if (voice) u.voice = voice;
        u.lang = voice?.lang || "en-US";
        u.rate = 1.0;
        u.pitch = 1.0;
        u.onend = next;
        u.onerror = (e) => (e.error === "interrupted" || e.error === "canceled" ? resolve() : next());
        synth.speak(u);
      };
      signal?.addEventListener("abort", () => {
        synth.cancel();
        reject(new DOMException("Aborted", "AbortError"));
      });
      next();
    });
  }

  stopSpeaking() {
    if (this.audio) {
      this.audio.pause();
      this.audio.removeAttribute("src");
      this.audio.load();
      this.audio = null;
    }
    if (this.audioUrl) {
      URL.revokeObjectURL(this.audioUrl);
      this.audioUrl = null;
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) window.speechSynthesis.cancel();
  }
}


// ---------------------------------------------------------------------------
// Microphone session: one open mic, a noise floor, recording and barge-in.
// ---------------------------------------------------------------------------

const MIME = () =>
  ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"].find((m) => MediaRecorder.isTypeSupported(m));

export interface ActiveRecorder {
  stop(): Promise<Blob>;
  discard(): void;
  /** Forward every chunk (already recorded and future) to `fn`, e.g. a LiveTranscriber. */
  attach(fn: (chunk: Blob) => void): void;
}

export class MicSession {
  private data: Uint8Array<ArrayBuffer>;
  private noise = 0.01;

  private constructor(
    private stream: MediaStream,
    private ctx: AudioContext,
    private analyser: AnalyserNode,
  ) {
    this.data = new Uint8Array(new ArrayBuffer(analyser.fftSize));
  }

  static async open(): Promise<MicSession> {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error(micErrorMessage(null));
    let stream: MediaStream;
    try {
      // Echo cancellation keeps Asha's own voice (from the speakers) out of the mic as much as possible.
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (err) {
      throw new Error(micErrorMessage(err));
    }
    const ctx = new AudioContext();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    ctx.createMediaStreamSource(stream).connect(analyser);
    const mic = new MicSession(stream, ctx, analyser);
    await mic.calibrate();
    return mic;
  }

  /** Measure background noise for ~300 ms. */
  private async calibrate() {
    const samples: number[] = [];
    const end = performance.now() + 300;
    while (performance.now() < end) {
      samples.push(this.rms());
      await new Promise((r) => setTimeout(r, 30));
    }
    if (samples.length) this.noise = Math.max(0.004, samples.reduce((a, b) => a + b, 0) / samples.length);
  }

  rms(): number {
    this.analyser.getByteTimeDomainData(this.data);
    let sum = 0;
    for (let i = 0; i < this.data.length; i++) {
      const v = (this.data[i] - 128) / 128;
      sum += v * v;
    }
    return Math.sqrt(sum / this.data.length);
  }

  private get speechThreshold() {
    return Math.max(0.02, this.noise * 2.5);
  }

  /** Stricter threshold while Asha is talking, so leftover echo does not count as the caller. */
  private get bargeThreshold() {
    return Math.max(0.045, this.noise * 5);
  }

  startRecorder(): ActiveRecorder {
    const mime = MIME();
    const recorder = new MediaRecorder(this.stream, mime ? { mimeType: mime } : undefined);
    const chunks: Blob[] = [];
    let sink: ((chunk: Blob) => void) | null = null;
    recorder.ondataavailable = (e) => {
      if (!e.data.size) return;
      chunks.push(e.data);
      sink?.(e.data);
    };
    recorder.start(100);
    return {
      attach: (fn) => {
        chunks.forEach(fn);
        sink = fn;
      },
      stop: () =>
        new Promise<Blob>((resolve) => {
          recorder.onstop = () => resolve(new Blob(chunks, { type: recorder.mimeType || "audio/webm" }));
          if (recorder.state !== "inactive") recorder.stop();
          else resolve(new Blob(chunks, { type: recorder.mimeType || "audio/webm" }));
        }),
      discard: () => {
        recorder.ondataavailable = null;
        if (recorder.state !== "inactive") recorder.stop();
      },
    };
  }

  /**
   * Resolves when the caller has been talking for `minMs` (barge-in). Recording starts at the
   * first loud frame and is handed over, so the start of what they said is kept.
   */
  detectBargeIn({ signal, minMs = 350 }: { signal?: AbortSignal; minMs?: number }): Promise<ActiveRecorder> {
    return new Promise((resolve, reject) => {
      let rec: ActiveRecorder | null = null;
      let onset = 0;
      let lastLoud = 0;
      // Level of Asha's own voice leaking back into the mic (speaker echo). The caller must be
      // clearly louder than this, so laptop speakers don't make Asha interrupt herself.
      let echo = this.noise;
      const startedAt = performance.now();
      const timer = setInterval(() => {
        const now = performance.now();
        const level = this.rms();
        const threshold = Math.max(this.bargeThreshold, echo * 2.5);
        const loud = level > threshold;
        if (!loud) echo = echo * 0.9 + level * 0.1; // learn the echo level while the caller is quiet
        // First 0.6 s: only learn the echo, never trigger.
        if (now - startedAt < 600) return;
        if (loud) {
          if (!rec) {
            rec = this.startRecorder();
            onset = now;
          }
          lastLoud = now;
          if (now - onset >= minMs) {
            clearInterval(timer);
            resolve(rec);
          }
        } else if (rec && now - lastLoud > 200) {
          rec.discard(); // a cough or a click, not speech
          rec = null;
        }
      }, 30);
      signal?.addEventListener("abort", () => {
        clearInterval(timer);
        rec?.discard();
        reject(new DOMException("Aborted", "AbortError"));
      });
    });
  }

  /** Record one utterance: until `silenceMs` of quiet after speech. Returns null if nobody spoke. */
  recordUtterance({
    signal,
    onLevel,
    silenceMs = 700,
    maxMs = 30000,
    noSpeechMs = 10000,
    recorder,
    heard = false,
  }: {
    signal?: AbortSignal;
    onLevel?: (l: number) => void;
    silenceMs?: number;
    maxMs?: number;
    noSpeechMs?: number;
    recorder?: ActiveRecorder | null;
    heard?: boolean;
  }): Promise<Blob | null> {
    const rec = recorder ?? this.startRecorder();
    return new Promise((resolve, reject) => {
      const started = performance.now();
      let heardSpeech = heard;
      let lastVoice = heard ? started : 0;
      const finish = async () => {
        clearInterval(timer);
        onLevel?.(0);
        if (!heardSpeech) {
          rec.discard();
          return resolve(null);
        }
        resolve(await rec.stop());
      };
      const timer = setInterval(() => {
        const rms = this.rms();
        const now = performance.now();
        onLevel?.(Math.min(1, rms * 6));
        if (rms > this.speechThreshold) {
          heardSpeech = true;
          lastVoice = now;
        } else if (!heardSpeech) {
          this.noise = this.noise * 0.97 + rms * 0.03; // follow slow changes in background noise
        }
        const silentFor = now - (lastVoice || started);
        if ((heardSpeech && silentFor > silenceMs) || (!heardSpeech && now - started > noSpeechMs) || now - started > maxMs) {
          finish();
        }
      }, 30);
      signal?.addEventListener("abort", () => {
        clearInterval(timer);
        onLevel?.(0);
        rec.discard();
        reject(new DOMException("Aborted", "AbortError"));
      });
    });
  }

  close() {
    this.stream.getTracks().forEach((t) => t.stop());
    this.ctx.close().catch(() => undefined);
  }
}


// ---------------------------------------------------------------------------
// Live speech-to-text: audio is streamed while the caller talks, so the text is
// ready almost as soon as they stop (no upload + batch transcription wait).
// ---------------------------------------------------------------------------

export class LiveTranscriber {
  private ws: WebSocket;
  private queue: Blob[] = [];
  private finals: string[] = [];
  private interim = "";
  private open = false;
  private failed = false;
  private finalizeResolve: (() => void) | null = null;

  constructor(private onText?: (text: string) => void) {
    this.ws = new WebSocket(liveSttUrl());
    this.ws.binaryType = "arraybuffer";
    this.ws.onmessage = (e) => {
      let msg: { type: string; text?: string; is_final?: boolean; from_finalize?: boolean };
      try {
        msg = JSON.parse(e.data as string);
      } catch {
        return;
      }
      if (msg.type === "ready") {
        this.open = true;
        this.queue.forEach((b) => this.ws.send(b));
        this.queue = [];
      } else if (msg.type === "transcript") {
        if (msg.is_final) {
          if (msg.text) this.finals.push(msg.text);
          this.interim = "";
        } else {
          this.interim = msg.text || "";
        }
        this.onText?.(this.text);
        if (msg.from_finalize) this.finalizeResolve?.();
      } else if (msg.type === "error") {
        this.failed = true;
        this.finalizeResolve?.();
      }
    };
    this.ws.onerror = () => {
      this.failed = true;
      this.finalizeResolve?.();
    };
    this.ws.onclose = () => this.finalizeResolve?.();
  }

  get text() {
    return [...this.finals, this.interim].join(" ").replace(/\s+/g, " ").trim();
  }

  send(chunk: Blob) {
    if (this.failed) return;
    if (this.open && this.ws.readyState === WebSocket.OPEN) this.ws.send(chunk);
    else this.queue.push(chunk);
  }

  /**
   * Ask Deepgram to flush and return the final text. Returns null if live transcription
   * failed, so the caller can fall back to uploading the recording.
   */
  async finalize(timeoutMs = 1500): Promise<string | null> {
    if (this.failed || this.ws.readyState > WebSocket.OPEN) return this.close(), this.finals.length ? this.text : null;
    if (!this.open) {
      // Not connected yet (very short utterance): wait briefly for the connection.
      for (let waited = 0; !this.open && !this.failed && waited < 1200; waited += 50) {
        await new Promise((r) => setTimeout(r, 50));
      }
      if (!this.open) return this.close(), null;
    }
    const done = new Promise<void>((resolve) => (this.finalizeResolve = resolve));
    this.ws.send(JSON.stringify({ type: "Finalize" }));
    await Promise.race([done, new Promise((r) => setTimeout(r, timeoutMs))]);
    const text = this.failed && !this.finals.length ? null : this.text;
    this.close();
    return text;
  }

  close() {
    try {
      if (this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify({ type: "CloseStream" }));
      this.ws.close();
    } catch {
      /* ignore */
    }
  }
}
