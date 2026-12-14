"""Speech-to-text and text-to-speech providers.

STT: Deepgram (nova-3-medical, good with medicine names) or Groq (Whisper, free tier).
TTS: Deepgram Aura-2 or ElevenLabs (most natural).
"browser" means the frontend uses the Web Speech API itself and these endpoints are not used.
"""

from __future__ import annotations

import secrets
import threading
import time
from typing import Callable, Iterator

import httpx

from app.config.settings import Settings
from app.utils.logging_config import get_logger

logger = get_logger(__name__)


class VoiceError(RuntimeError):
    """Provider not configured or the upstream call failed."""


def _key(secret) -> str | None:
    return secret.get_secret_value() if secret and secret.get_secret_value() else None


class VoiceService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        # One shared client keeps TLS connections to Deepgram/Groq open between turns,
        # saving the connection set-up time on every request.
        self._http = httpx.Client(
            timeout=httpx.Timeout(settings.voice_timeout_seconds, read=60.0),
            limits=httpx.Limits(max_keepalive_connections=10, keepalive_expiry=60),
        )

    # ------------------------------------------------------------- config
    @property
    def stt_provider(self) -> str:
        s = self.settings
        if s.stt_provider == "deepgram" and _key(s.deepgram_api_key):
            return "deepgram"
        if s.stt_provider == "groq" and self._groq_key():
            return "groq"
        return "browser"

    @property
    def tts_provider(self) -> str:
        s = self.settings
        if s.tts_provider == "deepgram" and _key(s.deepgram_api_key):
            return "deepgram"
        if s.tts_provider == "elevenlabs" and _key(s.elevenlabs_api_key):
            return "elevenlabs"
        if s.tts_provider == "groq" and self._groq_key():
            return "groq"
        return "browser"

    @property
    def tts_media_type(self) -> str:
        return "audio/wav" if self.tts_provider == "groq" else "audio/mpeg"

    def _groq_key(self) -> str | None:
        s = self.settings
        key = _key(s.groq_api_key)
        if key:
            return key
        # Reuse the LLM key when the OpenAI-compatible provider is Groq.
        if s.openai_compatible_base_url and "groq.com" in s.openai_compatible_base_url:
            return _key(s.openai_compatible_api_key)
        return None

    # ---------------------------------------------------------------- STT
    def transcribe(self, audio: bytes, content_type: str) -> str:
        provider = self.stt_provider
        s = self.settings
        try:
            if provider == "deepgram":
                res = self._http.post(
                    "https://api.deepgram.com/v1/listen",
                    params={"model": s.deepgram_stt_model, "smart_format": "true", "language": "en"},
                    headers={"Authorization": f"Token {_key(s.deepgram_api_key)}", "Content-Type": content_type},
                    content=audio,
                )
                res.raise_for_status()
                alts = res.json()["results"]["channels"][0]["alternatives"]
                return (alts[0].get("transcript") or "").strip() if alts else ""
            if provider == "groq":
                ext = "webm" if "webm" in content_type else "ogg" if "ogg" in content_type else "mp4" if "mp4" in content_type else "wav"
                res = self._http.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self._groq_key()}"},
                    data={"model": s.groq_stt_model, "language": "en", "response_format": "json"},
                    files={"file": (f"speech.{ext}", audio, content_type)},
                )
                res.raise_for_status()
                return (res.json().get("text") or "").strip()
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            logger.warning("STT %s failed: %s %s", provider, type(exc).__name__, status or "")
            raise VoiceError("Speech recognition failed") from exc
        raise VoiceError("No server speech-to-text provider configured")

    # ---------------------------------------------------------------- TTS
    def synthesize(self, text: str) -> bytes:
        """Return the whole audio clip for ``text`` (MP3, or WAV for Groq)."""
        url, params, headers, body = self._tts_request(text)
        try:
            res = self._http.post(url, params=params, headers=headers, json=body)
            res.raise_for_status()
            return res.content
        except httpx.HTTPError as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            logger.warning("TTS %s failed: %s %s", self.tts_provider, type(exc).__name__, status or "")
            raise VoiceError("Speech synthesis failed") from exc

    # ------------------------------------------------------- streaming TTS
    def _tts_request(self, text: str) -> tuple[str, dict, dict, dict]:
        """URL, params, headers and JSON body for the configured TTS provider."""
        s = self.settings
        text = text[: s.max_tts_chars]
        if self.tts_provider == "deepgram":
            return (
                "https://api.deepgram.com/v1/speak",
                {"model": s.deepgram_tts_voice, "encoding": "mp3"},
                {"Authorization": f"Token {_key(s.deepgram_api_key)}"},
                {"text": text},
            )
        if self.tts_provider == "elevenlabs":
            return (
                f"https://api.elevenlabs.io/v1/text-to-speech/{s.elevenlabs_voice_id}/stream",
                {"output_format": "mp3_44100_128", "optimize_streaming_latency": "3"},
                {"xi-api-key": _key(s.elevenlabs_api_key) or ""},
                {"text": text, "model_id": s.elevenlabs_model, "voice_settings": {"stability": 0.5, "similarity_boost": 0.75}},
            )
        if self.tts_provider == "groq":
            return (
                "https://api.groq.com/openai/v1/audio/speech",
                {},
                {"Authorization": f"Bearer {self._groq_key()}"},
                {"model": s.groq_tts_model, "voice": s.groq_tts_voice, "input": text, "response_format": "wav"},
            )
        raise VoiceError("No server text-to-speech provider configured")

    def open_speech_stream(self, text: str) -> Iterator[bytes]:
        """Start synthesis and return an iterator of MP3 chunks as the provider produces them.

        The upstream request is opened before returning, so provider errors raise
        :class:`VoiceError` here instead of half-way through the HTTP response.
        """
        url, params, headers, body = self._tts_request(text)
        client = self._http
        try:
            response = client.send(client.build_request("POST", url, params=params, headers=headers, json=body), stream=True)
            if response.status_code != 200:
                response.close()
                raise VoiceError(f"Speech synthesis failed ({response.status_code})")
        except httpx.HTTPError as exc:
            logger.warning("TTS stream failed: %s", type(exc).__name__)
            raise VoiceError("Speech synthesis failed") from exc

        def chunks() -> Iterator[bytes]:
            try:
                yield from response.iter_bytes(4096)
            except httpx.HTTPError as exc:
                logger.warning("TTS stream interrupted: %s", type(exc).__name__)
            finally:
                response.close()

        return chunks()


class SpeechJob:
    """One synthesis started in the background. Audio chunks are kept so the same clip can be
    read several times (browsers often request a media URL twice) without paying for it twice."""

    def __init__(self, chunks: Callable[[], Iterator[bytes]], media_type: str) -> None:
        self.media_type = media_type
        self._chunks: list[bytes] = []
        self._done = False
        self.failed = False
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._run, args=(chunks,), daemon=True)
        self._thread.start()

    def _run(self, chunks: Callable[[], Iterator[bytes]]) -> None:
        try:
            for chunk in chunks():
                with self._cond:
                    self._chunks.append(chunk)
                    self._cond.notify_all()
        except Exception as exc:  # noqa: BLE001 - surfaced to readers as an empty/short stream
            logger.warning("TTS job failed: %s", type(exc).__name__)
            self.failed = True
        finally:
            with self._cond:
                self._done = True
                self._cond.notify_all()

    def wait_first_chunk(self, timeout: float) -> bool:
        """True once audio has started (or finished); False if it failed before any audio."""
        with self._cond:
            self._cond.wait_for(lambda: self._chunks or self._done, timeout=timeout)
            return bool(self._chunks)

    def read(self) -> Iterator[bytes]:
        """Yield every chunk from the start, following the synthesis while it is still running."""
        index = 0
        while True:
            with self._cond:
                self._cond.wait_for(lambda: index < len(self._chunks) or self._done, timeout=60)
                if index >= len(self._chunks):
                    return
                chunk = self._chunks[index]
            index += 1
            yield chunk


class SpeechTokenStore:
    """Short-lived tokens so an <audio> element can stream speech with a GET request without
    putting the (health-related) text in the URL. A token can be read several times until it expires."""

    def __init__(self, ttl_seconds: float = 120.0, max_items: int = 200) -> None:
        self.ttl = ttl_seconds
        self.max_items = max_items
        self._items: dict[str, tuple[SpeechJob, float]] = {}
        self._lock = threading.Lock()

    def put(self, job: SpeechJob) -> str:
        token = secrets.token_urlsafe(16)
        now = time.monotonic()
        with self._lock:
            self._items = {k: v for k, v in self._items.items() if v[1] > now}
            while len(self._items) >= self.max_items:
                self._items.pop(next(iter(self._items)))
            self._items[token] = (job, now + self.ttl)
        return token

    def get(self, token: str) -> SpeechJob | None:
        with self._lock:
            item = self._items.get(token)
        if item is None or item[1] < time.monotonic():
            return None
        return item[0]
