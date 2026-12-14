"""Live (streaming) speech-to-text: relays the browser's audio to Deepgram over a websocket while
the caller is still talking, so the transcript is ready ~0.2 s after they stop instead of ~1.5 s
for upload + batch transcription. The Deepgram key stays on the server.

Browser protocol (on /api/voice/live):
  -> binary frames: audio chunks from MediaRecorder (webm/ogg opus)
  -> text '{"type":"Finalize"}' when the caller stopped talking; '{"type":"CloseStream"}' to end
  <- {"type":"ready"} once connected to Deepgram
  <- {"type":"transcript","text":..., "is_final":bool, "speech_final":bool, "from_finalize":bool}
  <- {"type":"error","detail":...}
"""

from __future__ import annotations

import asyncio
import json
from urllib.parse import urlencode

from fastapi import WebSocket, WebSocketDisconnect
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from app.config.settings import Settings
from app.utils.logging_config import get_logger

logger = get_logger(__name__)

DEEPGRAM_LIVE_URL = "wss://api.deepgram.com/v1/listen"
_CONTROL_TYPES = {"Finalize", "CloseStream", "KeepAlive"}
MAX_SESSION_SECONDS = 120


async def relay_live_transcription(ws: WebSocket, settings: Settings) -> None:
    key = settings.deepgram_api_key.get_secret_value() if settings.deepgram_api_key else ""
    await ws.accept()
    if settings.stt_provider != "deepgram" or not key:
        await ws.send_json({"type": "error", "detail": "Live transcription needs STT_PROVIDER=deepgram"})
        await ws.close(code=1011)
        return

    params = urlencode(
        {
            "model": settings.deepgram_stt_model,
            "language": "en",
            "smart_format": "true",
            "punctuate": "true",
            "interim_results": "true",
            "endpointing": "300",
        }
    )
    try:
        async with connect(
            f"{DEEPGRAM_LIVE_URL}?{params}",
            additional_headers={"Authorization": f"Token {key}"},
            open_timeout=settings.voice_timeout_seconds,
            max_size=2**20,
        ) as dg:
            await ws.send_json({"type": "ready"})

            async def browser_to_deepgram() -> None:
                while True:
                    message = await ws.receive()
                    if message["type"] == "websocket.disconnect":
                        return
                    if message.get("bytes"):
                        await dg.send(message["bytes"])
                    elif message.get("text"):
                        try:
                            control = json.loads(message["text"])
                        except ValueError:
                            continue
                        if control.get("type") in _CONTROL_TYPES:
                            await dg.send(json.dumps({"type": control["type"]}))
                            if control["type"] == "CloseStream":
                                return

            async def deepgram_to_browser() -> None:
                async for raw in dg:
                    try:
                        data = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    if data.get("type") != "Results":
                        continue
                    alternatives = data.get("channel", {}).get("alternatives") or [{}]
                    await ws.send_json(
                        {
                            "type": "transcript",
                            "text": (alternatives[0].get("transcript") or "").strip(),
                            "is_final": bool(data.get("is_final")),
                            "speech_final": bool(data.get("speech_final")),
                            "from_finalize": bool(data.get("from_finalize")),
                        }
                    )

            tasks = [asyncio.create_task(browser_to_deepgram()), asyncio.create_task(deepgram_to_browser())]
            # Browser closing (or 120 s) ends the session; give Deepgram a moment to flush last results.
            done, pending = await asyncio.wait(tasks, timeout=MAX_SESSION_SECONDS, return_when=asyncio.FIRST_COMPLETED)
            if tasks[0] in done and tasks[1] in pending:
                await asyncio.wait([tasks[1]], timeout=2)
            for task in tasks:
                task.cancel()
    except (OSError, WebSocketException, asyncio.TimeoutError) as exc:
        logger.warning("Live STT failed: %s", type(exc).__name__)
        try:
            await ws.send_json({"type": "error", "detail": "Live transcription unavailable"})
        except (RuntimeError, WebSocketDisconnect):
            pass
    except WebSocketDisconnect:
        pass
    finally:
        try:
            await ws.close()
        except RuntimeError:
            pass
