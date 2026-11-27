"""The server: the call console page, one WebSocket per call, and the call log.

    voice-desk serve                       # stand-in engines and the rule-based agent: no models, no key
    voice-desk serve --engines local       # Silero VAD, faster-whisper and Piper, from models/
    voice-desk serve --llm anthropic:claude-haiku-5-5

Binary frames from the browser are 512-sample PCM16 frames at 16 kHz; text frames are
JSON control messages. See call.py for the protocol.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .agent import Agent
from .call import CallSession, Engines, Settings
from .desk import Desk
from .history import summary_row, transcript
from .store import Store

WEB = Path(__file__).with_name("web")


def app(make_engines, make_agent, store: Store, settings: Settings | None = None) -> FastAPI:
    api = FastAPI(title="voice-desk")
    api.mount("/static", StaticFiles(directory=WEB), name="static")

    @api.get("/", response_class=HTMLResponse)
    def console() -> str:
        return (WEB / "console.html").read_text(encoding="utf-8")

    @api.get("/favicon.ico")
    def favicon() -> FileResponse:
        return FileResponse(WEB / "favicon.svg", media_type="image/svg+xml")

    @api.get("/api/calls")
    def calls(response: Response, limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)) -> list[dict[str, Any]]:
        """The stored calls, newest first. The total is in the X-Total-Count header."""
        response.headers["X-Total-Count"] = str(store.count())
        return [summary_row(c) for c in store.calls(limit, offset)]

    @api.get("/api/calls/{call_id}")
    def call(call_id: str) -> dict[str, Any]:
        try:
            return store.call(call_id)
        except KeyError:
            raise HTTPException(404, "no such call") from None

    @api.get("/api/calls/{call_id}/transcript")
    def call_transcript(call_id: str) -> dict[str, Any]:
        """The call as a transcript: rows of who said what, what was heard, barge-ins, read-backs and stage timings."""
        try:
            return transcript(store, call_id)
        except KeyError:
            raise HTTPException(404, "no such call") from None

    @api.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        await socket.accept()
        lock = asyncio.Lock()

        async def send(msg: Any) -> None:
            async with lock:
                if isinstance(msg, (bytes, bytearray)):
                    await socket.send_bytes(bytes(msg))
                else:
                    await socket.send_text(json.dumps(msg))

        session = CallSession(uuid.uuid4().hex[:10], make_engines(), make_agent(Desk()), send, store, settings)
        await send({"type": "call", "id": session.id, "engines": session.engines.describe()})
        await session.start()
        try:
            while session.state != "ended":
                message = await socket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    await session.on_audio(message["bytes"])
                elif message.get("text") is not None:
                    await session.on_control(json.loads(message["text"]))
        except WebSocketDisconnect:
            pass
        finally:
            await session.close("caller hung up")

    return api


def default_agent(llm_spec: str | None, first_text_delay: float = 0.0):
    def make(desk: Desk) -> Agent:
        if llm_spec:
            from .llm import make_llm

            return Agent(make_llm(llm_spec), desk)
        from .policy import policy_llm

        return Agent(policy_llm(first_text_delay=first_text_delay), desk)

    return make


def standin_engines():
    from .engines.asr import ScriptedAsr
    from .engines.tts import ToneTts
    from .engines.turn import SilenceTextPolicy
    from .engines.vad import EnergyVad

    return Engines(EnergyVad(), ScriptedAsr(), ToneTts(), SilenceTextPolicy())
