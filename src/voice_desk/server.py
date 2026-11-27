"""The server: the call console page, one WebSocket per call, the call log, and what it is running.

    voice-desk serve                       # the speech models if they are here, stand-ins if not; no key needed
    voice-desk serve --engines standin     # loudness, typed text and a tone, whatever is installed
    voice-desk serve --llm anthropic:claude-haiku-5-5

Routes: / (the console), /ws (a call), /api/calls, /api/calls/{id}, /api/calls/{id}/transcript,
/api/calls/{id}/handoff (the record a person taking the call gets), /api/config (the engines and agent in
use, and why), /healthz.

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
from .history import engine_labels, is_standin, summary_row, transcript
from .store import Store

WEB = Path(__file__).with_name("web")


def describe_setup(make_engines, make_agent) -> dict[str, Any]:
    """What /api/config says when the caller of app() did not say it: the names, without the reasons."""
    engines = make_engines().describe()
    spec = getattr(make_agent(Desk()).llm, "spec", None)
    standin_agent = spec in (None, "scripted:desk-policy")
    return {"version": None,
            "engines": {"mode": "standin" if is_standin(engines) else "local", "standin": is_standin(engines), "reason": "",
                        "stages": engine_labels(engines)},
            "agent": {"spec": None if standin_agent else spec, "standin": standin_agent,
                      "label": "rule-based stand-in" if standin_agent else spec, "reason": ""},
            "notes": []}


def app(make_engines, make_agent, store: Store, settings: Settings | None = None, config: dict[str, Any] | None = None) -> FastAPI:
    api = FastAPI(title="voice-desk")
    api.mount("/static", StaticFiles(directory=WEB), name="static")
    config = config or describe_setup(make_engines, make_agent)

    @api.get("/", response_class=HTMLResponse)
    def console() -> str:
        return (WEB / "console.html").read_text(encoding="utf-8")

    @api.get("/favicon.ico")
    def favicon() -> FileResponse:
        return FileResponse(WEB / "favicon.svg", media_type="image/svg+xml")

    @api.get("/api/config")
    def setup() -> dict[str, Any]:
        """Which speech engines and which agent this server runs, and why. Never a key."""
        return config

    @api.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "version": config.get("version"), "engines": config["engines"]["mode"],
                "standin_engines": config["engines"]["standin"], "agent": config["agent"]["label"],
                "standin_agent": config["agent"]["standin"], "calls_stored": store.count()}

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

    @api.get("/api/calls/{call_id}/handoff")
    def call_handoff(call_id: str) -> dict[str, Any]:
        """What the person taking a handed-off call gets: why, who, what was asked and confirmed, what was done."""
        try:
            record = transcript(store, call_id)["summary"]["handoff"]
        except KeyError:
            raise HTTPException(404, "no such call") from None
        if record is None:
            raise HTTPException(404, "this call was not handed off")
        return record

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
    """The agent factory for a model spec, or the rule-based stand-in for None. runtime.choose_agent adds the key checks."""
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
