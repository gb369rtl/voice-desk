"""The server: the call console page, one WebSocket per call, the call log, and what it is running.

    voice-desk serve                       # the speech models if they are here, stand-ins if not; no key needed
    voice-desk serve --engines standin     # loudness, typed text and a tone, whatever is installed
    voice-desk serve --llm anthropic:claude-haiku-5-5

Routes: / (the console), /ws (a call), /api/calls, /api/calls/{id}, /api/calls/{id}/transcript,
/api/calls/{id}/handoff (the record a person taking the call gets), /api/config (the engines and agent in
use, and why), /healthz.

Binary frames from the browser are 512-sample PCM16 frames at 16 kHz; text frames are
JSON control messages. See call.py for the protocol.

In public mode (public.py) the call log is not served, since nothing is kept; /api/line says whether
the line is busy, /api/key checks a visitor's key, and a call starts only after the page's first
message, {"type": "hello"}, with the visitor's key, model and cap if they brought one. Every
response carries a Content-Security-Policy; in public mode an access line (method, path, status,
time: no headers, no query string, no address) is printed for each request.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .agent import Agent
from .call import CallSession, Engines, Settings
from .desk import Desk
from .history import engine_labels, is_standin, summary_row, transcript
from .store import Store

WEB = Path(__file__).with_name("web")
# No third-party anything: scripts, styles, fonts and the WebSocket are the desk's own. The microphone is for this page.
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'self'; "
       "media-src 'self'; worker-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
SECURITY_HEADERS = [(b"content-security-policy", CSP.encode()), (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"), (b"permissions-policy", b"microphone=(self), camera=(), geolocation=()")]


class SecurityHeaders:
    """Adds the Content-Security-Policy and its companions to every HTTP response (pure ASGI, so WebSockets pass)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def with_headers(message):
            if message["type"] == "http.response.start":
                names = {k.lower() for k, _ in message.get("headers", [])}
                message["headers"] = list(message.get("headers", [])) + [h for h in SECURITY_HEADERS if h[0] not in names]
            await send(message)

        await self.app(scope, receive, with_headers)


class AccessLog:
    """One line per request: method, path, status and time. No headers, no query string and no address, so neither a key
    nor anything a visitor typed can reach the log through it."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        started, status = time.perf_counter(), [None]

        async def noting(message):
            if message["type"] == "http.response.start":
                status[0] = message["status"]
            elif message["type"] == "websocket.accept":
                status[0] = 101
            elif message["type"] == "websocket.close" and status[0] is None:
                status[0] = 403
            await send(message)

        try:
            await self.app(scope, receive, noting)
        finally:
            method = scope.get("method", "WS") if scope["type"] == "http" else "WS"
            print(f"{method} {scope.get('path', '')} {status[0] or 500} {(time.perf_counter() - started) * 1000:.0f} ms", flush=True)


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


def app(make_engines, make_agent, store: Store, settings: Settings | None = None, config: dict[str, Any] | None = None,
        public=None, desk: Desk | None = None) -> FastAPI:
    """The desk's server. `public` (a public.PublicDesk) turns on public mode: see public.py.

    Every call to a console on one machine shares one back end (`desk`), so a booking made on one call is there on the
    next, and a caller who rings back to book it again finds it booked rather than booking it twice. In public mode each
    call has a desk of its own, dropped with the call, since nothing a visitor gives is kept."""
    shared = desk if desk is not None else Desk()
    api = FastAPI(title="voice-desk", docs_url=None if public else "/docs", redoc_url=None,
                  openapi_url=None if public else "/openapi.json")
    api.add_middleware(SecurityHeaders)
    if public is not None:
        from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

        api.add_middleware(AccessLog)
        api.add_middleware(ProxyHeadersMiddleware, trusted_hosts=public.trusted_proxies)  # outermost: the proxy's word first
    api.mount("/static", StaticFiles(directory=WEB), name="static")
    config = dict(config or describe_setup(make_engines, make_agent))
    if public is not None:
        config["public"] = public.describe()
        if not config["engines"]["standin"]:  # where the files are is the operator's business, not the visitor's
            config["engines"] = {**config["engines"], "reason": "Real speech models, on the server's CPU."}
        config["agent"] = {"spec": None, "standin": True, "label": "rule-based stand-in", "effort": None,
                           "reason": "Public mode: no key of the server's is used. With no key the rule-based stand-in "
                                     "answers; with your own Anthropic key, the Claude model you choose."}
    page = (WEB / "console.html").read_text(encoding="utf-8")
    if public is not None:
        page = live_page(page, public)

    @api.get("/", response_class=HTMLResponse)
    def console() -> str:
        return page if public is not None else (WEB / "console.html").read_text(encoding="utf-8")

    @api.get("/favicon.ico")
    def favicon() -> FileResponse:
        return FileResponse(WEB / "favicon.svg", media_type="image/svg+xml")

    @api.get("/api/config")
    def setup() -> dict[str, Any]:
        """Which speech engines and which agent this server runs, and why. Never a key."""
        return config

    @api.get("/healthz")
    def healthz() -> dict[str, Any]:
        if public is not None:
            return {"status": "ok", "version": config.get("version"), "public": True, "engines": config["engines"]["mode"],
                    "standin_engines": config["engines"]["standin"], "line": "busy" if public.line.state()["busy"] else "free"}
        return {"status": "ok", "version": config.get("version"), "engines": config["engines"]["mode"],
                "standin_engines": config["engines"]["standin"], "agent": config["agent"]["label"],
                "standin_agent": config["agent"]["standin"], "calls_stored": store.count()}

    if public is not None:
        add_public_routes(api, public, make_engines)
        return api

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
        send = sender(socket)
        if settings is not None and settings.retention_days:
            store.purge(settings.retention_days)  # calls past their days go as new ones come in
        agent = make_agent(shared)
        session = CallSession(uuid.uuid4().hex[:10], make_engines(), agent, send, store, settings)
        await send({"type": "call", "id": session.id, "engines": session.engines.describe(), "agent": agent_card(agent)})
        await session.start()
        try:
            await take_calls(socket, session)
        except WebSocketDisconnect:
            pass
        finally:
            await session.close("caller hung up")

    return api


def sender(socket: WebSocket):
    lock = asyncio.Lock()

    async def send(msg: Any) -> None:
        async with lock:
            if isinstance(msg, (bytes, bytearray)):
                await socket.send_bytes(bytes(msg))
            else:
                await socket.send_text(json.dumps(msg))

    return send


def agent_card(agent: Agent) -> dict[str, Any]:
    spec = getattr(agent.llm, "spec", None)
    standin = spec in (None, "scripted:desk-policy")
    return {"standin": standin, "label": "rule-based stand-in" if standin else spec}


async def take_calls(socket: WebSocket, session: CallSession, limits=None, pacer=None) -> None:
    """Pass the caller's audio and messages to the call until it ends. With public limits: messages too big are
    dropped, audio faster than real time is dropped, typed text is cut to length, and the call has a hard deadline."""
    deadline = time.perf_counter() + (limits.max_call_s + 30 if limits else 10**9)
    while session.state != "ended":
        left = deadline - time.perf_counter()
        if left <= 0:
            await session.close(session.closing or "time limit")
            return
        try:
            message = await asyncio.wait_for(socket.receive(), timeout=min(left, 1.0))
        except TimeoutError:
            continue  # nothing from the caller this second: see whether the call has ended
        if message.get("type") == "websocket.disconnect":
            return
        data, text = message.get("bytes"), message.get("text")
        if limits is not None and len(data or text or "") > limits.max_message_bytes:
            continue
        if data is not None:
            if pacer is None or pacer.allow(len(data) // 2):
                await session.on_audio(data)
        elif text is not None:
            try:
                msg = json.loads(text)
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            if limits is not None and msg.get("type") == "typed":
                msg["text"] = str(msg.get("text", ""))[: limits.max_typed_chars]
            await session.on_control(msg)


def live_page(page: str, public) -> str:
    """The console as the public desk serves it: marked public for client.js, with a band saying it is live."""
    from .public import RECORDED_URL, minutes

    limits = public.limits
    band = (f'<p class="live-band" role="note"><b>Live</b>: the desk is running now, on a small shared server. One caller at '
            f'a time; a call ends after {minutes(limits.max_call_s).replace(" min", " minutes")}; nothing you say or type is '
            f'kept after the call. <span id="live-agent">With no key, the rule-based stand-in answers: fixed rules, no '
            f'language model.</span> <a href="{RECORDED_URL}">Recorded runs</a></p>')
    for old, new in (('<html lang="en">', '<html lang="en" data-mode="public">'), ("<body>", f"<body>\n{band}")):
        if page.count(old) != 1:
            raise ValueError(f"console.html has changed: {old!r} is not there once")
        page = page.replace(old, new)
    return page


def add_public_routes(api: FastAPI, public, make_engines) -> None:
    from . import public as pub

    @api.api_route("/api/calls{rest:path}", methods=["GET"])
    def no_call_log(rest: str = "") -> JSONResponse:
        return JSONResponse({"detail": "Calls are not kept on this desk: a call's record is deleted when it ends, and only "
                                       "the caller's own page holds it until it is closed."}, status_code=404)

    @api.get("/api/line")
    def line() -> dict[str, Any]:
        return public.line.state()

    @api.post("/api/key")
    async def key(request: Request, x_anthropic_key: str = Header(default="")) -> JSONResponse:
        """Check a visitor's key with Anthropic (GET /v1/models, free). The key comes in a header, never a URL."""
        address = request.client.host if request.client else "unknown"
        refused = public.line.check_allowed(address)
        if refused is not None:
            return JSONResponse({"ok": False, "problem": refused.message, "models": []}, status_code=429)
        try:
            body = await request.json()
        except ValueError:
            body = {}
        model = body.get("model") if isinstance(body, dict) and body.get("model") in pub.MODELS else None
        pub.REDACT.add(x_anthropic_key)
        try:
            return JSONResponse((await pub.check_key(x_anthropic_key.strip(), model)).as_dict())
        finally:
            pub.REDACT.forget(x_anthropic_key)

    @api.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        await public_call(socket, public, make_engines)


async def public_call(socket: WebSocket, public, make_engines) -> None:
    """One visitor's call: their page's hello, the line, their key checked, the call, and nothing kept after it."""
    from . import public as pub
    from .policy import policy_llm

    host = socket.headers.get("host", "")
    if not public.origin_allowed(socket.headers.get("origin"), socket.url.scheme, host):
        await socket.close(code=1008)  # before accepting: another site's page may not use the desk
        return
    await socket.accept()
    send = sender(socket)
    limits = public.limits
    try:
        first = await asyncio.wait_for(socket.receive(), timeout=limits.hello_timeout_s)
        hello = json.loads(first.get("text") or "null")
    except (TimeoutError, ValueError, WebSocketDisconnect):
        hello = None
    if not isinstance(hello, dict) or hello.get("type") != "hello":
        await _refuse(socket, send, "hello", "The page did not say who should answer. Reload it and start the call again.")
        return
    address = socket.client.host if socket.client else "unknown"
    key = str(hello.get("key") or "").strip() or None
    model = hello.get("model") if hello.get("model") in pub.MODELS else pub.DEFAULT_MODEL
    cap = pub.parse_cap(hello.get("cap_usd"), limits)
    if key is not None:
        pub.REDACT.add(key)
        refused = public.line.check_allowed(address)
        if refused is not None:
            pub.REDACT.forget(key)
            await _refuse(socket, send, refused.why, refused.message, refused.wait_s)
            return
    token, refused = public.line.take(address)
    if refused is not None:
        pub.REDACT.forget(key)
        await _refuse(socket, send, refused.why, refused.message, refused.wait_s)
        return
    started, store, session = False, None, None
    try:
        if key is not None:
            check = await pub.check_key(key, model)
            if not check.ok:
                await _refuse(socket, send, "key", check.problem)
                return
            agent = pub.visitor_agent(key, model, cap, Desk())
            card = {"standin": False, "label": pub.MODELS[model], "model": model, "cap_usd": cap}
        else:
            agent = Agent(policy_llm(), Desk())
            card = {"standin": True, "label": "rule-based stand-in"}
        store = Store()  # in memory, for this call only

        async def give_back(s: CallSession) -> None:  # the caller's page gets the record; the server keeps none
            await send({"type": "record", "transcript": transcript(s.store, s.id),
                        "summary": summary_row(s.store.calls(limit=1)[0])})

        session = CallSession(uuid.uuid4().hex[:10], make_engines(), agent, send, store, public.call_settings(),
                              source="console", on_end=give_back)
        await send({"type": "call", "id": session.id, "engines": session.engines.describe(), "agent": card,
                    "limits": {"max_call_s": limits.max_call_s, "max_typed_chars": limits.max_typed_chars}})
        started = True
        await session.start()
        await take_calls(socket, session, limits, pub.Pacer(limits.audio_slack_s))
    except WebSocketDisconnect:
        pass
    finally:
        if session is not None:
            await session.close("caller hung up")
            session.agent = None
        public.line.release(token, address, uncount=not started)
        pub.REDACT.forget(key)
        if store is not None:
            store.db.close()
        key = agent = session = store = None  # noqa: F841 - the key goes with them
        try:
            await socket.close()
        except Exception:
            pass


async def _refuse(socket: WebSocket, send, why: str, message: str, wait_s: int = 0) -> None:
    try:
        await send({"type": "refused", "why": why, "wait_s": wait_s, "message": message})
        await socket.close()
    except Exception:
        pass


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
