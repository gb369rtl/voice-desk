"""Public mode (PUBLIC_MODE=1): the desk as a visitor reaches it on the shared server.

Calls run over the WebSocket on the stand-in engines (so the suite needs no model files), with the visitor's key sent
to a fake Anthropic API on localhost (tests/fake_anthropic.py), which costs nothing. What is held: the key is never
written anywhere; one call at a time, and a second caller is told the line is busy; a call ends at its time limit;
calls per address are counted; nothing of a call is left on disk; the server's own key is never used; the proxy's
headers are trusted and a WebSocket from another site's page is refused; Anthropic's errors are said plainly.
"""

from __future__ import annotations

import io
import json
import logging
import os
import struct
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from fake_anthropic import Running
from voice_desk import cli, public, replay
from voice_desk.call import TIME_UP, OVER_CAP
from voice_desk.public import Limits, Line, PublicDesk, Redactor, RedactingStream
from voice_desk.server import app, default_agent, standin_engines
from voice_desk.store import Store

ROOT = Path(__file__).resolve().parents[1]
HOST = "desk.example.org"


@pytest.fixture(scope="module")
def fake():
    with Running() as running:
        yield running


def desk_app(limits: Limits = Limits(), **kw) -> tuple[TestClient, PublicDesk]:
    desk = PublicDesk(limits=limits, trusted_proxies="*")
    api = app(standin_engines, default_agent(None), Store(), public=desk, **kw)
    return TestClient(api, base_url=f"https://{HOST}"), desk


def headers(address: str = "203.0.113.7") -> dict[str, str]:
    """What the TLS-ending proxy sends on: the visitor's address and that they came over https."""
    return {"x-forwarded-for": address, "x-forwarded-proto": "https", "origin": f"https://{HOST}", "host": HOST}


class Phone:
    """The browser in a test: it plays every audio chunk at once and says so, and keeps every message."""

    def __init__(self, ws):
        self.ws, self.seen, self.raw = ws, [], []

    def pump(self, until, limit: int = 3000, timeout_s: float = 30.0) -> dict:
        deadline = time.time() + timeout_s
        for _ in range(limit):
            if time.time() > deadline:
                break
            msg = self.ws.receive()
            if msg.get("type") == "websocket.close":
                raise WebSocketDisconnect(msg.get("code", 1000))
            if msg.get("bytes"):
                cid, _ = struct.unpack("<II", msg["bytes"][:8])
                self.ws.send_text(json.dumps({"type": "playing", "chunk": cid}))
                self.ws.send_text(json.dumps({"type": "played", "chunk": cid, "samples": (len(msg["bytes"]) - 8) // 2}))
                continue
            self.raw.append(msg["text"])
            m = json.loads(msg["text"])
            self.seen.append(m)
            if (until(m) if callable(until) else m["type"] == until):
                return m
        raise AssertionError(f"no {until}: {[s['type'] for s in self.seen][-30:]}")

    def say(self, text: str) -> None:
        self.ws.send_text(json.dumps({"type": "typed", "text": text}))

    def sentences(self) -> list[str]:
        return [m["text"] for m in self.seen if m["type"] == "sentence"]


def ring(c: TestClient, hello: dict | None = None, address: str = "203.0.113.7"):
    ws = c.websocket_connect("/ws", headers=headers(address)).__enter__()
    ws.send_text(json.dumps({"type": "hello", **(hello or {})}))
    return ws, Phone(ws)


def hang_up(ws, phone: Phone) -> None:
    try:
        ws.send_text(json.dumps({"type": "hangup"}))
        phone.pump("end")
    except WebSocketDisconnect:
        pass
    ws.__exit__(None, None, None)


# ---- a whole call, on the stand-in -------------------------------------------------------------------------------------
def test_a_stand_in_call_end_to_end():
    c, desk = desk_app()
    ws, phone = ring(c)
    hello = phone.pump("call")
    assert hello["agent"]["standin"] and hello["agent"]["label"] == "rule-based stand-in"
    assert hello["limits"]["max_call_s"] == desk.limits.max_call_s
    phone.pump("listening")  # the greeting played
    phone.say("Where is my order? It's 4471.")
    assert "just to check" in phone.pump("sentence")["text"].lower()
    listening = phone.pump("listening")
    assert "end_of_speech_to_first_audio_sent" in listening["stages"]  # each turn's timings, for the console
    phone.say("Yes.")
    phone.pump(lambda m: m["type"] == "sentence" and "delivered" in m["text"])
    phone.say("Can I talk to a person, please?")
    record = phone.pump("handoff")["record"]
    assert record["reason"] == "The caller asked for a person." and record["confirmed"][0]["value"] == "4471"
    kept = phone.pump("record")  # the visitor's page gets the transcript: the server keeps nothing
    # The transcript is the call log's, and since 2026-12-01 its numbers and names are masked (privacy.py); the live
    # hand-off record above, which the person taking the call acts on, is not.
    assert [r["text"] for r in kept["transcript"]["rows"] if r["who"] == "caller"][0] == "Where is my order? It's [number ending 71]."
    assert kept["transcript"]["summary"]["masked"] and kept["transcript"]["summary"]["claims_checked"]
    assert phone.pump("end")["how"] == "transferred"
    ws.__exit__(None, None, None)
    assert c.get("/api/calls").status_code == 404 and "not kept" in c.get("/api/calls").json()["detail"]
    assert c.get("/healthz").json()["public"] is True and c.get("/api/line").json() == {"busy": False, "wait_s": 0, "max_call_s": 180.0}


def test_the_page_says_it_is_live_and_shows_the_limits():
    c, _ = desk_app()
    page = c.get("/").text
    assert 'data-mode="public"' in page and 'class="live-band"' in page and "replay-band" not in page
    assert "3 minutes" in page and "nothing you say or type is kept" in page.lower()
    config = c.get("/api/config").json()
    assert config["public"]["limits"]["max_call_s"] == 180 and config["public"]["limits"]["calls_per_hour"] == 10
    assert [m["id"] for m in config["public"]["models"]] == ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]
    assert config["agent"]["standin"] and config["public"]["limits"]["cap_usd"] == 0.5
    csp = c.get("/").headers["content-security-policy"]
    assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "<script src=\"http" not in page  # no third-party script


# ---- the line --------------------------------------------------------------------------------------------------------
def test_a_second_caller_hears_the_line_is_busy():
    c, desk = desk_app()
    ws1, phone1 = ring(c, address="203.0.113.1")
    phone1.pump("call")
    ws2, phone2 = ring(c, address="203.0.113.2")
    busy = phone2.pump("refused")
    assert busy["why"] == "busy" and 0 < busy["wait_s"] <= desk.limits.max_call_s + 10 and "busy" in busy["message"]
    ws2.__exit__(None, None, None)
    assert c.get("/api/line").json()["busy"] is True
    hang_up(ws1, phone1)
    ws3, phone3 = ring(c, address="203.0.113.2")
    assert phone3.pump("call")["type"] == "call"
    hang_up(ws3, phone3)


def test_a_call_ends_cleanly_at_its_time_limit():
    c, _ = desk_app(Limits(max_call_s=2.0))
    ws, phone = ring(c)
    phone.pump("call")
    phone.pump("listening")
    phone.pump(lambda m: m["type"] == "sentence" and m["text"] in TIME_UP)
    assert phone.pump("end")["how"] == "time limit"
    ws.__exit__(None, None, None)
    assert c.get("/api/line").json()["busy"] is False


def test_calls_from_one_address_are_counted():
    c, _ = desk_app(Limits(calls_per_hour=2))
    for _ in range(2):
        ws, phone = ring(c, address="198.51.100.9")
        phone.pump("call")
        hang_up(ws, phone)
    ws, phone = ring(c, address="198.51.100.9")
    refused = phone.pump("refused")
    assert refused["why"] == "limit" and "2 calls in the last hour" in refused["message"]
    ws.__exit__(None, None, None)
    ws, phone = ring(c, address="198.51.100.10")  # another address
    phone.pump("call")
    hang_up(ws, phone)


def test_line_state_and_release():
    clock = [1000.0]
    line = Line(Limits(max_call_s=180, calls_per_hour=3), clock=lambda: clock[0])
    token, refusal = line.take("a")
    assert token and refusal is None
    clock[0] += 60
    _, busy = line.take("b")
    assert busy.why == "busy" and busy.wait_s == 130  # 180 s + 10 s of grace, 60 s gone
    line.release(token, "a", uncount=True)  # the key was refused: it does not count
    assert len(line.made["a"]) == 0 and line.state()["busy"] is False


# ---- the visitor's key -----------------------------------------------------------------------------------------------
def test_the_visitors_key_is_never_written_anywhere(fake, tmp_path, monkeypatch, capfd, caplog):
    monkeypatch.setenv("VOICE_DESK_ANTHROPIC_URL", fake.url)
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.DEBUG)
    key = f"sk-ant-test-{uuid.uuid4().hex}"
    c, _ = desk_app()
    answers = [c.get(p) for p in ("/", "/api/config", "/healthz", "/api/line")]
    checked = c.post("/api/key", headers={"x-anthropic-key": key, **headers()}, json={"model": "claude-haiku-5-5"})
    assert checked.json() == {"ok": True, "problem": "", "models": ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]}
    ws, phone = ring(c, {"key": key, "model": "claude-haiku-5-5", "cap_usd": 0.5})
    hello = phone.pump("call")
    assert hello["agent"] == {"standin": False, "label": "Claude Haiku 5.5", "model": "claude-haiku-5-5", "cap_usd": 0.5}
    phone.pump("listening")
    phone.say("Where is my order? It's 4471.")
    assert "just to check" in phone.pump("sentence")["text"].lower()
    phone.pump("listening")
    phone.say("Yes, that's right.")
    phone.pump(lambda m: m["type"] == "sentence" and "delivered" in m["text"])
    spend = [m for m in phone.seen if m["type"] == "spend"][-1]  # after each model request: tokens and dollars on their key
    assert spend["requests"] >= 1 and spend["usd"] > 0 and spend["cap_usd"] == 0.5
    hang_up(ws, phone)
    answers += [checked, c.get("/healthz")]
    replay.build(tmp_path / "_site", replay.DATA if replay.DATA.is_absolute() else ROOT / replay.DATA,
                 ROOT / replay.RESULTS)

    assert key in fake.fake.keys_seen  # it went to Anthropic (here, the fake), and that is all
    out, err = capfd.readouterr()
    written = {"stdout": out, "stderr": err, "log": caplog.text, "messages": "\n".join(phone.raw),
               "responses": "\n".join(a.text + json.dumps(dict(a.headers)) for a in answers)}
    for name, text in written.items():
        assert key not in text and key[12:] not in text, name
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert key.encode() not in path.read_bytes(), path


def test_a_visitor_sees_claims_blocked_and_names_masked_in_their_call_log(fake, monkeypatch):
    """Both on the stand-in (its one slip on purpose) and with the visitor's key (the fake model claims a booking no
    tool made): the claim is not spoken, the page is told, and the transcript it gets counts it, with names masked."""
    monkeypatch.setenv("VOICE_DESK_ANTHROPIC_URL", fake.url)
    for hello, ask, claim in (({}, "Can you move my booking to Friday?", "Done, I've moved your booking to the new time."),
                              ({"key": f"sk-ant-test-{uuid.uuid4().hex}", "model": "claude-haiku-5-5"},
                               "Please book me in for Friday at 2, my name is Ann Lee.",
                               "All done, you're booked in for Friday at 2 pm.")):
        c, _ = desk_app()
        ws, phone = ring(c, hello)
        phone.pump("listening")
        phone.say(ask)
        blocked = phone.pump("claim_blocked")
        assert blocked["said"] == claim and claim not in phone.sentences()
        phone.pump("listening")
        hang_up(ws, phone)
        kept = next(m for m in phone.seen if m["type"] == "record")["transcript"]
        assert kept["summary"]["claims_blocked"] == 1 and kept["summary"]["masked"]
        assert "Ann Lee" not in json.dumps(kept)


def test_a_key_is_checked_before_the_call_and_its_problems_said_plainly(fake, monkeypatch):
    monkeypatch.setenv("VOICE_DESK_ANTHROPIC_URL", fake.url)
    c, desk = desk_app()
    ws, phone = ring(c, {"key": "sk-ant-test-invalid-0123456789", "model": "claude-haiku-5-5"})
    refused = phone.pump("refused")
    assert refused["why"] == "key" and "not valid (401)" in refused["message"]
    ws.__exit__(None, None, None)
    assert c.get("/api/line").json()["busy"] is False and not desk.line.made.get("203.0.113.7")  # a refused key uses no call
    ws, phone = ring(c, {"key": "not-a-key"})
    assert "start with" in phone.pump("refused")["message"]
    ws.__exit__(None, None, None)
    ws, phone = ring(c, {"key": "sk-ant-test-nohaiku-0123456789", "model": "claude-haiku-5-5"})
    assert "does not list Claude Haiku 5.5" in phone.pump("refused")["message"]
    ws.__exit__(None, None, None)
    for kind, said in (("nocredit", "no credit left"), ("ratelimit", "rate-limiting this key (429)"), ("overloaded", "overloaded right now (529)")):
        ws, phone = ring(c, {"key": f"sk-ant-test-{kind}-0123456789", "model": "claude-haiku-5-5"})
        phone.pump("call")
        phone.pump("listening")
        phone.say("Where is my order? It's 4471.")
        assert said in phone.pump("agent_error")["message"], kind
        hang_up(ws, phone)


def test_a_call_stops_at_its_spending_cap(fake, monkeypatch):
    monkeypatch.setenv("VOICE_DESK_ANTHROPIC_URL", fake.url)
    c, _ = desk_app()
    ws, phone = ring(c, {"key": "sk-ant-test-pricey-0123456789", "model": "claude-haiku-5-5", "cap_usd": 0.01})
    assert phone.pump("call")["agent"]["cap_usd"] == 0.01
    phone.pump("listening")
    phone.say("How do returns work?")
    spend = phone.pump("spend")
    assert spend["exceeded"] and spend["usd"] >= 0.01
    phone.pump(lambda m: m["type"] == "sentence" and m["text"] in OVER_CAP)
    assert phone.pump("end")["how"] == "spending cap reached"
    ws.__exit__(None, None, None)


def test_nothing_a_visitor_sends_moves_the_desks_requests(fake, monkeypatch):
    """No server-side fetch of an address a visitor names: the model must be one of three, and anything else in the
    hello (a base URL, the metadata service's address) is ignored. Requests go to the one address the operator set."""
    monkeypatch.setenv("VOICE_DESK_ANTHROPIC_URL", fake.url)
    c, _ = desk_app()
    before = len(fake.fake.requests)
    ws, phone = ring(c, {"key": "sk-ant-test-0123456789abcdef", "model": "http://169.254.169.254/latest/meta-data/",
                         "base_url": "http://169.254.169.254", "url": "http://10.0.0.1"})
    assert phone.pump("call")["agent"]["model"] == "claude-haiku-5-5"  # not a model we offer: the default
    phone.pump("listening")
    phone.say("How do returns work?")
    phone.pump("listening")
    hang_up(ws, phone)
    assert {r["model"] for r in fake.fake.requests[before:]} == {"claude-haiku-5-5"}
    assert public.anthropic_url() == fake.url


def test_the_servers_own_key_is_never_used(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-server-0123456789")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9/")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-openai")
    monkeypatch.setenv("VOICE_DESK_LLM", "anthropic:claude-opus-5-5")
    monkeypatch.setenv("VOICE_DESK_TRUSTED_PROXIES", "*")  # the test client stands in for the proxy
    api, config = cli.build(cli.parser().parse_args(["serve", "--public", "--engines", "standin"]))
    assert "ANTHROPIC_API_KEY" not in os.environ and "ANTHROPIC_BASE_URL" not in os.environ and "OPENAI_API_KEY" not in os.environ
    assert config["agent"]["standin"] and config["public"]
    c = TestClient(api, base_url=f"https://{HOST}")
    ws, phone = ring(c)
    assert phone.pump("call")["agent"]["standin"]
    hang_up(ws, phone)


# ---- the proxy, the logs and the disk ---------------------------------------------------------------------------------
def test_websockets_through_a_tls_ending_proxy_and_only_from_the_desks_own_page():
    c, _ = desk_app()
    ws, phone = ring(c)  # wss at the proxy: X-Forwarded-Proto https, and the page's own origin
    phone.pump("call")
    hang_up(ws, phone)
    for origin in ("https://elsewhere.example", f"http://{HOST}"):  # another site's page, or the plain-http origin
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("/ws", headers={**headers(), "origin": origin}) as ws:
                ws.receive()
    plain = {**headers(), "x-forwarded-proto": "http", "origin": f"http://{HOST}"}  # a proxy that does not end TLS
    with c.websocket_connect("/ws", headers=plain) as ws:
        ws.send_text(json.dumps({"type": "hello"}))
        assert json.loads(ws.receive_text())["type"] == "call"
        ws.send_text(json.dumps({"type": "hangup"}))


def test_access_lines_hold_no_headers_or_query_strings(capfd):
    c, _ = desk_app()
    key = "sk-ant-test-logline-0123456789"
    c.get("/healthz?key=" + key, headers={"x-anthropic-key": key, "user-agent": "secret-agent/1.0", **headers()})
    out, err = capfd.readouterr()
    assert "GET /healthz 200" in out
    assert key not in out + err and "secret-agent" not in out + err and "203.0.113.7" not in out + err and "?" not in out


def test_nothing_of_a_call_is_left_on_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("VOICE_DESK_DB", str(tmp_path / "data" / "calls.db"))
    monkeypatch.setenv("VOICE_DESK_TRUSTED_PROXIES", "*")
    api, _ = cli.build(cli.parser().parse_args(["serve", "--public", "--engines", "standin"]))
    c = TestClient(api, base_url=f"https://{HOST}")
    ws, phone = ring(c)
    phone.pump("call")
    phone.pump("listening")
    phone.say("My order is 9137, the zebra orchid.")
    phone.pump("listening")
    hang_up(ws, phone)
    left = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert left == [] or not any(b"zebra" in p.read_bytes() for p in left), left
    assert not (tmp_path / "data" / "calls.db").exists()


def test_the_redactor_masks_keys_in_anything_logged():
    redact = Redactor()
    redact.add("sk-ant-api03-livekey")
    assert redact("sent sk-ant-api03-livekey to x") == "sent sk-ant-[redacted] to x"
    assert "sk-ant-zzzzzzzz" not in redact("Traceback: key=sk-ant-zzzzzzzz-aaaa")
    buffer = io.StringIO()
    RedactingStream(buffer, redact).write("x-api-key: sk-ant-api03-livekey\n")
    assert "livekey" not in buffer.getvalue()


def test_audio_faster_than_real_time_is_dropped():
    pacer = public.Pacer(slack_s=2.0, clock=lambda: 100.0)  # no time passes
    allowed = sum(pacer.allow(512) for _ in range(200))  # 200 frames: 6.4 s of audio at once
    assert allowed == int(2.0 * 16000 / 512)  # only the 2 s of slack


def test_the_estimate_is_the_measured_use_at_each_models_price():
    haiku, opus = public.estimate_usd("claude-haiku-5-5"), public.estimate_usd("claude-opus-5-5")
    assert 0.00005 < haiku["per_request"] < 0.0001 and 0.0015 < opus["per_request"] < 0.0025  # the ledger's means
    assert haiku["full_call"] == pytest.approx(haiku["per_request"] * public.REQUESTS_FULL_CALL)
    assert public.parse_cap("9") == 2.0 and public.parse_cap("nan") == 0.5 and public.parse_cap(None) == 0.5



MODELS = ROOT / "models"
speech_models = pytest.mark.skipif(not (MODELS / "silero_vad.onnx").exists() or not (MODELS / "en_GB-alan-medium.onnx").exists()
                                   or __import__("importlib").util.find_spec("faster_whisper") is None,
                                   reason="the speech extra and its models are not here (uv sync --extra speech; voice-desk models fetch)")


@speech_models
def test_a_scripted_caller_rings_the_public_desk_over_a_real_socket(monkeypatch):
    """`voice-desk dial`, the way a visitor reaches the desk: a real uvicorn server in public mode on the real speech
    engines, a real WebSocket, the caller's voice a second Piper voice. The read-back is answered, the order looked
    up, the returns question answered, and asking for a person hands the call off."""
    import asyncio
    import socket
    import threading

    import uvicorn

    from voice_desk import dial
    from voice_desk.harness import PiperVoice

    monkeypatch.setenv("VOICE_DESK_TRUSTED_PROXIES", "127.0.0.1")
    api, _ = cli.build(cli.parser().parse_args(["serve", "--public", "--engines", "local", "--models", str(MODELS)]))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=port, log_level="warning", proxy_headers=False))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        while not server.started:
            time.sleep(0.05)
        result = asyncio.run(dial.call(f"ws://127.0.0.1:{port}/ws", PiperVoice(MODELS / "en_GB-alan-medium.onnx"),
                                       origin=f"http://127.0.0.1:{port}"))
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    said = " ".join(result["said_by_agent"]).lower()
    assert "just to check" in said and "four four seven one is delivered" in said and "30 days" in said
    assert result["ended"] == "transferred" and len(result["first_audio_ms"]) == 4  # read-back, answer, returns, hand-off
    assert all(0 < ms < 5000 for ms in result["first_audio_ms"]) and len(result["server_stages"]) >= 3
