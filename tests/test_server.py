"""The server: the console page, a call over the WebSocket, and the call log."""

from __future__ import annotations

import json
import struct

from fastapi.testclient import TestClient

from voice_desk.server import app, default_agent, standin_engines
from voice_desk.store import Store


def client(tmp_path) -> tuple[TestClient, Store]:
    store = Store(tmp_path / "calls.db")
    return TestClient(app(standin_engines, default_agent(None), store)), store


def test_the_console_is_served(tmp_path):
    c, _ = client(tmp_path)
    page = c.get("/").text
    assert "On air" in page and "client.js" in page
    assert c.get("/static/onair.css").status_code == 200 and c.get("/static/capture-worklet.js").status_code == 200


def test_the_console_serves_its_own_type(tmp_path):
    c, _ = client(tmp_path)
    page = c.get("/").text
    assert "fonts.googleapis.com" not in page and 'href="static/onair.css"' in page  # relative: the replay reuses the page
    font = c.get("/static/fonts/chivo-latin.woff2")
    assert font.status_code == 200 and font.content[:4] == b"wOF2"
    assert c.get("/static/fonts/OFL.txt").status_code == 200


def test_a_typed_call_over_the_websocket(tmp_path):
    c, store = client(tmp_path)
    with c.websocket_connect("/ws") as ws:
        hello = json.loads(ws.receive_text())
        assert hello["type"] == "call" and hello["engines"]["tts"] == "tone"
        seen, audio = [], []

        def pump(until: str, limit: int = 400):
            for _ in range(limit):
                msg = ws.receive()
                if msg.get("bytes"):
                    cid, rate = struct.unpack("<II", msg["bytes"][:8])
                    audio.append((cid, rate, (len(msg["bytes"]) - 8) // 2))
                    continue
                m = json.loads(msg["text"])
                seen.append(m)
                if m["type"] == until:
                    return m
            raise AssertionError(f"no {until}: {[s['type'] for s in seen]}")

        while pump("sentence")["text"] != "How can I help?":  # the greeting is two sentences
            pass
        for cid, _, samples in audio:  # play it all
            ws.send_text(json.dumps({"type": "playing", "chunk": cid}))
            ws.send_text(json.dumps({"type": "played", "chunk": cid, "samples": samples}))
        pump("listening")
        ws.send_text(json.dumps({"type": "typed", "text": "How do returns work?"}))
        final = pump("final")
        assert final["text"] == "How do returns work?" and final["typed"]
        sentence = pump("sentence")
        assert "30 days" in sentence["text"] or "Let me look" in sentence["text"]
        ws.send_text(json.dumps({"type": "hangup"}))
    calls = c.get("/api/calls").json()
    assert calls and calls[0]["how_it_ended"] == "caller hung up"
    detail = c.get(f"/api/calls/{calls[0]['id']}").json()
    assert detail["turns"][0]["caller_text"] == "How do returns work?"
    assert c.get("/api/calls/nope").status_code == 404
