"""The caller is told they are talking to an AI, and hears it in full even if they cut the greeting short.

71% of consumers say it is very or extremely important to know when they are talking to an AI
(Five9, 2026-06), and California AB 1609 requires a spoken disclosure on a phone line from 2027-01-01.
"""

from __future__ import annotations

import json
import struct

from fastapi.testclient import TestClient

from voice_desk.call import GREETING
from voice_desk.server import app, default_agent, standin_engines
from voice_desk.sentences import split_all
from voice_desk.store import Store


class Line:
    """A typed call over the WebSocket that plays the agent's audio only when told to."""

    def __init__(self, ws):
        self.ws, self.audio, self.seen = ws, [], []

    def pump(self, until: str, limit: int = 600) -> dict:
        for _ in range(limit):
            msg = self.ws.receive()
            if msg.get("bytes"):
                cid, _ = struct.unpack("<II", msg["bytes"][:8])
                self.audio.append((cid, (len(msg["bytes"]) - 8) // 2))
                continue
            m = json.loads(msg["text"])
            self.seen.append(m)
            if m["type"] == until:
                return m
        raise AssertionError(f"no {until}: {[s['type'] for s in self.seen]}")

    def sentences(self, turn: int) -> list[str]:
        return [m["text"] for m in self.seen if m["type"] == "sentence" and m["turn"] == turn]

    def play_all(self) -> None:
        for cid, samples in self.audio:
            self.ws.send_text(json.dumps({"type": "playing", "chunk": cid}))
            self.ws.send_text(json.dumps({"type": "played", "chunk": cid, "samples": samples}))
        self.audio = []

    def say(self, text: str) -> None:
        self.ws.send_text(json.dumps({"type": "typed", "text": text}))


def test_the_greeting_says_plainly_that_the_agent_is_an_ai():
    sentences = split_all(GREETING)
    assert len(sentences) <= 3 and len(GREETING) < 130  # brief
    assert any("I'm an AI assistant" in s for s in sentences[:2])  # said early, before the caller is asked anything
    assert "ask for a person" in GREETING


def test_the_greeting_is_spoken_with_the_disclosure(tmp_path):
    c = TestClient(app(standin_engines, default_agent(None), Store(tmp_path / "calls.db")))
    with c.websocket_connect("/ws") as ws:
        line = Line(ws)
        while line.pump("sentence")["text"] != "How can I help?":
            pass
        assert any("I'm an AI assistant" in s for s in line.sentences(0))
        ws.send_text(json.dumps({"type": "hangup"}))


def test_a_caller_who_cuts_in_before_the_disclosure_hears_it_in_the_next_answer(tmp_path):
    c = TestClient(app(standin_engines, default_agent(None), Store(tmp_path / "calls.db")))
    with c.websocket_connect("/ws") as ws:
        line = Line(ws)
        while line.pump("sentence")["text"] != "How can I help?":
            pass
        line.say("Where is my order? It's 4471.")  # before any of the greeting has played
        line.pump("final")
        first = line.pump("sentence")
        assert first["turn"] == 1 and first["text"].startswith("So you know, I'm an AI assistant")
        while "Is that right?" not in line.pump("sentence")["text"]:  # the read-back follows the disclosure
            pass
        line.play_all()
        line.pump("listening")
        line.say("Yes, that's right.")
        line.pump("final")
        while "Is there anything else" not in line.pump("sentence")["text"]:
            pass
        assert not any("AI assistant" in s for s in line.sentences(2))  # heard once in full: not said again
        ws.send_text(json.dumps({"type": "hangup"}))
    call_id = c.get("/api/calls").json()[0]["id"]
    rows = c.get(f"/api/calls/{call_id}/transcript").json()["rows"]
    assert [r["turn"] for r in rows if r["who"] == "agent" and r.get("disclosed_again")] == [1]
