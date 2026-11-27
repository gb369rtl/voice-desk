"""Another way in when speech fails: the keypad, offered when a read-back is rejected or a number fails twice.

Speech recognition gets letter-and-digit strings right far less often than words: alphanumerics averaged 53%
across 45 systems in Hume's 2026-11 entity benchmark. A keyed number is exact.
"""

from __future__ import annotations

import json
import struct
import threading

from fastapi.testclient import TestClient

from voice_desk.agent import Agent
from voice_desk.desk import Desk
from voice_desk.llm import ScriptedLLM, Turn
from voice_desk.policy import policy_llm
from voice_desk.server import app, default_agent, standin_engines
from voice_desk.store import Store


def turn(agent: Agent, said: str, keyed: str | None = None):
    spoken: list[str] = []
    r = agent.respond(said, spoken.append, lambda *a: None, threading.Event(), keyed=keyed)
    return r, "".join(spoken)


def test_a_keyed_number_is_looked_up_without_a_read_back():
    agent = Agent(policy_llm(), Desk())
    r, said = turn(agent, "Keyed in on the keypad: 4472", keyed="4472")
    assert [(t["tool"], t["status"]) for t in r.tools] == [("lookup_order", "ok")] and "out for delivery" in said
    assert agent.readback.log[-1] == {"value": "4472", "outcome": "keyed"}


def test_a_keyed_number_replaces_one_waiting_for_its_read_back():
    agent = Agent(policy_llm(), Desk())
    turn(agent, "Where is order 4471?")
    r, said = turn(agent, "Keyed in on the keypad: 4472", keyed="4472")
    assert [t["arguments"]["order_id"] for t in r.tools if t["status"] == "ok"] == ["4472"]
    assert [e["outcome"] for e in agent.readback.log] == ["read back", "corrected", "keyed"]


def test_a_rejected_read_back_offers_the_keypad_without_asking_the_model():
    llm = ScriptedLLM([Turn(tool_calls=[("lookup_order", {"order_id": "4471"})])])  # one turn: a second call would fail
    agent = Agent(llm, Desk())
    turn(agent, "Where is order 4471?")
    r, said = turn(agent, "No.")
    assert r.offered_keypad and "keypad" in said and "hash" in said and len(llm.requests) == 1


def test_a_number_that_fails_twice_brings_the_offer():
    agent = Agent(policy_llm(), Desk())
    turn(agent, "Where is order 9999?")
    r, said = turn(agent, "Yes, that's right.")
    assert "can't find" in said and not r.offered_keypad  # once is not yet a pattern
    turn(agent, "Sorry, it's 9998.")
    r, said = turn(agent, "Yes.")
    assert "can't find" in said and r.offered_keypad and said.rstrip().endswith("press the hash key.")


def test_the_keypad_over_the_websocket(tmp_path):
    c = TestClient(app(standin_engines, default_agent(None), Store(tmp_path / "calls.db")))
    with c.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "keypad", "digits": "4472"}))
        seen = []
        for _ in range(600):
            msg = ws.receive()
            if msg.get("bytes"):
                struct.unpack("<II", msg["bytes"][:8])
                continue
            m = json.loads(msg["text"])
            seen.append(m)
            if m["type"] == "sentence" and "out for delivery" in m["text"]:
                break
        final = next(m for m in seen if m["type"] == "final")
        assert final["text"] == "4472" and final["keyed"]
        ws.send_text(json.dumps({"type": "keypad", "digits": "12a"}))  # not digits: ignored, the call goes on
        ws.send_text(json.dumps({"type": "hangup"}))
    call_id = c.get("/api/calls").json()[0]["id"]
    rows = c.get(f"/api/calls/{call_id}/transcript").json()["rows"]
    keyed = next(r for r in rows if r["who"] == "caller")
    assert keyed["text"] == "4472" and keyed["keyed"] and keyed["readback"][0]["outcome"] == "keyed"


def test_zero_on_the_keypad_asks_for_a_person(tmp_path):
    agent = Agent(policy_llm(), Desk())
    r, _ = turn(agent, "Keyed in on the keypad: 0", keyed="0")
    assert r.stop == "transfer" and r.handoff["reason"] == "The caller pressed 0 on the keypad for a person."
