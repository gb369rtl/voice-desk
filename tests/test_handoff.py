"""Reaching a person at any point, and a hand-off record a person can act on without asking again.

87% of customers say a company using AI for service must give access to a person (Gartner, 2026-08), and 83%
say they still have to repeat themselves after a transfer (Five9, 2026-06).
"""

from __future__ import annotations

import asyncio
import json
import struct
import threading

from fastapi.testclient import TestClient

from voice_desk.agent import Agent
from voice_desk.desk import Desk
from voice_desk.harness import Step, TestCall, policy_agent, run_call, scripted_engines
from voice_desk.llm import ScriptedLLM, Turn
from voice_desk.policy import policy_llm
from voice_desk.server import app, default_agent, standin_engines
from voice_desk.store import Store


def turn(agent: Agent, said: str):
    spoken: list[str] = []
    r = agent.respond(said, spoken.append, lambda *a: None, threading.Event())
    return r, "".join(spoken)


def test_asking_for_a_person_hands_off_even_while_a_number_waits_to_be_confirmed():
    agent = Agent(policy_llm(), Desk())
    r, said = turn(agent, "Where is order 4471?")
    assert r.stop == "readback"
    r, said = turn(agent, "No, just put me through to a human.")
    assert r.stop == "transfer" and "colleague" in said and "won't need to repeat" in said
    assert r.handoff["reason"] == "The caller asked for a person."


def test_a_model_that_would_not_hand_off_is_not_asked():
    # The model would keep the caller talking; the code hands off before the model is called.
    agent = Agent(ScriptedLLM([Turn("Before I do that, could I take your order number?")]), Desk())
    r, _ = turn(agent, "I want to speak to a person.")
    assert r.stop == "transfer" and agent.llm.requests == []


def test_saying_yes_to_the_offer_of_a_person_hands_off():
    desk = Desk(failing={"lookup_order"})
    agent = Agent(policy_llm(), desk)
    turn(agent, "Where's my order 4472?")
    r, said = turn(agent, "Yes, that's right.")
    assert "colleague?" in said and [t["status"] for t in r.tools] == ["failed"]
    r, _ = turn(agent, "Yes please.")  # not a second lookup of 4472
    assert r.stop == "transfer" and [t["tool"] for t in r.tools] == ["transfer"]
    assert r.handoff["reason"] == "The caller said yes when offered a person."


def test_the_record_has_who_called_what_they_asked_what_was_confirmed_and_what_was_done():
    desk = Desk(failing={"lookup_order"})
    agent = Agent(policy_llm(), desk)
    for said in ("Where is order 4471?", "No, it's 4472.", "Yes, that's right.", "Can I speak to someone please?"):
        r, _ = turn(agent, said)
    rec = r.handoff
    assert rec["asked"] == ["Where is order 4471?", "No, it's 4472.", "Yes, that's right.", "Can I speak to someone please?"]
    assert rec["confirmed"] == [{"kind": "order", "value": "4472", "how": "read back and confirmed"}]
    assert rec["not_confirmed"] == [{"kind": "order", "value": "4471", "what_happened": "corrected to 4472"}]
    assert rec["done"][0]["status"] == "failed" and "4472" in rec["done"][0]["said"] and "did not answer" in rec["done"][0]["said"]
    assert rec["caller"] == {"name": None, "phone": None}  # a browser call carries no caller ID
    assert desk.transfers == [rec]  # the back end gets the whole record, not a one-line summary


def test_a_confirmed_booking_names_the_caller():
    agent = Agent(policy_llm(), Desk())
    turn(agent, "I have a booking under Priya Shah on March 12, what time is it?")
    turn(agent, "Yes, that's right.")
    r, _ = turn(agent, "Thanks. Can I talk to a person about moving it?")
    assert r.handoff["caller"]["name"] == "Priya Shah"
    assert r.handoff["confirmed"] == [{"kind": "booking", "value": "Priya Shah, March 12", "how": "read back and confirmed"}]
    assert "10:30 am" in r.handoff["done"][0]["said"]


def test_a_hand_off_the_model_chooses_keeps_its_note():
    agent = Agent(ScriptedLLM([Turn(tool_calls=[("transfer", {"summary": "Wants to change the delivery address of order 4472."})])]), Desk())
    r, _ = turn(agent, "I need to change my delivery address.")
    assert r.stop == "transfer" and r.handoff["agent_note"] == "Wants to change the delivery address of order 4472."
    assert r.handoff["reason"].startswith("The agent handed off")


def test_the_record_is_stored_shown_in_the_transcript_and_served(tmp_path):
    store = Store(tmp_path / "calls.db")
    call = TestCall("record", [Step("say", "Where's my order 4472?"), Step("say", "Yes please, put me through to someone.")],
                    order="4472", failing=["lookup_order"], expect="transferred")
    r = asyncio.run(run_call(call, policy_agent(), scripted_engines(), store=store))
    assert r["completed"] and r["ended"] == "transferred"
    c = TestClient(app(standin_engines, default_agent(None), store))
    call_id = c.get("/api/calls").json()[0]["id"]
    rec = c.get(f"/api/calls/{call_id}/handoff").json()
    assert rec["call_id"] == call_id and rec["confirmed"][0]["value"] == "4472" and rec["reason"]
    assert c.get(f"/api/calls/{call_id}/transcript").json()["summary"]["handoff"] == rec
    assert c.get("/api/calls/nope/handoff").status_code == 404


def test_the_live_console_is_sent_the_record(tmp_path):
    c = TestClient(app(standin_engines, default_agent(None), Store(tmp_path / "calls.db")))
    with c.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "typed", "text": "Can I talk to a real person?"}))
        for _ in range(600):
            msg = ws.receive()
            if msg.get("bytes"):
                struct.unpack("<II", msg["bytes"][:8])
                continue
            m = json.loads(msg["text"])
            if m["type"] == "handoff":
                break
        else:
            raise AssertionError("no hand-off record sent")
        assert m["record"]["reason"] == "The caller asked for a person." and m["record"]["asked"] == ["Can I talk to a real person?"]
        ws.send_text(json.dumps({"type": "hangup"}))
