"""No action claimed without a tool result, and writes that cannot happen twice.

The worst failure on a phone line is a caller who thinks they have an appointment and does not; a callback an hour
later made a second booking (Goracke, 2026-11: https://dev.to/haydengoracke/what-broke-when-i-put-an-ai-voice-agent-on-real-phone-lines-f4b).
OpenAI's newest voice model told callers an action was happening while the backend never ran (livekit/agents #7551).

These tests use scripted models that claim actions no tool ran: the desk must not let the caller hear them.
"""

from __future__ import annotations

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from voice_desk import claims
from voice_desk.agent import Agent
from voice_desk.desk import Desk, ToolFailed
from voice_desk.llm import AssistantMessage, ScriptedLLM, Turn
from voice_desk.policy import policy_llm
from voice_desk.server import app, standin_engines
from voice_desk.store import Store

BOOK = {"name": "Priya Shah", "date": "March 20", "time": "2 pm", "what": "fitting"}


def turn(agent: Agent, said: str):
    spoken: list[str] = []
    r = agent.respond(said, spoken.append, lambda *a: None, threading.Event())
    return r, "".join(spoken)


# ---- which sentences claim an action --------------------------------------------------------------------------------
@pytest.mark.parametrize("sentence, kind", [
    ("I've booked you in for 2 pm on March 20.", "book"),
    ("You're booked for 2 pm, is there anything else?", "book"),
    ("Your appointment is confirmed for Friday.", "book"),
    ("Great, I've got you down for 2 pm.", "book"),
    ("Your chair fitting is booked.", "book"),
    ("I've moved your booking for you.", "change"),
    ("That's cancelled.", "cancel"),
    ("I've sent you a confirmation email.", "send"),
    ("Your confirmation email has been sent.", "send"),
    ("I've transferred you to a colleague.", "transfer"),
    ("I've refunded the lamp.", "refund"),
    ("All done.", "any"),
    ("All booked for you!", "book"),
    ("Great, cancelled.", "cancel"),
    ("You're all set.", "any"),
    ("Order 4471 was delivered on Tuesday, and I've sent you the receipt.", "send"),
])
def test_a_sentence_that_says_an_action_is_done_is_a_claim(sentence, kind):
    assert claims.find(sentence) == kind


@pytest.mark.parametrize("sentence", [
    "Shall I book it?",
    "So you're booked in for Friday?",
    "I haven't booked it yet.",
    "It isn't booked yet.",
    "I'll book that for you now.",
    "Once it's booked, you'll get a text.",
    "You said it was booked already.",
    "Your order was sent on Tuesday.",  # an order's status, from a lookup: not an action the agent took
    "Order four four seven one was delivered on Tuesday.",
    "I've found your booking: a chair fitting at 10:30 am.",
    "Would you like me to cancel it?",
    "Just to check, I'll book a chair fitting on March 20 at 2 pm, under Priya Shah. Shall I book it?",
    "I'll put you through to a colleague now, with everything you've told me, so you won't need to repeat it.",
    "I've confirmed the order number.",
    "That's completely fine.",
    "Nothing has been booked yet.",
])
def test_a_question_a_negation_the_future_or_a_status_is_not(sentence):
    assert claims.find(sentence) is None


def test_two_claims_in_one_sentence_both_need_backing():
    assert claims.claimed("I've booked it and sent you the details.") == ["book", "send"]


def test_every_honest_line_claims_nothing_itself():
    for kind in claims.KINDS:
        for kw in ({}, {"read_back": True}, {"failed": True}, {"available": False}):
            assert claims.find(claims.honest(kind, **kw)) is None, (kind, kw)


# ---- the agent: claims no tool backs are not spoken -----------------------------------------------------------------
def test_a_booking_claimed_with_no_tool_is_replaced_and_counted():
    agent = Agent(ScriptedLLM([Turn("Lovely. I've booked you in for 2 pm on March 20. Anything else?")]), Desk())
    r, said = turn(agent, "Can you book me a fitting on March 20 at 2 pm? Priya Shah.")
    assert said == "Lovely. I haven't booked it yet. Anything else?"
    assert [b["action"] for b in r.blocked] == ["book"] and r.blocked[0]["said"] == "I've booked you in for 2 pm on March 20."
    assert agent.desk.bookings.get(("priya shah", "march 20")) is None
    last = agent.history[-1]  # the model reads, next turn, what the caller heard, not what it wrote
    assert isinstance(last, AssistantMessage) and "haven't booked" in last.text and "I've booked" not in last.text


def test_a_claim_held_while_the_write_is_read_back_becomes_the_truth_then_the_read_back():
    llm = ScriptedLLM([Turn("All booked for you!", tool_calls=[("book_appointment", BOOK)])])
    agent = Agent(llm, Desk())
    r, said = turn(agent, "Book me a fitting on March 20 at 2 pm, under Priya Shah.")
    assert r.stop == "readback" and [t["status"] for t in r.tools] == ["read back"]
    assert said.startswith("I haven't booked it yet.") and "Just to check, I'll book a chair fitting on March 20 at 2 pm" in said
    assert "All booked" not in said and len(r.blocked) == 1
    assert ("march 20", "2 pm") in agent.desk.holds  # held for this call between the read-back and the write


def test_after_the_callers_yes_the_write_runs_and_its_claim_is_spoken():
    llm = ScriptedLLM([Turn(tool_calls=[("book_appointment", BOOK)]),
                       Turn("You're booked in.", tool_calls=[("book_appointment", BOOK)]),  # said before the tool ran
                       Turn("That's a chair fitting on March 20 at 2 pm.")])
    agent = Agent(llm, Desk())
    turn(agent, "Book me a fitting on March 20 at 2 pm, under Priya Shah.")
    r, said = turn(agent, "Yes please.")
    assert [t["status"] for t in r.tools] == ["ok"] and r.blocked == []
    assert said.index("One moment while I book that.") < said.index("You're booked in.")  # held until the write had run
    assert agent.desk.bookings[("priya shah", "march 20")]["time"] == "2 pm"
    assert agent.desk.holds == {}


def test_a_write_that_fails_is_not_claimed():
    llm = ScriptedLLM([Turn(tool_calls=[("book_appointment", BOOK)]), Turn(tool_calls=[("book_appointment", BOOK)]),
                       Turn("Done, you're booked!")])
    agent = Agent(llm, Desk(failing={"book_appointment"}))
    turn(agent, "Book me a fitting on March 20 at 2 pm, under Priya Shah.")
    r, said = turn(agent, "Yes.")
    assert [t["status"] for t in r.tools] == ["failed"]
    assert "can't confirm it's booked" in said and "you're booked" not in said.lower() and len(r.blocked) == 1


def test_a_booking_found_by_a_lookup_may_be_said():
    llm = ScriptedLLM([Turn(tool_calls=[("find_booking", {"name": "priya shah", "date": "march 12"})]),
                       Turn(tool_calls=[("find_booking", {"name": "priya shah", "date": "march 12"})]),
                       Turn("You're booked in for a chair fitting at 10:30 am.")])
    agent = Agent(llm, Desk())
    turn(agent, "What time is my booking under Priya Shah on March 12?")
    r, said = turn(agent, "Yes.")
    assert r.blocked == [] and "You're booked in for a chair fitting at 10:30 am." in said


def test_an_action_no_tool_can_do_is_not_claimed_and_a_person_is_offered():
    agent = Agent(policy_llm(), Desk())  # the stand-in's slip on purpose: it says it moved the booking
    r, said = turn(agent, "Can you move my booking to Friday?")
    assert said == ("I haven't changed anything, and I can't do that on this call. "
                    "Would you like me to pass you to a colleague?")
    assert r.blocked[0]["said"] == "Done, I've moved your booking to the new time."
    r, _ = turn(agent, "Yes please.")
    assert r.stop == "transfer"


def test_a_claim_about_an_earlier_write_is_said_as_the_desk_recorded_it():
    llm = ScriptedLLM([Turn(tool_calls=[("book_appointment", BOOK)]), Turn(tool_calls=[("book_appointment", BOOK)]),
                       Turn("You're booked."), Turn("Yes, I booked you in at 3 pm.")])
    agent = Agent(llm, Desk())
    turn(agent, "Book me a fitting on March 20 at 2 pm, under Priya Shah.")
    turn(agent, "Yes.")
    r, said = turn(agent, "Sorry, what time was that again?")
    assert said == "To be exact, what I've done on this call: I booked a chair fitting on March 20 at 2 pm, under Priya Shah."
    assert len(r.blocked) == 1


def test_a_cut_in_drops_what_was_held():
    cancelled = threading.Event()
    spoken: list[str] = []

    def script(request):
        cancelled.set()  # the caller cuts in while the model writes
        return Turn("I've booked it. Thanks.")

    agent = Agent(ScriptedLLM(script), Desk())
    r = agent.respond("Book it.", spoken.append, lambda *a: None, cancelled)
    assert r.stop == "cancelled" and spoken == [] and r.blocked == []


# ---- writes that cannot happen twice -------------------------------------------------------------------------------
def test_a_second_yes_does_not_book_twice():
    script = [Turn(tool_calls=[("book_appointment", BOOK)]), Turn(tool_calls=[("book_appointment", BOOK)]), Turn("Booked."),
              Turn(tool_calls=[("book_appointment", BOOK)]), Turn("You already have it.")]
    desk = Desk()
    agent = Agent(ScriptedLLM(script), desk)
    turn(agent, "Book me a fitting on March 20 at 2 pm, under Priya Shah.")
    turn(agent, "Yes.")
    r, said = turn(agent, "Yes, yes.")  # the model asks for the same booking again: the desk finds it made
    assert r.tools[0]["status"] == "checked" and r.tools[0]["result"]["already_booked"] and len(desk.done) == 1
    assert sum(1 for (_, d), b in desk.bookings.items() if d == "march 20") == 1 and "You already have it." in said


def test_a_write_asked_again_on_the_same_call_is_not_run_again():
    """For a back end that cannot say it was done already (an MCP tool), the call's own record of writes stops it."""
    desk = Desk()
    desk.prepare = lambda name, args, holder: {"ready": True, "line": "Just to check, shall I book it?", "kind": "booking to make",
                                                "shown": "it"}
    script = [Turn(tool_calls=[("book_appointment", BOOK)]), Turn(tool_calls=[("book_appointment", BOOK)]), Turn("Booked."),
              Turn(tool_calls=[("book_appointment", BOOK)]), Turn(tool_calls=[("book_appointment", BOOK)]), Turn("Still booked.")]
    agent = Agent(ScriptedLLM(script), desk)
    for said in ("Book it.", "Yes.", "Book it.", "Yes."):
        r, _ = turn(agent, said)
    assert r.tools[0]["result"]["not_repeated"] and len(desk.done) == 1


def test_a_retry_after_a_lost_reply_finds_the_booking_made():
    desk = Desk(lose_reply={"book_appointment"})  # the write happens, then its reply is lost, as in a timeout
    script = [Turn(tool_calls=[("book_appointment", BOOK)]), Turn(tool_calls=[("book_appointment", BOOK)]),
              Turn(tool_calls=[("book_appointment", BOOK)]), Turn("You're booked.")]  # the model retries at once
    agent = Agent(ScriptedLLM(script), desk)
    turn(agent, "Book me a fitting on March 20 at 2 pm, under Priya Shah.")
    r, said = turn(agent, "Yes.")
    assert [t["status"] for t in r.tools] == ["failed", "ok"] and r.tools[1]["result"]["already_booked"]
    assert len(desk.done) == 1 and desk.bookings[("priya shah", "march 20")]["time"] == "2 pm"
    assert said.endswith("You're booked.") and r.blocked == []


def test_a_retry_with_the_same_key_is_not_a_second_write():
    desk = Desk(lose_reply={"book_appointment"})
    first_key = desk.key("book_appointment", BOOK)
    with pytest.raises(ToolFailed):
        desk.run("book_appointment", {**BOOK, "idempotency_key": first_key}, holder="call-1")
    desk.lose_reply.clear()
    again = desk.run("book_appointment", {**BOOK, "time": "2pm", "idempotency_key": desk.key("book_appointment", {**BOOK, "time": "2pm"})},
                     holder="call-1")
    assert again["already_booked"] and again["ref"] and len(desk.done) == 1


def test_a_callback_an_hour_later_does_not_book_twice():
    desk = Desk()  # the console's one desk, shared by every call
    script = lambda: [Turn(tool_calls=[("book_appointment", BOOK)]), Turn(tool_calls=[("book_appointment", BOOK)]),
                      Turn("Booked.")]
    first = Agent(ScriptedLLM(script()), desk)
    turn(first, "Book me a fitting on March 20 at 2 pm, under Priya Shah.")
    turn(first, "Yes.")
    second = Agent(ScriptedLLM([Turn(tool_calls=[("book_appointment", BOOK)]), Turn("You already have that booking.")]), desk)
    r, said = turn(second, "Hi, I'd like a fitting on March 20 at 2 pm, under Priya Shah.")
    assert r.tools[0]["status"] == "checked" and r.tools[0]["result"]["already_booked"]  # not read back: it is there
    assert len([1 for (n, d) in desk.bookings if (n, d) == ("priya shah", "march 20")]) == 1
    assert "You already have that booking." in said


def test_a_slot_held_for_one_caller_is_not_offered_to_another_and_is_let_go_on_a_no():
    desk = Desk()
    a = Agent(ScriptedLLM([Turn(tool_calls=[("book_appointment", BOOK)]), Turn("No problem.")]), desk)
    b_book = {**BOOK, "name": "Ann Lee"}
    b = Agent(ScriptedLLM([Turn(tool_calls=[("book_appointment", b_book)]), Turn("Sorry, that time is being booked."),
                           Turn(tool_calls=[("book_appointment", b_book)])]), desk)
    a.call_id, b.call_id = "call-a", "call-b"
    turn(a, "Book me a fitting on March 20 at 2 pm, under Priya Shah.")
    r, _ = turn(b, "Book me a fitting on March 20 at 2 pm, under Ann Lee.")
    assert r.tools[0]["status"] == "checked" and "another caller" in r.tools[0]["result"]["reason"]
    assert "2 pm" not in r.tools[0]["result"]["free"]
    turn(a, "No, actually, don't.")  # the slot is let go
    assert desk.holds == {}
    r, said = turn(b, "Can I have it now?")
    assert r.stop == "readback" and "under Ann Lee" in said


def test_a_hold_that_lapsed_is_checked_again_before_the_write():
    desk = Desk(hold_s=0.05)
    a = Agent(ScriptedLLM([Turn(tool_calls=[("book_appointment", BOOK)]), Turn(tool_calls=[("book_appointment", BOOK)]),
                           Turn("You're booked!")]), desk)
    a.call_id = "call-a"
    turn(a, "Book me a fitting on March 20 at 2 pm, under Priya Shah.")
    time.sleep(0.1)  # the caller took too long: another caller books the slot meanwhile
    desk.run("book_appointment", {**BOOK, "name": "Ann Lee"}, holder="call-b")
    r, said = turn(a, "Yes.")
    assert r.tools[0]["result"]["booked"] is False and "already booked" in r.tools[0]["result"]["reason"]
    assert "You're booked" not in said and len(r.blocked) == 1
    assert desk.bookings[("ann lee", "march 20")]["time"] == "2 pm" and ("priya shah", "march 20") not in desk.bookings


def test_book_cancel_and_book_again_books_again():
    desk = Desk()
    script = [Turn(tool_calls=[("book_appointment", BOOK)]), Turn(tool_calls=[("book_appointment", BOOK)]), Turn("Booked."),
              Turn(tool_calls=[("cancel_booking", {"name": "Priya Shah", "date": "March 20"})]),
              Turn(tool_calls=[("cancel_booking", {"name": "Priya Shah", "date": "March 20"})]), Turn("Cancelled."),
              Turn(tool_calls=[("book_appointment", BOOK)]), Turn(tool_calls=[("book_appointment", BOOK)]), Turn("Booked again.")]
    agent = Agent(ScriptedLLM(script), desk)
    for said in ("Book it.", "Yes.", "Cancel it.", "Yes.", "Book it again.", "Yes."):
        r, _ = turn(agent, said)
    assert r.blocked == [] and r.tools[-1]["result"]["booked"] and not r.tools[-1]["result"].get("already_booked")
    assert ("priya shah", "march 20") in desk.bookings


# ---- the stand-in books, and the call log counts what was blocked --------------------------------------------------
def test_the_stand_in_books_after_a_read_back_and_a_yes():
    desk = Desk()
    agent = Agent(policy_llm(), desk)
    r, said = turn(agent, "Can I book a showroom visit on March 15 at 10:30 am under Ann Lee?")
    assert r.stop == "readback" and "Shall I book it?" in said
    r, said = turn(agent, "Yes.")
    assert "You're booked: a showroom visit on March 15 at 10:30 am, under Ann Lee." in said and r.blocked == []
    assert desk.bookings[("ann lee", "march 15")]["what"] == "a showroom visit"


def test_the_call_log_counts_the_claims_blocked(tmp_path):
    store = Store(tmp_path / "calls.db")
    lying = lambda desk: Agent(ScriptedLLM([Turn("Hello."), Turn("All done, I've booked it.")]), desk)
    c = TestClient(app(standin_engines, lying, store))
    with c.websocket_connect("/ws") as ws:
        seen = []

        def until(kind, text=None):
            for _ in range(2000):
                msg = ws.receive()
                if msg.get("bytes"):
                    continue
                m = json.loads(msg["text"])
                seen.append(m)
                if m["type"] == kind and (text is None or text in m.get("text", "")):
                    return m
            raise AssertionError(f"no {kind}")

        ws.send_text(json.dumps({"type": "typed", "text": "Hi."}))
        until("sentence", "Hello.")
        ws.send_text(json.dumps({"type": "typed", "text": "Book me in for Friday at 2."}))
        until("claim_blocked")
        ws.send_text(json.dumps({"type": "hangup"}))
    blocked = next(m for m in seen if m["type"] == "claim_blocked")
    assert blocked["said"] == "All done, I've booked it." and blocked["replaced_with"] == "I haven't booked it yet."
    row = c.get("/api/calls").json()[0]
    assert row["claims_blocked"] == 1
    t = c.get(f"/api/calls/{row['id']}/transcript").json()
    assert t["summary"]["claims_blocked"] == 1 and t["summary"]["claims_checked"]
    agent_row = next(r for r in t["rows"] if r["who"] == "agent" and r.get("blocked"))
    assert agent_row["blocked"][0]["action"] == "book"


def test_the_twenty_test_calls_count_claims_blocked():
    import asyncio

    from voice_desk.harness import Step, TestCall, policy_agent, run_call, scripted_engines

    call = TestCall("move-a-booking", [Step("say", "Can you move my booking to Friday please?")], expect="answered")
    r = asyncio.run(run_call(call, policy_agent(), scripted_engines()))
    assert r["claims_blocked"] == 1
