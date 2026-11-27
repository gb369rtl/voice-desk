"""Whole calls, in real time: a scripted caller and phone against a real call session.

Stand-in engines (loudness detection, a scripted recogniser, a tone voice) and the
rule-based agent, so these run anywhere with no models and no key.
"""

from __future__ import annotations

import asyncio

import pytest

from voice_desk.harness import Step, TestCall, policy_agent, run_call, scripted_engines


def run(call: TestCall, model_delay: float = 0.0) -> dict:
    return asyncio.run(run_call(call, policy_agent(model_delay), scripted_engines()))


def test_a_question_about_an_order_gets_a_spoken_answer_after_a_read_back():
    r = run(TestCall("order", [Step("say", "Hi, where is my order? It's 4471.")], order="4471"))
    assert r["completed"] and r["looked_up"] == ["4471"]
    assert len(r["ttfa_ms"]) == 2  # the read-back, then the answer
    assert all(200 < t < 3000 for t in r["ttfa_ms"])
    readback = r["turns"][1]
    assert "Just to check" in readback["agent"] and readback["stop"] == "readback"


def test_a_misheard_number_is_never_acted_on():
    r = run(TestCall("misheard", [Step("say", "Where's order 6203 please?")], order="6203", mishear_rate=1.0, seed=3))
    assert r["numbers_misheard"] == 1 and r["wrong_numbers_acted_on"] == 0
    assert r["looked_up"] == ["6203"] and r["completed"]


def test_cutting_in_stops_the_agent_and_it_remembers_only_what_was_heard():
    r = run(TestCall("cut-in", [Step("say", "Where is order 5180?"),
                                Step("interrupt", "Actually, is it still coming this week?", after_ms=900)], order="5180"))
    assert len(r["interrupt_ms"]) == 1 and r["interrupt_ms"][0] < 400 and r["missed_barge_ins"] == 0
    cut = next(t for t in r["turns"] if t.get("interrupted"))
    assert cut["heard"] and len(cut["heard"]) < len(cut["agent"])
    assert cut["heard_in_history"].strip() and cut["heard_in_history"] in cut["agent"]
    last = r["turns"][-1]
    assert "still coming this week" in last["caller"]  # the interrupting words became the next turn


def test_a_backchannel_and_a_cough_do_not_stop_the_agent():
    r = run(TestCall("polite", [Step("say", "Order 5180 please."), Step("backchannel", "uh-huh", after_ms=600),
                                Step("say", "What about order 6203?"), Step("cough", after_ms=600)], order="5180"))
    assert r["false_stops"] == 0
    assert r["false_interruptions_resumed"] >= 1  # the uh-huh paused playback, which then resumed


def test_a_pause_mid_sentence_does_not_end_the_turn():
    r = run(TestCall("pause", [Step("say", "My order number is um 5180 and it's late", pause_after_word=4, pause_ms=900)], order="5180"))
    first = r["turns"][1]
    assert "5180" in first["caller"], first["caller"]  # the turn waited through the pause
    assert r["false_cutoffs"] == 0 and r["completed"]


@pytest.mark.parametrize("delay", [0.4])
def test_the_model_wait_shows_up_in_time_to_first_audio(delay):
    fast = run(TestCall("fast", [Step("say", "How do returns work?")]))
    slow = run(TestCall("slow", [Step("say", "How do returns work?")]), model_delay=delay)
    assert slow["ttfa_ms"][0] - fast["ttfa_ms"][0] > delay * 1000 * 0.8


def test_the_agent_does_not_pause_on_its_own_echo():
    r = run(TestCall("echo", [Step("say", "Is order 4471 on its way?")], order="4471", echo_gain=0.08))
    assert r["false_interruptions_resumed"] == 0 and r["completed"]
    cut = run(TestCall("echo-cut", [Step("say", "Where is order 4472?"), Step("interrupt", "Can it come tomorrow instead?", after_ms=1000)],
                       order="4472", echo_gain=0.08))
    assert cut["interrupt_ms"] and cut["interrupt_ms"][0] < 400 and cut["missed_barge_ins"] == 0


def test_a_booking_by_name_and_date_is_read_back_and_answered():
    """The one call whose read-back is a name and a date, not a number. On 2026-11-27 a change to how numbers are spoken
    made the agent silent on it, and only the full measurement noticed; this call is now in the suite."""
    r = run(TestCall("booking", [Step("say", "I have a booking under Priya Shah on March 12, what time is it?")],
                     means="Priya Shah on March 12", expect_said="half past ten | 10:30 am"))
    assert r["turns"][1]["agent"].startswith("Just to check")
    assert r["completed"], r["turns"]
