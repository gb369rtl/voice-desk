"""The parts on their own: sentences, numbers, read-back, what was heard, turn policies, voice detection."""

from __future__ import annotations

import threading

import numpy as np

from voice_desk.agent import Agent, ReadBack
from voice_desk.audio import FRAME, SAMPLE_RATE, frames
from voice_desk.desk import Desk, digits_in, spell
from voice_desk.engines.asr import ScriptedAsr, Spoken, digit_mishear
from voice_desk.engines.tts import ToneTts, voice_like
from voice_desk.engines.turn import SilencePolicy, SilenceTextPolicy, TurnCheck
from voice_desk.engines.vad import EnergyVad
from voice_desk.llm import AssistantMessage, ScriptedLLM, Turn, UserMessage
from voice_desk.policy import policy_llm
from voice_desk.sentences import SentenceSplitter, split_all


def test_sentences_come_out_as_soon_as_they_end():
    s = SentenceSplitter()
    assert s.feed("Order four four seven one is deliv") == []
    assert s.feed("ered. It cost 4.5 pounds. Dr. Shah signed") == ["Order four four seven one is delivered.", "It cost 4.5 pounds."]
    assert s.feed(" for it.") == [] and s.flush() == ["Dr. Shah signed for it."]


def test_a_long_first_clause_is_cut_at_a_comma():
    s = SentenceSplitter(first_clause_chars=40)
    out = s.feed("Thanks for waiting while I looked through everything on your account, and here is what I found")
    assert out and out[0].endswith(",")


def test_numbers_are_found_however_they_are_said():
    assert digits_in("it's 4471") == "4471"
    assert digits_in("four four seven one please") == "4471"
    assert digits_in("44 71") == "4471"
    assert digits_in("I have two questions") is None
    assert spell("4471") == "four four seven one"


def test_a_lookup_waits_for_the_caller_to_confirm_the_number():
    desk = Desk()
    llm = ScriptedLLM([Turn(tool_calls=[("lookup_order", {"order_id": "4471"})]),
                       Turn(tool_calls=[("lookup_order", {"order_id": "4471"})]), Turn("It was delivered.")])
    agent = Agent(llm, desk)
    spoken: list[str] = []
    r = agent.respond("Where is order 4471?", spoken.append, lambda *a: None, threading.Event())
    assert r.stop == "readback" and "four four seven one" in "".join(spoken)
    assert [t["status"] for t in r.tools] == ["read back"]  # the tool did not run
    r = agent.respond("Yes, that's right.", spoken.append, lambda *a: None, threading.Event())
    assert [t["status"] for t in r.tools] == ["ok"] and "delivered" in "".join(r.spoken)


def test_a_corrected_number_is_read_back_again():
    rb = ReadBack(pending="4481")
    rb.caller_said("No, it's four four seven one.")
    assert rb.pending is None and "4481" not in rb.confirmed and rb.log[-1]["outcome"] == "corrected"


def test_the_history_keeps_only_what_was_heard():
    agent = Agent(ScriptedLLM([Turn("Order four four seven one was delivered on Tuesday. It was left at the door.")]), Desk())
    agent.respond("Where's my order?", lambda t: None, lambda *a: None, threading.Event())
    heard = agent.keep_heard(len("Order four four seven one was del"))
    assert heard == "Order four four seven one was "
    last = agent.history[-1]
    assert isinstance(last, AssistantMessage) and last.text.startswith("Order four four seven one was ") and "Tuesday" not in last.text
    assert "interrupted" in last.text and last.raw is None


def test_the_bridge_line_is_heard_but_not_put_in_the_models_mouth():
    agent = Agent(policy_llm(), Desk())
    agent.readback.confirmed.add("4471")
    spoken: list[str] = []
    agent.respond("Where is 4471?", spoken.append, lambda *a: None, threading.Event())
    assert spoken[0].startswith("Let me check that order.")
    heard = agent.keep_heard(len(spoken[0]) + 5)  # the bridge line and a word of the answer
    assert heard.startswith("Let me check that order. Order")
    assert not any(isinstance(m, AssistantMessage) and "Let me check" in m.text for m in agent.history)


def test_an_undone_turn_leaves_no_trace():
    agent = Agent(policy_llm(), Desk())
    agent.respond("Hello", lambda t: None, lambda *a: None, threading.Event())
    before = list(agent.history)
    agent.respond("Where is order", lambda t: None, lambda *a: None, threading.Event())
    agent.undo_turn()
    assert agent.history == before


def test_turn_policies():
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    assert not SilencePolicy(600).is_done(TurnCheck(500, "Where is it", audio))
    p = SilenceTextPolicy(550, 1400)
    assert p.is_done(TurnCheck(600, "Where is my order?", audio))
    assert not p.is_done(TurnCheck(600, "My order number is um", audio))  # trails off: wait longer
    assert not p.is_done(TurnCheck(900, "I ordered a lamp and", audio))
    assert p.is_done(TurnCheck(1400, "I ordered a lamp and", audio))


def test_loudness_detection_tells_a_voice_from_silence_and_noise():
    vad = EnergyVad()
    rng = np.random.default_rng(0)
    for f in frames(rng.normal(0, 0.003, SAMPLE_RATE).astype(np.float32)):
        vad.prob(f)
    noise = [vad.prob(f) for f in frames(rng.normal(0, 0.003, SAMPLE_RATE // 2).astype(np.float32))]
    voice = [vad.prob(f) for f in frames(voice_like("where is my order", SAMPLE_RATE, 120))]
    assert max(noise) < 0.5 and sum(p >= 0.5 for p in voice) > len(voice) * 0.6


def test_the_scripted_recogniser_reveals_words_as_they_are_heard_and_can_mishear():
    asr = ScriptedAsr([Spoken("where is order 4471", 0, 16_000)], mishear=digit_mishear(1.0, seed=1))
    half = asr.transcribe(np.zeros(8_000, dtype=np.float32), 0)
    whole = asr.transcribe(np.zeros(16_000, dtype=np.float32), 0, final=True)
    assert half.text == "where is" and whole.text.startswith("where is order") and digits_in(whole.text) != "4471"


def test_the_stand_in_voice_takes_as_long_as_the_text():
    short = sum(len(c.audio) for c in ToneTts().synthesize("Yes."))
    long = sum(len(c.audio) for c in ToneTts().synthesize("Order four four seven one was delivered on Tuesday."))
    assert long > 4 * short and all(c.rate == 22_050 for c in ToneTts().synthesize("Hi."))


def test_frames_are_padded():
    assert [len(f) for f in frames(np.ones(FRAME + 10, dtype=np.float32))] == [FRAME, FRAME]


def test_userMessage_is_the_turn_start():
    agent = Agent(ScriptedLLM([Turn("Hi.")]), Desk())
    agent.respond("Hello", lambda t: None, lambda *a: None, threading.Event())
    assert isinstance(agent.history[agent.turn_start], UserMessage)


def test_the_machine_line_names_the_processor():
    import sys

    import pytest

    from voice_desk.measure_info import describe

    if not (sys.platform.startswith("linux") or sys.platform == "win32"):
        pytest.skip("the processor's name is read from /proc/cpuinfo or the Windows registry")
    assert describe()["cpu"] not in ("", "unknown", "x86_64", "AMD64", "aarch64")


def test_a_question_finds_the_article_it_is_about():
    desk = Desk()
    first = lambda q: desk.run("search_articles", {"query": q})["articles"][0]["title"]  # noqa: E731
    assert first("Thanks, and how long do deliveries take?") == "Delivery times"
    assert first("How do returns and refunds work?") == "Returns"
    assert first("It arrived damaged") == "Damaged items"


def test_backchannels_are_told_from_words_however_whisper_writes_them():
    from voice_desk.call import BACKCHANNEL

    for heard in ("Uh-huh.", "uh huh", "Mm-hmm.", "Mhm", "Aha!", "aha", "A-ha.", "Okay.", "Yeah, right."):
        assert BACKCHANNEL.match(heard), heard
    for heard in ("Never mind.", "Aha, but can it come tomorrow?", "Hang on", "Ahead of that"):
        assert not BACKCHANNEL.match(heard), heard


def test_identifiers_are_spoken_digit_by_digit_and_other_numbers_are_not():
    """Seen with Claude Haiku 5.5: it wrote "I have your order number as 4471", which a speech engine says as a quantity."""
    from voice_desk.desk import speakable

    ids = {"4471"}
    assert speakable("I have your order number as 4471. Is that correct?", ids) == \
        "I have your order number as four four seven one. Is that correct?"
    assert speakable("Order 4471 cost 180 pounds in 2026.", ids) == "Order four four seven one cost 180 pounds in 2026."
    assert speakable("That's 44712 units.", ids) == "That's 44712 units."  # not the identifier, just starts with it
    assert speakable("It costs 4471.50.", ids) == "It costs 4471.50."      # a price that happens to share the digits



def test_alright_is_a_backchannel_like_right():
    """Whisper writes a spoken "right" as "Alright." on some runs; while the agent talks, both mean "go on"."""
    from voice_desk.call import BACKCHANNEL

    for heard in ("Alright.", "alright", "All right.", "Right."):
        assert BACKCHANNEL.match(heard), heard
    for heard in ("Alright, wait.", "No.", "All right, but that's the wrong order."):
        assert not BACKCHANNEL.match(heard), heard



def test_a_booking_read_back_is_spoken_and_not_spelled():
    """A regression the real-time measurement caught on 2026-11-27: the booking's pending read-back is a name and a date,
    spelling it raised in the speech step, and the agent said nothing, so the caller hung up."""
    from voice_desk.desk import speakable
    from voice_desk.policy import policy_llm

    agent = Agent(policy_llm())
    said: list[str] = []
    agent.respond("I have a booking under Priya Shah on March 12, what time is it?", said.append, lambda *a: None, threading.Event())
    assert agent.readback.pending and not agent.readback.pending.isdigit()
    assert agent.identifiers() == set()
    line = "Just to check, a booking under Priya Shah on March 12. Is that right?"
    assert speakable(line, agent.identifiers()) == line
    assert speakable(line, {"priya shah|march 12", "4471"}) == line
