"""The agent's own echo, in the test calls.

On the real speech engines the agent's echo stopped its greeting in 7 of the 8 echo calls of 2026-11-27 (RESULTS.md),
and the test calls did not count it, because they counted false stops only after a cough or a backchannel. A false
stop is now any stop that no interruption caused, and the echo calls send the echo a stated time after its audio has
played, as a real line does, instead of whatever delay the greeting's synthesis happened to leave.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from voice_desk.call import Settings
from voice_desk.engines.asr import ScriptedAsr, Transcript
from voice_desk.harness import TestCall, load_calls, policy_agent, run_call, scripted_engines

ROOT = Path(__file__).resolve().parents[1]
CALLS = ROOT / "src" / "voice_desk" / "calls.yaml"


class HearsTheEcho(ScriptedAsr):
    """The scripted recogniser, but a sound in which the caller said nothing comes back as words, as Whisper wrote the
    greeting's echo on 2026-11-27 ("Support desk.", "report desk.", "assistant."): `times` times, or every time."""

    def __init__(self, times: int | None = None, **kw):
        super().__init__(**kw)
        self.times = times

    def transcribe(self, audio: np.ndarray, start_sample: int = 0, final: bool = False) -> Transcript:
        t = super().transcribe(audio, start_sample, final)
        end = start_sample + len(audio)
        caller = any(s.start < end and s.end > start_sample for s in self.timeline)
        if t.text or caller or not len(audio) or float(np.sqrt(np.mean(audio ** 2))) < 1e-3 or self.times == 0:
            return t
        if self.times is not None:
            self.times -= 1
        return Transcript("Support desk.", 0.9, ["Support", "desk."])


def hears_the_echo(times: int | None = None):
    def make(asr: ScriptedAsr):
        h = HearsTheEcho(times, mishear=asr.mishear)
        h.timeline, h.heard = asr.timeline, asr.heard  # the same lists, so the measurement reads what was heard
        return scripted_engines()(h)

    return make


def echo_calls() -> list[TestCall]:
    return [c for c in load_calls(CALLS) if c.echo_gain]


def test_the_test_calls_count_an_echo_that_stops_the_agent_as_a_false_stop():
    """With the double-talk check turned off, the echo is taken for the caller, and the measurement must say so. (The
    recogniser writes the echo as words once, so the call ends; with the check off, every answer would stop.)"""
    greeting_only = TestCall("echo-unchecked", [], echo_gain=0.08, echo_delay_ms=150)
    r = asyncio.run(run_call(greeting_only, policy_agent(), hears_the_echo(times=1), Settings(echo_margin_db=200)))
    assert r["turns"][0].get("interrupted") and r["false_stops"] == 1


@pytest.mark.parametrize("name", ["echo-on-the-line", "interrupt-with-echo"])
def test_on_the_stand_ins_the_echo_calls_play_the_greeting_through(name):
    call = next(c for c in echo_calls() if c.name == name)
    assert call.echo_delay_ms > 0  # the echo arrives after its audio has played, as on a real line
    r = asyncio.run(run_call(call, policy_agent(), hears_the_echo()))
    assert r["false_stops"] == 0 and r["false_interruptions_resumed"] == 0
    assert not any(i["turn"] == 0 for i in r["interruptions"])
    if any(s.kind == "interrupt" for s in call.steps):
        assert r["missed_barge_ins"] == 0 and len(r["interrupt_ms"]) == 1
