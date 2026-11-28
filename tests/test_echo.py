"""The agent's own echo must not stop it, and a caller who talks over it must still be heard.

On the real speech engines the agent's echo stopped its greeting in 7 of the 8 echo calls of 2026-11-27 (RESULTS.md),
and the test calls did not count it, because they counted false stops only after a cough or a backchannel. The
double-talk check compared each microphone frame with the level of the 200 ms chunk the phone said it was playing at
that instant. An echo reaches the microphone a little after its audio is played, so it was compared with a later
chunk: when that one was quieter (a word's tail, the silence that closes a sentence), the echo passed for the caller,
and Whisper wrote it as words ("Support desk."). Playback now pauses only once part of the caller's speech is louder
than the echo of anything played in the last half second could be, and a caller pauses it as fast as before.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np
import pytest

from voice_desk.agent import Agent
from voice_desk.audio import FRAME, SAMPLE_RATE, float_to_pcm16
from voice_desk.call import CallSession, SentChunk, Settings, Speech
from voice_desk.desk import Desk
from voice_desk.engines.asr import ScriptedAsr, Transcript
from voice_desk.harness import TestCall, load_calls, policy_agent, run_call, scripted_engines
from voice_desk.policy import policy_llm
from voice_desk.server import standin_engines
from voice_desk.store import Store

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CALLS = ROOT / "src" / "voice_desk" / "calls.yaml"


def tone(level_db: float) -> bytes:
    """One frame of sound at the given level (dBFS, RMS)."""
    t = np.arange(FRAME) / SAMPLE_RATE
    return float_to_pcm16(np.sqrt(2) * 10 ** (level_db / 20) * np.sin(2 * np.pi * 220 * t).astype(np.float32))


def speaking(settings: Settings | None = None) -> CallSession:
    """A session in the middle of an answer: a loud chunk has played, and a quiet one has just started."""
    async def send(_):
        pass

    s = CallSession("echo-check", standin_engines(), Agent(policy_llm(), Desk()), send, Store(), settings)
    s.state, s.turn = "agent", 1
    s.speech = Speech(1)
    now = time.perf_counter()
    s.speech.chunks = [SentChunk(1, 3200, SAMPLE_RATE, (0, 10), now, level_db=-16.0),  # a word, at full voice
                       SentChunk(2, 3200, SAMPLE_RATE, (10, 20), now, level_db=-48.0)]  # the pause that ends the sentence
    return s


async def acknowledge(s: CallSession, *messages: dict) -> None:
    for m in messages:
        await s.on_control(m)


LOUD_THEN_QUIET = ({"type": "playing", "chunk": 1}, {"type": "played", "chunk": 1, "samples": 3200},
                   {"type": "playing", "chunk": 2}, {"type": "played", "chunk": 2, "samples": 400})
ECHO = -16.0 - 22  # the loud word's echo, 22 dB down: the echo calls' level
CALLER = -16.0 - 6  # a caller talking over the agent at about its level


async def frames_to_pause(s: CallSession, levels: list[float]) -> int | None:
    """Send frames at these levels; return how many it took to pause playback, or None if it never paused."""
    for n, level in enumerate(levels, 1):
        await s.on_audio(tone(level))
        if s.paused:
            return n
    return None


def test_an_echo_that_arrives_after_its_audio_played_does_not_pause_the_agent():
    async def go():
        s = speaking()
        await acknowledge(s, *LOUD_THEN_QUIET)
        return await frames_to_pause(s, [ECHO] * 15)  # the echo of the loud word, while the quiet chunk plays

    assert asyncio.run(go()) is None  # was 7 frames: compared with the quiet chunk, the echo passed for the caller


def test_a_caller_over_the_agent_pauses_it_as_fast_as_before_even_if_their_first_syllable_is_quiet():
    """200 ms of speech pauses playback, 7 frames of 32 ms, as before. A first syllable quieter than the agent's last loud
    word, as a caller's often is, still counts: only a part of the 200 ms must be louder than any echo could be."""
    async def go(levels):
        s = speaking()
        await acknowledge(s, *LOUD_THEN_QUIET)
        return await frames_to_pause(s, levels)

    assert asyncio.run(go([CALLER] * 7)) == 7
    assert asyncio.run(go([ECHO + 4] + [CALLER] * 6)) == 7


def test_the_echo_is_held_back_while_the_next_sentence_is_still_being_synthesised():
    """Every chunk sent so far has played and the next sentence is not ready: nothing is playing, but the echo of the last
    word is still on its way. The check used to have no level to compare with then, and let everything through."""
    async def go():
        s = speaking()
        s.speech.chunks = s.speech.chunks[:1]
        await acknowledge(s, {"type": "playing", "chunk": 1}, {"type": "played", "chunk": 1, "samples": 3200})
        return await frames_to_pause(s, [ECHO] * 15)

    assert asyncio.run(go()) is None


def test_once_the_echo_window_has_passed_a_quiet_caller_over_a_quiet_stretch_is_heard():
    async def go():
        s = speaking(Settings(echo_window_ms=60))
        await acknowledge(s, *LOUD_THEN_QUIET)
        await asyncio.sleep(0.1)
        await acknowledge(s, {"type": "played", "chunk": 2, "samples": 2000})
        return await frames_to_pause(s, [ECHO] * 15)  # far louder than the quiet chunk now playing, and nothing loud before

    assert asyncio.run(go()) == 7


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


need = pytest.mark.skipif(not all((MODELS / f).exists() for f in ("silero_vad.onnx", "en_GB-alan-medium.onnx", "en_US-lessac-medium.onnx",
                                                                    "whisper")),
                          reason="model files not fetched: run `voice-desk models fetch`")


@need
def test_on_the_real_engines_the_echo_does_not_stop_the_greeting_and_the_caller_still_stops_the_agent():
    """The two echo calls of calls.yaml, through Silero VAD, Whisper base.en and Piper, with the rule-based agent."""
    from voice_desk.harness import PiperVoice, local_engines

    engines = local_engines("silence+text", "base.en", MODELS)
    voice = PiperVoice(MODELS / "en_GB-alan-medium.onnx")
    for call in echo_calls():
        r = asyncio.run(run_call(call, policy_agent(0.4), engines, voice=voice))
        greeting = r["turns"][0]
        assert not greeting.get("interrupted"), (call.name, greeting.get("heard"), r["interruptions"])
        assert r["false_stops"] == 0, (call.name, r["interruptions"])
        assert r["completed"], call.name
        if any(s.kind == "interrupt" for s in call.steps):
            assert r["missed_barge_ins"] == 0 and len(r["interrupt_ms"]) == 1, (call.name, r["interruptions"])
