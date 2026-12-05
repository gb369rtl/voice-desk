"""Scripted test calls: a simulated caller and phone, run against a real call session in real time.

The caller speaks lines into the session one 32 ms frame at a time, with background noise,
the echo of the agent's own voice, coughs, backchannels and pauses in the middle of a
sentence. The phone plays the agent's audio in real time, acknowledges playback, and
pauses, resumes or drops audio when told to. Times are taken where the caller is:

- time to first audio: from the caller's last speech sample (the acoustic end of the
  turn, known exactly because the harness made the audio) to the moment the phone starts
  playing the agent's first audio chunk;
- interruption to silence: from the first sample of the caller's interrupting speech to
  the moment the phone stops playing.

The caller answers read-backs truthfully: it confirms a number read back correctly, and
corrects one that was misheard. Network time is not included: the phone and the server
share a process, which RESULTS.md states.
"""

from __future__ import annotations

import asyncio
import random
import re
import struct
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .agent import Agent
from .audio import FRAME, FRAME_MS, SAMPLE_RATE, float_to_pcm16, resample
from .call import CallSession, Engines, Settings
from .desk import Desk, digits_in, spell
from .engines.asr import ScriptedAsr, Spoken, digit_mishear
from .engines.tts import voice_like
from .store import Store

CALLER_PITCH = 120.0


def _speech_rms() -> float:
    sample = voice_like("where is my order please it is four four seven one", SAMPLE_RATE, CALLER_PITCH)
    active = sample[np.abs(sample) > 1e-4]  # the RMS of speech while it is sounding, as SNR is usually defined
    return float(np.sqrt(np.mean(active ** 2)))


SPEECH_RMS = _speech_rms()


class ToneVoice:
    """The stand-in caller: a voice-like buzz whose length follows the words."""

    name = "tone"
    rms = SPEECH_RMS

    def audio(self, text: str) -> np.ndarray:
        a = voice_like(text, SAMPLE_RATE, CALLER_PITCH)
        return a[: max(len(a) - int(SAMPLE_RATE * 0.07), 1)]  # drop the trailing gap: speech ends at the last word


class PiperVoice:
    """A real synthetic caller: a Piper voice, resampled to 16 kHz and trimmed, so the end of the audio is the end of speech."""

    def __init__(self, path: str | Path):
        from .engines.tts import PiperTts

        self.tts = PiperTts(path)
        self.name = f"piper:{Path(path).stem}"
        self.cache: dict[str, np.ndarray] = {}
        sample = self.audio("where is my order please it is four four seven one")
        active = sample[np.abs(sample) > 1e-3]
        self.rms = float(np.sqrt(np.mean(active ** 2)))

    def audio(self, text: str) -> np.ndarray:
        if text not in self.cache:
            from .audio import resample

            chunks = list(self.tts.synthesize(text))
            a = resample(np.concatenate([c.audio for c in chunks]), chunks[0].rate, SAMPLE_RATE)
            loud = np.flatnonzero(np.abs(a) > 0.02 * np.abs(a).max())
            self.cache[text] = a[loud[0]: loud[-1] + 1] if len(loud) else a
        return self.cache[text]


@dataclass
class Step:
    kind: str  # say | interrupt | backchannel | cough
    text: str = ""
    after_ms: float = 0.0  # for interrupt, backchannel and cough: agent audio heard before it happens
    pause_after_word: int | None = None  # say: stop for pause_ms after this many words (a pause mid-sentence)
    pause_ms: float = 0.0


@dataclass
class TestCall:
    __test__ = False  # not a pytest test class

    name: str
    steps: list[Step]
    order: str | None = None  # the order number the caller means (the truth read-backs are checked against)
    noise_snr_db: float | None = None
    noise: str = "white"  # white | babble | tv | street (noise.py), at noise_snr_db against the caller's speech
    echo_gain: float = 0.0  # what is left of the agent's voice in the microphone after echo cancellation
    echo_delay_ms: float = 0.0  # the echo path: the agent's voice reaches the microphone this long after the phone plays it
    mishear_rate: float = 0.0
    tool_latency_s: float = 0.0
    failing: list[str] = field(default_factory=list)
    expect: str = "answered"  # answered | transferred
    seed: int = 0
    means: str | None = None  # for a name or date read back: what the caller actually said (confirmed if the read-back has it)
    expect_said: str | None = None  # completed only if the agent says this; "a | b" accepts any of the forms


def load_calls(path: str | Path) -> list[TestCall]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    calls = []
    for c in data["calls"]:
        steps = [Step(**s) for s in c.pop("steps")]
        calls.append(TestCall(steps=steps, **c))
    return calls


@dataclass
class PhoneChunk:
    id: int
    audio: np.ndarray  # resampled to 16 kHz for the echo path
    samples: int  # at the chunk's own rate
    rate: int
    played: int = 0


class Phone:
    """Plays what the session sends, in real time, and acknowledges it."""

    def __init__(self):
        self.queue: list[PhoneChunk] = []
        self.paused = False
        self.events: list[tuple[float, str, Any]] = []
        self.session: CallSession | None = None
        self.started_chunk: set[int] = set()
        self.last_tick = time.perf_counter()
        self.heard_started: list[float] = []  # times the phone started playing a new stretch of agent speech
        self.silenced_at: list[float] = []
        self.spoken_text: list[str] = []
        self.ended: str | None = None
        self.last_sentence = ""
        self.listening = asyncio.Event()
        self.new_stretch = False  # the session said a new stretch of speech is coming

    async def receive(self, msg: Any) -> None:
        now = time.perf_counter()
        if isinstance(msg, (bytes, bytearray)):
            cid, rate = struct.unpack("<II", msg[:8])
            pcm = np.frombuffer(msg[8:], dtype="<i2").astype(np.float32) / 32768.0
            self.queue.append(PhoneChunk(cid, resample(pcm, rate, SAMPLE_RATE), len(pcm), rate))
            self.listening.clear()
            return
        kind = msg["type"]
        self.events.append((now, kind, msg))
        if kind == "pause":
            self.paused = True
            self.silenced_at.append(now)
        elif kind == "resume":
            self.paused = False
        elif kind == "stop":
            self.queue.clear()
            self.paused = False
            if not self.silenced_at or self.silenced_at[-1] < now - 5:
                self.silenced_at.append(now)
        elif kind == "sentence":
            self.spoken_text.append(msg["text"])
            self.last_sentence = msg["text"]
        elif kind == "speaking":
            self.new_stretch = True
        elif kind == "listening":
            self.listening.set()
        elif kind == "end":
            self.ended = msg.get("how")
            self.listening.set()

    @property
    def playing(self) -> bool:
        return bool(self.queue) and not self.paused

    async def tick(self) -> np.ndarray:
        """Advance playback by the time since the last tick; return the 16 kHz audio played (for the echo path)."""
        now = time.perf_counter()
        elapsed = now - self.last_tick
        self.last_tick = now
        out: list[np.ndarray] = []
        while self.queue and not self.paused and elapsed > 0:
            c = self.queue[0]
            if c.id not in self.started_chunk:
                self.started_chunk.add(c.id)
                if self.new_stretch:
                    self.heard_started.append(now)
                    self.new_stretch = False
                await self.session.on_control({"type": "playing", "chunk": c.id})
            take = min(int(elapsed * c.rate), c.samples - c.played)
            lo = int(c.played * SAMPLE_RATE / c.rate)
            c.played += take
            hi = int(c.played * SAMPLE_RATE / c.rate)
            out.append(c.audio[lo:hi])
            elapsed -= take / c.rate
            if c.played >= c.samples:
                self.queue.pop(0)
                await self.session.on_control({"type": "played", "chunk": c.id, "samples": c.samples})
            else:
                await self.session.on_control({"type": "played", "chunk": c.id, "samples": c.played})
                break
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


class Caller:
    """Speaks the call's lines into the session, frame by frame, and records what happened."""

    def __init__(self, call: TestCall, session: CallSession, phone: Phone, asr, voice=None, noise=None):
        self.call, self.session, self.phone, self.asr = call, session, phone, asr
        self.noise = noise  # a NoiseSource for the call's kind of noise; None for white noise
        self.voice = voice or ToneVoice()
        self.said: list[str] = []
        self.rng = np.random.default_rng(call.seed)
        self.pos = 0  # samples sent
        self.echo_buffer = np.zeros(0, dtype=np.float32)
        self.echo_path = np.zeros(int(SAMPLE_RATE * call.echo_delay_ms / 1000), dtype=np.float32)  # played, not yet in the microphone
        self.heard_upto = 0
        self.stops_caused = 0  # stops an interrupt step caused; every other stop is a false stop
        self.results: dict[str, Any] = {"ttfa_ms": [], "interrupt_ms": [], "missed_barge_ins": 0, "false_stops": 0,
                                        "false_pauses": 0, "steps": []}

    async def frame(self, speech: np.ndarray | None = None) -> None:
        """Send one frame, in real time: caller speech, plus noise and echo."""
        played = await self.phone.tick()
        self.echo_buffer = np.concatenate([self.echo_buffer, played])
        mic = np.zeros(FRAME, dtype=np.float32)
        if speech is not None:
            mic[: len(speech)] += speech[:FRAME]
        if self.call.echo_gain:
            out = np.zeros(FRAME, dtype=np.float32)  # what the speaker gave out during this frame
            out[: min(len(self.echo_buffer), FRAME)] = self.echo_buffer[:FRAME]
            line = np.concatenate([self.echo_path, out])  # and the echo path delays it on its way to the microphone
            mic += line[:FRAME] * self.call.echo_gain
            self.echo_path = line[FRAME:]
        self.echo_buffer = self.echo_buffer[FRAME:] if len(self.echo_buffer) > FRAME else np.zeros(0, dtype=np.float32)
        if self.call.noise_snr_db is not None:
            level = self.voice.rms * 10 ** (-self.call.noise_snr_db / 20)  # SNR against the caller's speech level, as RMS
            mic += (self.rng.normal(0, level, FRAME) if self.noise is None else self.noise.next(FRAME) * level).astype(np.float32)
        await self.session.on_audio(float_to_pcm16(mic))
        self.pos += FRAME
        await asyncio.sleep(max(0.0, self.next_due - time.perf_counter()))
        self.next_due += FRAME_MS / 1000

    async def speak(self, text: str, pause_after_word: int | None = None, pause_ms: float = 0.0) -> float:
        """Say a line. Returns the wall-clock time of its last speech sample."""
        words = text.split()
        parts = [words] if pause_after_word is None else [words[:pause_after_word], words[pause_after_word:]]
        end_time = time.perf_counter()
        for i, part in enumerate(parts):
            audio = self.voice.audio(" ".join(part))
            self.said.append(" ".join(part))
            if isinstance(self.asr, ScriptedAsr):
                self.asr.timeline.append(Spoken(" ".join(part), self.pos, self.pos + len(audio)))
            for f in range(0, len(audio), FRAME):
                await self.frame(audio[f:f + FRAME])
            end_time = time.perf_counter()
            if i == 0 and len(parts) > 1:
                for _ in range(int(pause_ms / FRAME_MS)):
                    await self.frame()
        return end_time

    async def idle(self, ms: float) -> None:
        for _ in range(int(ms / FRAME_MS)):
            await self.frame()

    async def wait_for_agent(self, timeout_s: float = 30.0) -> None:
        """Keep the line open (silence, noise, echo) until the agent has finished speaking."""
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline and not self.phone.ended:
            await self.frame()
            if self.session.state == "idle" and not self.phone.queue:
                return

    async def wait_for_audio(self, heard_ms: float, timeout_s: float = 20.0) -> bool:
        """Keep the line open until the agent's current answer has been playing for heard_ms."""
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline and not self.phone.ended:
            await self.frame()
            if self.phone.playing and self.phone.heard_started and (time.perf_counter() - self.phone.heard_started[-1]) * 1000 >= heard_ms:
                return True
        return False

    async def wait_for_turn_text(self, timeout_s: float = 30.0) -> None:
        """Keep the line open until the agent has finished writing this answer (it may still be playing)."""
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline and not self.phone.ended:
            task, speech = self.session.agent_task, self.session.speech
            written = task is None or task.done()
            spoken = speech is None or speech.done_synth  # every sentence has been synthesised and announced
            if self.session.state != "agent" or (written and spoken):
                return
            await self.frame()

    async def _first_audio(self, speech_end: float) -> None:
        """Wait for the agent's answer to start playing; record the time from the end of speech."""
        n = len(self.phone.heard_started)
        deadline = time.perf_counter() + 30
        while time.perf_counter() < deadline and not self.phone.ended:
            await self.frame()
            if len(self.phone.heard_started) > n:
                self.results["ttfa_ms"].append(round((self.phone.heard_started[n] - speech_end) * 1000, 1))
                return

    async def respond_to_answer(self, overlap_next: bool) -> None:
        """After the caller has spoken: answer read-backs truthfully, then either let the answer play out,
        or return while it is still playing, if the next step talks over it."""
        while not self.phone.ended:
            await self.wait_for_turn_text()
            recent = self.phone.spoken_text[self.heard_upto:]
            # The desk's own read-back ("Just to check, ..."), or a model asking in its own words ("... 4471. Is that correct?").
            line = next((x for x in reversed(recent) if "just to check" in x.lower() or (digits_in(x) and x.rstrip().endswith("?"))), "")
            if not line or not (self.call.order or self.call.means):
                break
            self.heard_upto = len(self.phone.spoken_text)
            await self.wait_for_agent()  # a read-back is a question: hear it out, then answer
            await self.idle(300)
            if self.call.order and digits_in(line):
                reply = "Yes, that's right." if digits_in(line) == self.call.order else f"No, it's {spell(self.call.order)}."
            else:
                reply = "Yes, that's right." if (self.call.means or "").lower() in line.lower() else f"No, it's {self.call.means}."
            self.results["steps"].append({"readback": line, "reply": reply})
            end = await self.speak(reply)
            await self._first_audio(end)
        self.heard_upto = len(self.phone.spoken_text)
        if not overlap_next:
            await self.wait_for_agent()

    def stops(self) -> int:
        return sum(1 for _, k, _ in self.phone.events if k == "stop")

    async def run(self) -> dict[str, Any]:
        # The line opens now, so the phone starts playing the greeting now. Before 2026-11-28 the phone's clock ran from
        # its creation, so its first tick played at once all the greeting the session had taken to synthesise, and the
        # greeting's echo reached the microphone that much late (100 to 150 ms on the Linux server): an echo delay that
        # depended on the machine's speed, and that no other answer had. The echo path's delay is now the call's own.
        self.next_due = self.phone.last_tick = time.perf_counter()
        await self.wait_for_agent()  # the greeting
        steps = self.call.steps
        for i, step in enumerate(steps):
            if self.phone.ended:
                break
            overlap_next = i + 1 < len(steps) and steps[i + 1].kind in ("interrupt", "backchannel", "cough")
            if step.kind == "say":
                await self.idle(400)
                end = await self.speak(step.text, step.pause_after_word, step.pause_ms)
                await self._first_audio(end)
                await self.respond_to_answer(overlap_next)
            elif step.kind == "interrupt":
                if not await self.wait_for_audio(step.after_ms):
                    self.results["steps"].append({"interrupt": "the agent was not speaking"})
                    self.results["missed_barge_ins"] += 1
                    continue
                onset = time.perf_counter()
                n_silenced = len(self.phone.silenced_at)
                stops_before = self.stops()
                end = await self.speak(step.text)
                silenced = [t for t in self.phone.silenced_at[n_silenced:] if t >= onset]
                if silenced:
                    self.results["interrupt_ms"].append(round((silenced[0] - onset) * 1000, 1))
                else:
                    self.results["missed_barge_ins"] += 1
                await self._first_audio(end)
                if self.stops() > stops_before:
                    self.stops_caused += 1  # the one stop this interruption was meant to cause
                await self.respond_to_answer(overlap_next)
            elif step.kind in ("backchannel", "cough"):
                if not await self.wait_for_audio(step.after_ms):
                    continue
                pauses_before = len(self.phone.silenced_at)
                if step.kind == "cough":
                    burst = self.rng.normal(0, 0.25, int(SAMPLE_RATE * 0.15)).astype(np.float32)
                    for f in range(0, len(burst), FRAME):
                        await self.frame(burst[f:f + FRAME])
                else:
                    await self.speak(step.text or "uh-huh")
                await self.idle(1200)
                if len(self.phone.silenced_at) > pauses_before:
                    self.results["false_pauses"] += 1
                if not overlap_next:
                    await self.wait_for_agent()
        if not self.phone.ended:
            await self.session.on_control({"type": "hangup"})
        # A false stop is any stop no interruption caused: after a cough or a backchannel, and also the agent's own echo,
        # which until 2026-11-28 the count left out (it stopped the greeting in 7 of 8 echo calls on 2026-11-27, unseen).
        self.results["false_stops"] = self.stops() - self.stops_caused
        return self.results


async def run_call(call: TestCall, agent_factory, engines_factory, settings: Settings | None = None, store: Store | None = None,
                   voice=None, noise=None) -> dict[str, Any]:
    asr = ScriptedAsr(mishear=digit_mishear(call.mishear_rate, call.seed) if call.mishear_rate else None)
    engines = engines_factory(asr)  # a real engine set ignores the scripted recogniser
    desk = Desk(latency_s=call.tool_latency_s, failing=set(call.failing))
    agent = agent_factory(desk)
    phone = Phone()
    session = CallSession(f"{call.name}-{uuid.uuid4().hex[:6]}", engines, agent, phone.receive, store or Store(), settings,
                          source="test call")
    phone.session = session
    caller = Caller(call, session, phone, engines.asr, voice, noise)
    await session.start()
    results = await caller.run()
    await asyncio.sleep(0.05)
    await session.close("caller hung up")
    looked_up = [t["arguments"].get("order_id") for turn in session.metrics["turns"] for t in turn.get("tools", [])
                 if t["tool"] == "lookup_order" and t["status"] == "ok"]
    if isinstance(engines.asr, ScriptedAsr):
        misheard = [i for i, s in enumerate(asr.timeline) if asr.heard.get(i, s.text) != s.text and digits_in(s.text)]
    else:  # a real recogniser: a transcript holding a number the caller never said is a mishearing
        said = {d for line in caller.said if (d := digits_in(line))}
        misheard = [t["caller"] for t in session.metrics["turns"] if (d := digits_in(t.get("caller") or "")) and d not in said]
    spoken = " ".join(phone.spoken_text).lower()
    if call.expect == "transferred":
        completed = session.ended == "transferred" or (phone.ended == "transferred")
    else:
        completed = (phone.ended != "transferred" and (call.order is None or (call.order in looked_up and spell(call.order) in spoken))
                     and (call.expect_said is None or any(form.strip().lower() in spoken for form in call.expect_said.split("|"))))
    return {
        "call": call.name, "engines": engines.describe(), **results,
        "false_cutoffs": session.metrics["false_cutoffs"], "false_interruptions_resumed": session.metrics["false_interruptions"],
        "claims_blocked": session.metrics["claims_blocked"],
        "interruptions": session.metrics["interruptions"],
        "numbers_misheard": len(misheard), "wrong_numbers_acted_on": sum(1 for x in looked_up if call.order and x != call.order),
        "looked_up": looked_up, "completed": completed, "ended": session.ended,
        "turns": [{k: v for k, v in t.items() if k in ("turn", "caller", "agent", "stages", "interrupted", "heard", "heard_in_history", "cut_off", "stop")}
                  for t in session.metrics["turns"]],
    }


def scripted_engines(tts_first_audio_ms: float = 0.0, turn=None):
    from .engines.tts import ToneTts
    from .engines.turn import SilenceTextPolicy
    from .engines.vad import EnergyVad

    def make(asr: ScriptedAsr) -> Engines:
        return Engines(EnergyVad(), asr, ToneTts(first_audio_ms=tts_first_audio_ms), turn() if callable(turn) else (turn or SilenceTextPolicy()))

    return make


def local_engines(turn: str = "silence+text", whisper: str = "base.en", models: str | Path = "models", threads: int | None = None,
                  denoise: str | None = None):
    """Silero VAD, faster-whisper on the CPU (int8), Piper and the chosen end-of-turn policy. The heavy models are
    loaded once and shared by every call; the voice detector, the noise suppressor (`denoise="dtln"`, engines/denoise.py)
    and the turn policy are new for each call. `threads` caps Whisper's and Piper's CPU threads (None: the libraries'
    defaults)."""
    from .engines.asr import FasterWhisperAsr
    from .engines.denoise import DtlnDenoiser
    from .engines.tts import PiperTts
    from .engines.turn import SilencePolicy, SilenceTextPolicy, SmartTurnPolicy
    from .engines.vad import SileroVad

    from .models import WHISPER_REVISIONS, whisper_present

    models = Path(models)
    asr = FasterWhisperAsr(whisper, device="cpu", compute_type="int8", download_root=str(models / "whisper"),
                           local_files_only=whisper_present(models, whisper), cpu_threads=threads or 0,  # no network call when the model is here
                           revision=WHISPER_REVISIONS.get(whisper))
    tts = PiperTts(models / "en_US-lessac-medium.onnx", threads=threads)
    smart = SmartTurnPolicy(models / "smart-turn-v3.onnx") if turn == "smart-turn" else None

    def make(_scripted) -> Engines:
        policy = smart if smart is not None else (SilencePolicy(600) if turn == "silence" else SilenceTextPolicy())
        denoiser = DtlnDenoiser(models / "dtln_model_1.onnx", models / "dtln_model_2.onnx") if denoise == "dtln" else None
        return Engines(SileroVad(models / "silero_vad.onnx"), asr, tts, policy, denoiser)

    return make


def policy_agent(first_text_delay: float = 0.0):
    from .policy import policy_llm

    def make(desk: Desk) -> Agent:
        return Agent(policy_llm(first_text_delay=first_text_delay), desk)

    return make


__all__ = ["Caller", "Phone", "PiperVoice", "Step", "TestCall", "ToneVoice", "load_calls", "local_engines", "policy_agent", "random", "re",
           "run_call", "scripted_engines"]
