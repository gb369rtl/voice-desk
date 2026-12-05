"""One call: audio in, turns detected, the agent answering in speech, and barge-in.

The session runs on the event loop. Heavy work (speech recognition, the model, speech
synthesis) runs in worker threads, so a frame of caller audio is never kept waiting.

Barge-in, in two steps (pause first, discard later):
1. While the agent's audio is playing, `barge_in_ms` of caller speech pauses playback at
   once ("pause"). This is the interruption-to-silence time. Speech here has passed a
   double-talk check against the agent's own echo, and some of it must be louder than any
   echo of the last half second's audio could be (`_echo_reference_db`).
2. If what the caller says turns out to be words (and not only "uh-huh"), or they keep
   talking for `confirm_ms`, the interruption is confirmed: the rest of the answer is
   dropped ("stop"), the model's stream is cancelled, the history keeps only what was
   heard, and the caller's speech becomes the start of their next turn. If it was a
   cough or a backchannel, playback resumes where it paused ("resume").

Messages to the client: JSON for control, and binary audio frames of
[uint32 chunk id][uint32 sample rate][PCM16 mono]. The client acknowledges playback with
{"type": "playing", "chunk": n} and {"type": "played", "chunk": n, "samples": k}. Each
"listening" message carries the turn's stage timings, and with a model, "spend" says what
the call has cost so far.

Limits (public mode sets them; a console on localhost has none): a call ends with TIME_UP
after `max_call_s`, a caller turn of speech ends after `max_turn_s`, and a call whose model
requests pass the agent's spending cap ends with OVER_CAP.
"""

from __future__ import annotations

import asyncio
import json
import re
import struct
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .agent import PERSON, Agent
from .audio import FRAME, FRAME_MS, SAMPLE_RATE, float_to_pcm16, pcm16_to_float, rms_dbfs
from .engines.asr import Asr, Transcript
from .engines.denoise import Denoiser
from .engines.tts import Tts
from .engines.turn import TurnCheck, TurnPolicy
from .engines.vad import Vad
from .desk import speakable
from .sentences import SentenceSplitter
from .store import Store

# Sounds that keep a conversation going without taking the turn. Whisper writes a spoken "uh-huh" in several ways,
# "aha" among them (the real-engine test calls of 2026-11-25 stopped an answer on exactly that), and "mm-hm" as "MMHM"
# (an offline check on 2026-11-27). "Mm-mm" and "uh-uh" mean no, and "no", "wait" or anything else stops the answer.
# "Alright" too: Whisper writes a spoken "right" as "Alright." on some runs (seen in the test suite on 2026-11-27).
BACKCHANNEL = re.compile(r"^(?:\s*(?:uh[- ]?huh|u[mh]-?hm+|m+\.?[- ]?h+\.?m+|m{2,}|h+m+|a-?ha|ah ha|okay|ok|yeah|yep|yes|al+ ?right|right|sure|got it|"
                         r"i see|ah|oh)[.,!?\u2026]*)+\s*$", re.IGNORECASE)
# The greeting says plainly that the caller is talking to an AI: 71% of consumers want to know (Five9, 2026-06), and
# California AB 1609 requires it, spoken on a phone line, from 2027-01-01. If the caller cuts in before that part has
# played, the next answer opens with it, until it has been heard in full once.
GREETING = "Hi, you're through to the support desk. I'm an AI assistant, and you can ask for a person at any time. How can I help?"
DISCLOSED_AT = GREETING.index("I'm an AI assistant,") + len("I'm an AI assistant,")  # heard once this much has played
DISCLOSE_AGAIN = "So you know, I'm an AI assistant, not a person. "
REPEAT = "Sorry, I didn't catch that. Could you say it again?"
STILL_THERE = "Are you still there?"
GOODBYE = "I'll end the call now. Goodbye."
TIME_UP = "We've reached the time limit for calls on this desk, so I'll end the call here. Thanks for calling. Goodbye."
OVER_CAP = "This call has reached the spending cap set for your key, so I'll end it here. Goodbye."


@dataclass
class Settings:
    vad_threshold: float = 0.5
    start_ms: float = 96  # speech needed to open a caller turn
    pre_roll_ms: float = 300  # audio kept from before speech was detected
    barge_in_ms: float = 200  # speech during playback needed to pause it
    gap_ms: float = 160  # a gap shorter than this, between words, does not reset the count
    echo_margin_db: float = 15  # while the agent plays, the caller must be within this of its level to count
    echo_window_ms: float = 500  # the echo comes back up to this long after its audio played
    clear_of_echo_ms: float = 96  # of the speech that pauses playback, this much must be louder than any echo in the window
    confirm_ms: float = 700  # speech that confirms a barge-in even before any words are recognised
    resume_after_ms: float = 400  # silence after a pause with no words: a false interruption, so resume
    partial_every_ms: float = 300
    min_confidence: float = 0.4
    silence_prompt_s: float = 8.0
    end_after_prompt_s: float = 8.0
    false_starts_to_raise: int = 3  # this many sounds with no words raise the detection threshold for the call
    raised_threshold: float = 0.75
    max_call_s: float | None = None  # the call ends with TIME_UP after this long (public mode)
    max_turn_s: float | None = None  # a caller turn of speech ends after this long (public mode)
    mask: bool = False  # names and numbers masked in what is stored (privacy.py); serve turns it on, public mode always
    retention_days: float | None = None  # 0: nothing of the call is kept once it ends; more: the server deletes older calls
    consent_line: str | None = None  # said after the AI disclosure in the greeting, and again if the caller cut it short


@dataclass
class Engines:
    vad: Vad
    asr: Asr
    tts: Tts
    turn: TurnPolicy
    denoise: Denoiser | None = None  # noise suppression on the microphone before the voice detector and the recogniser (opt-in)

    def describe(self) -> dict[str, str]:
        names = {"vad": self.vad.name, "asr": self.asr.name, "tts": self.tts.name, "turn": self.turn.name}
        if self.denoise is not None:
            names["denoise"] = self.denoise.name
        return names


@dataclass
class SentChunk:
    id: int
    samples: int
    rate: int
    chars: tuple[int, int]  # the span of the turn's spoken text this chunk carries
    sent_at: float
    played: int = 0
    level_db: float = -120.0  # the chunk's loudness, for telling the caller from the agent's own echo


@dataclass
class Speech:
    """One stretch of agent speech (a turn's answer, or a fixed line)."""

    turn: int
    interruptible: bool = True
    chunks: list[SentChunk] = field(default_factory=list)
    text: str = ""
    done_synth: bool = False
    first_audio_at: float | None = None

    def heard_chars(self) -> int:
        heard = 0
        for c in self.chunks:
            if c.played >= c.samples:
                heard = c.chars[1]
            elif c.played > 0:
                heard = c.chars[0] + int((c.chars[1] - c.chars[0]) * c.played / max(c.samples, 1))
                break
            else:
                break
        return heard

    def finished(self) -> bool:
        return self.done_synth and all(c.played >= c.samples for c in self.chunks)

    def playing_level_db(self) -> float | None:
        """The loudness of the chunk the phone is playing now, from its acknowledgements."""
        for c in self.chunks:
            if c.played < c.samples:
                return c.level_db if c.played > 0 or c is self.chunks[0] else None
        return None


class CallSession:
    def __init__(self, call_id: str, engines: Engines, agent: Agent, send: Callable[[Any], Awaitable[None]], store: Store | None = None,
                 settings: Settings | None = None, source: str = "console",
                 on_end: Callable[[CallSession], Awaitable[None]] | None = None):
        self.id, self.engines, self.agent, self.send = call_id, engines, agent, send
        self.s = settings or Settings()
        self.store = store or Store()
        if self.s.mask:  # everything this call writes down is masked; the call itself hears it all
            from .privacy import MaskedStore, Masker

            self.store = MaskedStore(self.store, Masker(known=agent.identifiers))
        self.threshold = self.s.vad_threshold
        self.t0 = time.perf_counter()
        self.mic_pos = 0  # samples received
        self.history_audio: list[np.ndarray] = []  # the last few seconds, for pre-roll
        self.state = "idle"  # idle | caller | agent | ended
        self.turn = 0
        self.speech_ms = 0.0
        self.silence_ms = 0.0
        self.utterance: list[np.ndarray] = []
        self.utt_start = 0
        self.speech_end_at: float | None = None
        self.speech_end_sample = 0
        self.partial = Transcript("", 0.0)
        self.partials: list[str] = []
        self.last_partial_at = 0.0
        self.asr_busy = False
        self.speech: Speech | None = None
        self.chunk_ids = 0
        self.cancel = threading.Event()
        self.agent_task: asyncio.Task | None = None
        self.paused = False
        self.barge_ms = 0.0
        self.barge_onset: float | None = None
        self.barge_audio: list[np.ndarray] = []
        self.barge_onset_sample = 0
        self.barge_silence_ms = 0.0
        self.barge_clear_ms = 0.0  # of this barge-in's speech, how much was louder than any echo could be
        self.false_starts = 0
        self.last_activity = time.perf_counter()
        self.prompted = False
        self.ended: str | None = None
        self.metrics: dict[str, Any] = {"turns": [], "interruptions": [], "false_interruptions": 0, "false_cutoffs": 0,
                                        "claims_blocked": 0}
        self.store.start_call(call_id, engines.describe(), agent=getattr(agent.llm, "spec", None), source=source)
        agent.call_id = call_id  # the hand-off record names the call it came from
        self.idle_task: asyncio.Task | None = None
        self.fixup: asyncio.Task | None = None  # trimming or rolling back the agent's history; the next turn waits for it
        self.last_utterance: list[np.ndarray] = []
        self.last_utt_start = 0
        self.tail_audio: list[np.ndarray] = []  # audio after a turn was ended, until the agent speaks: a cut-off turn reopens with it
        self.pause_checked = False  # the end-of-turn model has been asked about this pause
        self.partial_job: tuple | None = None  # (future, audio end sample, utterance start) of the latest partial transcription
        self.ended_after: str | None = None
        self.end_after_line: str | None = None  # the call ends, so, once the line being said has played
        self.closing: str | None = None  # the call is ending (its time is up): its last line plays, nothing else happens
        self.on_end = on_end  # called as the call ends, before the caller is told
        self.disclosure: tuple[Speech, int] | None = None  # the speech that carries the AI disclosure, and how much must play
        self.played_levels: deque[tuple[float, float]] = deque()  # (when, level) of each chunk the phone said it was playing

    # ---- helpers -------------------------------------------------------------
    def now_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000

    async def emit(self, kind: str, **data: Any) -> None:
        await self.send({"type": kind, "t": round(self.now_ms(), 1), **data})

    def event(self, kind: str, detail: Any = None) -> None:
        self.store.event(self.id, self.now_ms(), kind, detail, turn=self.turn)

    def timing(self, stage: str, ms: float) -> None:
        self.store.timing(self.id, self.turn, stage, ms)
        self.metrics["turns"][-1]["stages"][stage] = round(ms, 1) if self.metrics["turns"] else None

    # ---- lifecycle -----------------------------------------------------------
    async def start(self) -> None:
        # What this call's log can say of itself: a call from before the claim check, or before masking, cannot.
        self.event("desk", {"claims_checked": True, "masked": self.s.mask, "retention_days": self.s.retention_days,
                            "consent_line": bool(self.s.consent_line)})
        greeting, heard_at = GREETING, DISCLOSED_AT
        if self.s.consent_line:  # after the disclosure: what is kept, and for how long; it counts as heard once it has played
            greeting = GREETING.replace("How can I help?", f"{self.s.consent_line} How can I help?")
            heard_at = greeting.index(self.s.consent_line) + len(self.s.consent_line)
        self.metrics["turns"].append({"turn": 0, "stages": {}, "caller": "", "agent": greeting})
        self.disclosure = (await self.say(greeting, interruptible=True), heard_at)
        self.idle_task = asyncio.create_task(self._watch_silence())

    async def close(self, how: str = "caller hung up") -> None:
        if self.ended:
            return
        self.ended = how
        self.state = "ended"
        self.cancel.set()
        if hasattr(self.agent, "close"):
            self.agent.close()  # a slot held for this caller's booking is let go
        if self.agent_task is not None:
            self.agent_task.cancel()
        if self.idle_task is not None:
            self.idle_task.cancel()
        self.store.end_call(self.id, how)
        self.event("end", how)
        if hasattr(self.store, "finish"):
            self.store.finish(self.id)  # masked again, with every name and number the call learned
        if self.on_end is not None:
            try:
                await self.on_end(self)
            except Exception as exc:  # the caller is still told the call ended
                self.event("on_end_failed", type(exc).__name__)
        if self.s.retention_days == 0:
            self.store.delete(self.id)  # nothing of the call is kept once it ends
        try:
            await self.emit("end", how=how)
        except Exception:
            pass

    # ---- input from the client -----------------------------------------------
    async def on_control(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        sp = self.speech
        if kind in ("played", "playing") and sp is not None:
            for c in sp.chunks:
                if c.id == msg.get("chunk"):
                    self.played_levels.append((time.perf_counter(), c.level_db))  # its echo may be in the microphone soon
                    if kind == "playing" and sp.first_audio_at is None:
                        sp.first_audio_at = time.perf_counter()
                        if self.speech_end_at is not None and sp.turn == self.turn and self.turn > 0:
                            self.timing("end_of_speech_to_first_audio_heard", (sp.first_audio_at - self.speech_end_at) * 1000)
                    if kind == "played":
                        c.played = max(c.played, int(msg.get("samples", c.samples)))
            if sp.finished() and self.state == "agent" and (self.agent_task is None or self.agent_task.done()):
                await self._agent_done()
        elif kind == "typing":  # the caller is typing a turn: they are still there
            self.last_activity = time.perf_counter()
        elif kind == "hangup":
            await self.close("caller hung up")
        elif self.closing:
            return  # the call is ending: only playback and hanging up count now
        elif kind == "typed":
            await self.typed_turn(str(msg.get("text", "")))
        elif kind == "keypad":  # digits keyed in on the console's keypad and sent with #, like a phone's keypad tones
            digits = str(msg.get("digits", ""))
            if re.fullmatch(r"[0-9]{1,24}", digits):
                await self.typed_turn(digits, keyed=True)

    async def typed_turn(self, text: str, keyed: bool = False) -> None:
        """A caller turn given as text (the console's stand-in mode, with no speech recogniser), or keyed in on the keypad."""
        if not text.strip() or self.state == "ended" or self.closing:
            return
        self.last_activity = time.perf_counter()
        self.prompted = False
        if self.state == "agent" and self.speech is not None and self.speech.chunks and not self.speech.finished():
            self.barge_audio = self.barge_audio or [np.zeros(FRAME, dtype=np.float32)]
            self.barge_onset_sample = self.mic_pos
            await self._barge_in_confirmed("typed")
        self.state = "agent"
        self.turn += 1
        self.speech = None
        self.metrics["turns"].append({"turn": self.turn, "stages": {}, "caller": text, "agent": "", "interrupted": False})
        self.store.turn(self.id, self.turn, caller_text=text)
        self.event("caller_turn", {"text": text, "confidence": 1.0, "typed": True, **({"keyed": True} if keyed else {})})
        await self.emit("final", text=text, confidence=1.0, turn=self.turn, typed=True, keyed=keyed)
        if self.fixup is not None:
            await self.fixup
        self.cancel = threading.Event()
        said = f"Keyed in on the keypad: {text}" if keyed else text  # what the model reads
        self.agent_task = asyncio.create_task(self._agent_turn(said, time.perf_counter(), keyed=text if keyed else None))

    async def on_audio(self, pcm: bytes) -> None:
        if self.state == "ended" or self.closing:
            return
        frame = pcm16_to_float(pcm)
        if len(frame) != FRAME:
            frame = np.pad(frame, (0, max(FRAME - len(frame), 0)))[:FRAME]
        if self.engines.denoise is not None:  # what everything below hears: the voice detector, the echo check, Whisper
            frame = self.engines.denoise.process(frame)
        self.mic_pos += FRAME
        self.history_audio.append(frame)
        del self.history_audio[: -int(SAMPLE_RATE * 2 / FRAME)]
        speech = self.engines.vad.prob(frame) >= self.threshold
        clear = speech  # louder than the echo of anything the agent played within the echo window could be
        if speech and self.state == "agent" and not self.paused and self.speech is not None:
            # Double-talk check (the Geigel detector's idea): while the agent's audio plays, a frame is the caller only
            # if it is within echo_margin_db of what is being played. Echo left after the browser's echo cancellation
            # is far quieter than that; a person talking over the agent is not. Because the echo comes back late, a
            # frame is also checked against the loudest audio played within the echo window, and playback pauses only
            # once some of the caller's speech has passed that check too (see _echo_reference_db).
            level = rms_dbfs(frame)
            playing = self.speech.playing_level_db()
            if playing is not None and level < playing - self.s.echo_margin_db:
                speech = False
            loudest = self._echo_reference_db()
            clear = speech and (loudest is None or level >= loudest - self.s.echo_margin_db)
        if self.state in ("idle", "caller"):
            await self._listen(frame, speech)
        elif self.state == "agent":
            if self.turn > 0 and (self.speech is None or not self.speech.chunks) and len(self.tail_audio) < 400:
                self.tail_audio.append(frame)
            await self._watch_barge_in(frame, speech, clear)

    # ---- the caller's turn ----------------------------------------------------
    async def _listen(self, frame: np.ndarray, speech: bool) -> None:
        if self.state == "idle":
            self.speech_ms = self.speech_ms + FRAME_MS if speech else 0.0
            if self.speech_ms >= self.s.start_ms:
                pre = int(self.s.pre_roll_ms / FRAME_MS)
                self._begin_turn(self.history_audio[-pre:], self.mic_pos - pre * FRAME)
            return
        self.utterance.append(frame)
        if self.s.max_turn_s is not None and len(self.utterance) * FRAME_MS >= self.s.max_turn_s * 1000:
            if self.speech_end_at is None:  # still talking: the turn ends here all the same
                self.speech_end_at, self.speech_end_sample = time.perf_counter(), self.mic_pos
            self.event("turn_too_long", self.s.max_turn_s)
            self._finish_turn()
            return
        if speech:
            self.silence_ms = 0.0
            self.speech_end_at = None
            self.last_activity = time.perf_counter()
        else:
            onset = self.speech_end_at is None
            if onset:
                self.speech_end_at = time.perf_counter() - FRAME_MS / 1000  # the frame before was the last with speech
                self.speech_end_sample = self.mic_pos - FRAME
            self.silence_ms += FRAME_MS
        now = time.perf_counter()
        due = (now - self.last_partial_at) * 1000 >= self.s.partial_every_ms and self.silence_ms < 400
        if not self.asr_busy and (due or (not speech and self.silence_ms == FRAME_MS)):  # and once as soon as the caller stops
            self.last_partial_at = now
            asyncio.create_task(self._run_partial())
        policy = self.engines.turn
        if speech:
            self.pause_checked = False  # a new pause will be judged afresh
        if self.silence_ms >= policy.min_silence_ms:
            if hasattr(policy, "session"):  # a model: ask once per pause, off the frame path
                if self.silence_ms >= getattr(policy, "fallback_ms", float("inf")):
                    self._finish_turn()
                elif not self.pause_checked:
                    self.pause_checked = True
                    check = TurnCheck(self.silence_ms, self.partial.text, np.concatenate(self.utterance))
                    asyncio.create_task(self._model_turn_check(policy, check, self.speech_end_at))
            elif policy.is_done(TurnCheck(self.silence_ms, self.partial.text, np.concatenate(self.utterance))):
                self._finish_turn()

    def _finish_turn(self) -> None:
        if self.state == "caller":
            self.state = "agent"  # stop collecting; the rest runs off the frame path
            asyncio.create_task(self._end_turn())

    async def _model_turn_check(self, policy, check: TurnCheck, pause_started: float | None) -> None:
        done = await asyncio.to_thread(policy.is_done, check)
        # The answer counts only if the caller is still in the same pause.
        if done and self.state == "caller" and self.speech_end_at is not None and self.speech_end_at == pause_started:
            self._finish_turn()

    def _begin_turn(self, pre: list[np.ndarray], start_sample: int) -> None:
        self.state = "caller"
        self.utterance = list(pre)
        self.utt_start = start_sample
        self.silence_ms = 0.0
        self.speech_end_at = None
        self.partial = Transcript("", 0.0)
        self.partials = []
        self.last_partial_at = time.perf_counter()
        self.prompted = False
        self.event("caller_starts")

    async def _run_partial(self) -> None:
        if not self.utterance or self.state != "caller":
            return
        self.asr_busy = True
        audio = np.concatenate(self.utterance)
        end_sample = self.utt_start + len(audio)
        try:
            self.partial_job = (asyncio.ensure_future(asyncio.to_thread(self.engines.asr.transcribe, audio, self.utt_start, False)), end_sample,
                                self.utt_start)
            t = await self.partial_job[0]
        finally:
            self.asr_busy = False
        if self.state != "caller":
            return
        self.partial = t
        self.partials.append(t.text)
        settled = _common_words(self.partials[-2:]) if len(self.partials) >= 2 else ""
        await self.emit("partial", text=t.text, settled=settled)

    async def _end_turn(self) -> None:
        if self.closing:
            return
        decided_at = time.perf_counter()
        audio = np.concatenate(self.utterance)
        self.last_utterance, self.last_utt_start = list(self.utterance), self.utt_start
        self.tail_audio = []
        self.turn += 1
        self.speech = None
        self.metrics["turns"].append({"turn": self.turn, "stages": {}, "caller": "", "agent": "", "interrupted": False})
        speech_end = self.speech_end_at or decided_at
        self.timing("endpoint_wait", (decided_at - speech_end) * 1000)
        t = time.perf_counter()
        job = self.partial_job
        if job is not None and job[2] == self.utt_start and job[1] >= self.speech_end_sample + FRAME:
            # The partial taken when the caller stopped already holds every word: use it (waiting if it is still running)
            # rather than transcribing the same audio again after the silence wait.
            final = await asyncio.shield(job[0])
            self.event("final_from_partial", {"waited_ms": round((time.perf_counter() - t) * 1000, 1)})
        else:
            final = await asyncio.to_thread(self.engines.asr.transcribe, audio, self.utt_start, True)
        self.partial_job = None
        self.timing("asr_final", (time.perf_counter() - t) * 1000)
        self.metrics["turns"][-1]["caller"] = final.text
        self.store.turn(self.id, self.turn, caller_text=final.text)
        await self.emit("final", text=final.text, confidence=round(final.confidence, 3), turn=self.turn)
        self.event("caller_turn", {"text": final.text, "confidence": final.confidence})
        if not final.text.strip():
            self.false_starts += 1
            self.event("false_start", self.false_starts)
            if self.false_starts >= self.s.false_starts_to_raise and self.threshold < self.s.raised_threshold:
                self.threshold = self.s.raised_threshold
                self.event("threshold_raised", self.threshold)
            self.state = "idle"
            self.speech_ms = 0.0
            return
        if final.confidence < self.s.min_confidence and not PERSON.search(final.text):  # an unsure "a person" still reaches one
            await self.say(REPEAT, turn=self.turn)
            return
        if self.fixup is not None:
            await self.fixup  # the previous turn's history is settled before the agent reads it
        if self.closing:
            return
        self.cancel = threading.Event()
        self.agent_task = asyncio.create_task(self._agent_turn(final.text, speech_end))

    # ---- the agent's turn -----------------------------------------------------
    def _disclosure_heard(self) -> bool:
        """Whether the caller has heard, in full, that they are talking to an AI."""
        if self.disclosure is None:
            return True
        speech, needed = self.disclosure
        if speech.heard_chars() >= needed:
            self.disclosure = None
            return True
        return False

    async def _agent_turn(self, text: str, speech_end: float, keyed: str | None = None) -> None:
        loop = asyncio.get_running_loop()
        pieces: asyncio.Queue[str | None] = asyncio.Queue()
        speech = self._new_speech(self.turn)
        started = time.perf_counter()
        first_text: list[float] = []
        preface = None
        if not self._disclosure_heard():  # the caller cut the greeting short: say it first, and count it once it has played
            preface = DISCLOSE_AGAIN + (f"{self.s.consent_line} " if self.s.consent_line else "")
            self.disclosure = (speech, len(preface.rstrip()))
            self.event("disclosure_again")

        def on_text(piece: str) -> None:
            loop.call_soon_threadsafe(pieces.put_nowait, piece)

        def on_first_text() -> None:  # the model's first words, not the fixed line said before them, nor its first checked sentence
            if not first_text:
                first_text.append(time.perf_counter())

        def on_tool(name: str, args: dict, phase: str) -> None:
            loop.call_soon_threadsafe(asyncio.ensure_future, self.emit("tool", name=name, arguments=args, phase=phase))

        if getattr(self.agent, "spend", None) is not None:
            self.agent.on_spend = lambda spent: loop.call_soon_threadsafe(asyncio.ensure_future, self.emit("spend", **spent))
        speaker = asyncio.create_task(self._speak_stream(speech, pieces, speech_end))
        result = None
        try:
            result = await asyncio.to_thread(self.agent.respond, text, on_text, on_tool, self.cancel, preface, keyed, on_first_text)
        except Exception as exc:  # the model or a tool broke: say so, and offer a person
            problem = describe_failure(exc)
            self.event("agent_error", problem)
            await self.emit("agent_error", message=problem)
            from .agent import TurnResult

            line = "Sorry, something went wrong on my side. Would you like me to pass you to a colleague?"
            self.agent.offered_person = True  # a "yes" now reaches a person without asking the model again
            if not first_text:
                first_text.append(time.perf_counter())
            pieces.put_nowait(line)  # directly: on_text would queue it after the end-of-answer marker below, and it would never be said
            result = TurnResult([line], "error")
        finally:
            spend = getattr(self.agent, "spend", None)
            if (spend is not None and spend.exceeded and not self.closing and self.ended_after is None
                    and (result is None or result.stop != "transfer")):
                # The call has spent the cap set for the key: say so, and end it once this answer has played.
                pieces.put_nowait((" " if speech.text and not speech.text.endswith(" ") else "") + OVER_CAP)
                speech.interruptible = False
                self.ended_after = "spending cap reached"
                self.event("spending_cap", spend.as_dict())
            pieces.put_nowait(None)
        if first_text:
            self.timing("llm_first_text", (first_text[0] - started) * 1000)
        for tool in result.tools:
            self.store.tool_call(self.id, self.turn, tool["tool"], tool["arguments"], tool.get("result"), tool.get("ms", 0), tool["status"])
        new_readbacks = self.agent.readback.log[self.agent.readback_before[2]:]  # what this turn did to the read-back
        if new_readbacks:
            self.store.turn(self.id, self.turn, readback=new_readbacks)
        for blocked in result.blocked:  # a sentence claimed an action no tool result backed: the caller heard the truth
            self.metrics["claims_blocked"] += 1
            self.event("claim_blocked", blocked)
            await self.emit("claim_blocked", turn=self.turn, **blocked)
        if result.offered_keypad:
            self.event("keypad_offered")
            await self.emit("keypad_offered", turn=self.turn)
        if result.handoff is not None:  # what the person taking the call gets: stored with the call, and shown live
            self.event("handoff", result.handoff)
            await self.emit("handoff", record=result.handoff)
        await speaker
        if self.closing:
            return  # the time ran out while the model was answering: its answer was dropped
        self.metrics["turns"][-1].update(agent="".join(result.spoken), stop=result.stop, tools=result.tools)
        self.store.turn(self.id, self.turn, agent_text="".join(result.spoken))
        if result.stop == "transfer":
            speech.interruptible = False
            self.ended_after = "transferred"
        if speech.finished() and self.state == "agent":
            await self._agent_done()

    def _new_speech(self, turn: int, interruptible: bool = True) -> Speech:
        self.speech = Speech(turn, interruptible)
        self.paused = False
        self.barge_ms = 0.0
        self.barge_onset = None
        return self.speech

    async def _speak_stream(self, speech: Speech, pieces: asyncio.Queue, speech_end: float | None) -> None:
        splitter = SentenceSplitter()
        spoken = ""
        offset = 0
        first_sentence_logged = False
        while True:
            piece = await pieces.get()
            sentences = splitter.flush() if piece is None else splitter.feed(piece)
            if piece is not None:
                spoken += piece
                speech.text = spoken
            for sentence in sentences:
                if self.cancel.is_set():
                    break
                start = spoken.find(sentence, offset)
                start = offset if start < 0 else start
                end = start + len(sentence)
                offset = end
                if not first_sentence_logged and speech_end is not None:
                    self.timing("first_sentence_ready", (time.perf_counter() - speech_end) * 1000)
                    first_sentence_logged = True
                await self._synthesize(speech, sentence, (start, end), speech_end)
            if piece is None:
                break
        speech.text = spoken
        speech.done_synth = True

    async def _synthesize(self, speech: Speech, sentence: str, chars: tuple[int, int], speech_end: float | None) -> None:
        t = time.perf_counter()
        said = speakable(sentence, self.agent.identifiers())  # order numbers digit by digit, whoever wrote the sentence
        chunks = await asyncio.to_thread(lambda: list(self.engines.tts.synthesize(said)))
        if not speech.chunks and speech_end is not None:
            self.timing("tts_first_audio", (time.perf_counter() - t) * 1000)
        if self.cancel.is_set() or self.speech is not speech:
            return
        total = sum(len(c.audio) for c in chunks) or 1
        done = 0
        for c in chunks:
            self.chunk_ids += 1
            lo = chars[0] + int((chars[1] - chars[0]) * done / total)
            done += len(c.audio)
            hi = chars[0] + int((chars[1] - chars[0]) * done / total)
            sent = SentChunk(self.chunk_ids, len(c.audio), c.rate, (lo, hi), time.perf_counter(), level_db=rms_dbfs(c.audio))
            speech.chunks.append(sent)
            if len(speech.chunks) == 1:
                if speech_end is not None:
                    self.timing("end_of_speech_to_first_audio_sent", (sent.sent_at - speech_end) * 1000)
                await self.emit("speaking", turn=speech.turn)
            await self.send(struct.pack("<II", sent.id, c.rate) + float_to_pcm16(c.audio))
        await self.emit("sentence", text=sentence, turn=speech.turn, chars=list(chars))

    async def say(self, text: str, turn: int | None = None, interruptible: bool = True) -> Speech:
        """Speak a fixed line (greeting, asking to repeat, a prompt) without the model. Returns its speech, to see what was heard."""
        self.state = "agent"
        self.cancel = threading.Event()
        speech = self._new_speech(self.turn if turn is None else turn, interruptible)
        self.event("line", {"text": text})
        q: asyncio.Queue = asyncio.Queue()
        q.put_nowait(text)
        q.put_nowait(None)
        await self._speak_stream(speech, q, None)
        self.agent_task = None
        if speech.finished():
            await self._agent_done()
        return speech

    async def _agent_done(self) -> None:
        """Everything the agent said this turn has been played."""
        sp = self.speech
        if sp is None or self.state != "agent":
            return
        self.state = "idle"
        self.speech_ms = 0.0
        self.last_activity = time.perf_counter()
        turn = self.metrics["turns"][-1] if self.metrics["turns"] else {}
        await self.emit("listening", turn=self.turn, stages=dict(turn.get("stages") or {}) if self.turn > 0 else {},
                        pauses=[i["pause_ms"] for i in self.metrics["interruptions"]])  # for the console's readouts
        if self.ended_after:
            await self.close(self.ended_after)
        elif self.end_after_line:
            await self.close(self.end_after_line)

    # ---- barge-in -------------------------------------------------------------
    def _echo_reference_db(self) -> float | None:
        """The loudest chunk the phone has played within the echo window, or the one it is playing now: the most the
        echo in the microphone can be the echo of.

        An echo reaches the microphone a little after the phone reports playing its audio: the browser's output and input
        buffering, and its acknowledgements every 100 ms. Compared only with the chunk playing at that instant, as before
        2026-11-28, the echo of a loud word met whatever followed it, often far quieter (a word's tail, the silence that
        closes a sentence, or nothing at all while the next sentence was being synthesised), passed for the caller, and
        stopped the agent. A Geigel detector compares with the loudest far-end level over the echo path's span for this
        reason. It is not the only test, though: a caller's quieter syllables, just after a loud word of the agent's, fall
        below it too, so it decides only whether a barge-in may pause playback (clear_of_echo_ms), not how fast it counts."""
        cutoff = time.perf_counter() - self.s.echo_window_ms / 1000
        while self.played_levels and self.played_levels[0][0] < cutoff:
            self.played_levels.popleft()
        levels = [level for _, level in self.played_levels]
        if self.speech is not None and (now := self.speech.playing_level_db()) is not None:
            levels.append(now)  # before its first acknowledgement, the first chunk of an answer
        return max(levels) if levels else None

    async def _watch_barge_in(self, frame: np.ndarray, speech: bool, clear: bool = True) -> None:
        sp = self.speech
        playing = sp is not None and sp.chunks and not sp.finished()
        if not playing and self.turn > 0 and (sp is None or not sp.chunks) and self.ended is None:
            # The agent has not started speaking yet. Speech now means the caller was not finished: the turn was cut off.
            self.barge_ms = self.barge_ms + FRAME_MS if speech else 0.0
            if self.barge_ms >= self.s.start_ms:
                await self._caller_continued()
            return
        if not playing or not sp.interruptible:
            self.barge_ms = self.barge_clear_ms = 0.0
            return
        if speech:
            if self.barge_onset is None:
                self.barge_onset = time.perf_counter() - FRAME_MS / 1000
                self.barge_onset_sample = self.mic_pos - FRAME
                self.barge_audio = self.history_audio[-int(self.s.pre_roll_ms / FRAME_MS):]
                self.barge_clear_ms = 0.0
            else:
                self.barge_audio.append(frame)
            self.barge_ms += FRAME_MS
            if clear:
                self.barge_clear_ms += FRAME_MS
            self.barge_silence_ms = 0.0
        elif self.barge_onset is not None:
            self.barge_audio.append(frame)
            self.barge_silence_ms += FRAME_MS
            if not self.paused and self.barge_silence_ms >= self.s.gap_ms:
                self.barge_ms = 0.0
                self.barge_onset = None  # it stopped before it counted: a click or a cough
        if not self.paused and self.barge_ms >= self.s.barge_in_ms and self.barge_clear_ms >= self.s.clear_of_echo_ms:
            self.paused = True
            await self.emit("pause")
            ms = (time.perf_counter() - self.barge_onset) * 1000
            self.event("barge_in_pause", {"ms": ms})
            self.metrics["interruptions"].append({"turn": self.turn, "pause_ms": round(ms, 1), "outcome": None})
            asyncio.create_task(self._confirm_barge_in())
        elif self.paused and self.barge_silence_ms >= self.s.resume_after_ms and not self.asr_busy:
            self.asr_busy = True  # claimed now, so the judgement is not scheduled twice
            asyncio.create_task(self._judge_barge_in(final=True, claimed=True))

    async def _confirm_barge_in(self) -> None:
        while self.paused and self.state == "agent":
            if self.barge_ms >= self.s.confirm_ms:
                await self._barge_in_confirmed("kept talking")
                return
            await self._judge_barge_in(final=False)
            await asyncio.sleep(0.1)

    async def _judge_barge_in(self, final: bool, claimed: bool = False) -> None:
        if not self.paused or not self.barge_audio or (self.asr_busy and not claimed):
            if claimed:
                self.asr_busy = False
            return
        self.asr_busy = True
        try:
            audio = np.concatenate(self.barge_audio)
            start = self.mic_pos - len(audio)  # barge_audio runs up to the latest frame
            t = await asyncio.to_thread(self.engines.asr.transcribe, audio, start, final)
        finally:
            self.asr_busy = False
        if not self.paused:
            return
        words = t.text.strip()
        if words and not BACKCHANNEL.match(words):
            await self._barge_in_confirmed(words)
        elif final:
            self.paused = False
            self.barge_ms = 0.0
            self.barge_onset = None
            self.metrics["false_interruptions"] += 1
            if self.metrics["interruptions"]:
                self.metrics["interruptions"][-1]["outcome"] = f"resumed ({words or 'no words'})"
            self.event("barge_in_resumed", words)
            await self.emit("resume")

    async def _barge_in_confirmed(self, why: str) -> None:
        sp = self.speech
        self.paused = False
        self.cancel.set()
        await self.emit("stop")
        heard = sp.heard_chars() if sp is not None else 0
        kept = sp.text[:heard] if sp is not None else ""
        if sp is not None and sp.turn == self.turn and self.turn > 0:
            self.fixup = asyncio.create_task(self._keep_heard_after(self.agent_task, heard))
        if self.metrics["interruptions"]:
            self.metrics["interruptions"][-1].update(outcome="stopped", why=why, heard_chars=heard)
        if self.metrics["turns"]:
            self.metrics["turns"][-1].update(interrupted=True, heard=kept)
        self.store.turn(self.id, self.turn, interrupted=1, heard_text=kept)
        self.event("barge_in_stopped", {"why": why, "heard": kept})
        await self.emit("heard", turn=self.turn, chars=heard, text=kept)
        # The caller's interrupting speech is the start of their next turn.
        start = self.mic_pos - sum(len(a) for a in self.barge_audio)
        self._begin_turn(list(self.barge_audio), start)
        self.barge_audio = []
        self.barge_onset = None
        self.barge_ms = 0.0

    async def _keep_heard_after(self, task: asyncio.Task | None, heard: int) -> None:
        """Trim the history once the agent's thread has stopped writing it."""
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        kept = self.agent.keep_heard(heard)
        if self.metrics["turns"]:
            for t in reversed(self.metrics["turns"]):
                if t.get("interrupted") and "heard_in_history" not in t:
                    t["heard_in_history"] = kept
                    break

    async def _caller_continued(self) -> None:
        """The caller spoke again before the agent had said anything: undo the agent's turn and reopen the caller's."""
        self.cancel.set()
        task = self.agent_task
        self.metrics["false_cutoffs"] += 1
        if self.metrics["turns"]:
            self.metrics["turns"][-1]["cut_off"] = True
        self.event("caller_continued", {"turn": self.turn})
        await self.emit("caller_continued", turn=self.turn)

        async def rollback() -> None:
            if task is not None:
                await asyncio.gather(task, return_exceptions=True)
            self.agent.undo_turn()

        self.fixup = asyncio.create_task(rollback())
        self.turn -= 1  # the turn did not happen; it is reopened with all its audio
        self.metrics["turns"].pop()
        self._begin_turn(self.last_utterance + self.tail_audio, self.last_utt_start)  # contiguous: nothing the caller said is lost
        self.barge_ms = 0.0

    # ---- silence on the line, and the call's time limit ------------------------------
    async def _watch_silence(self) -> None:
        while self.state != "ended":
            await asyncio.sleep(0.25)
            if self.s.max_call_s is not None:
                elapsed = time.perf_counter() - self.t0
                if elapsed >= self.s.max_call_s and not self.closing:
                    await self._time_up()
                    continue
                if self.closing and elapsed >= self.s.max_call_s + 20:  # the last line never finished playing
                    await self.close(self.closing)
                    return
            if self.state != "idle" or self.closing:
                continue
            quiet = time.perf_counter() - self.last_activity
            if not self.prompted and quiet >= self.s.silence_prompt_s:
                self.prompted = True
                await self.say(STILL_THERE)
            elif self.prompted and quiet >= self.s.end_after_prompt_s:
                self.end_after_line = "no response"
                await self.say(GOODBYE, interruptible=False)

    async def _time_up(self) -> None:
        """The call has had its time: drop whatever is under way, say so, and end the call once that has played."""
        self.closing = "time limit"
        self.event("time_limit", self.s.max_call_s)
        self.cancel.set()  # the model's stream, if one is open, stops at its next piece
        if self.speech is not None and self.speech.chunks and not self.speech.finished():
            await self.emit("stop")
        self.paused = False
        self.ended_after = None
        self.end_after_line = "time limit"
        await self.say(TIME_UP, interruptible=False)


def describe_failure(exc: BaseException) -> str:
    """What went wrong, for the console: Anthropic's errors as a plain sentence (invalid key, no credit, rate limited,
    overloaded), anything else as its type and message. A key is never in it."""
    from .public import REDACT, explain

    try:
        import anthropic

        if isinstance(exc, anthropic.APIError):
            return explain(exc)
    except ImportError:
        pass
    return REDACT(f"{type(exc).__name__}: {str(exc)[:300]}")


def _common_words(texts: list[str]) -> str:
    """The words that stayed the same across the last two partial transcripts."""
    a, b = (t.split() for t in texts)
    out = []
    for x, y in zip(a, b):
        if x != y:
            break
        out.append(x)
    return " ".join(out)


def to_json(msg: Any) -> str:
    return json.dumps(msg)
