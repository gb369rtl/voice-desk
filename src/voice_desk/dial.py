"""A scripted caller that rings the desk over its WebSocket, as the browser does.

    voice-desk dial ws://127.0.0.1:8030/ws                        # one short call, the caller a Piper voice
    voice-desk dial wss://voice-desk.example.org/ws --calls 5     # five, one after another, through a proxy
    voice-desk dial ws://127.0.0.1:8030/ws --model claude-haiku-5-5   # on a key read from VOICE_DESK_DIAL_KEY

It is the browser in miniature: it sends 512-sample frames of 16 kHz audio in real time (the caller's lines, said by a
second Piper voice, and silence between them), plays the agent's audio chunks in real time, and tells the server what
has played ten times a second. So it reaches the desk the way a visitor does, through the network, the proxy and the
public mode's limits, and its numbers are taken at the caller's ear:

- end of speech to first audio: from the last speech sample sent to the moment the first chunk of the answer starts
  playing (the harness's measure, here across a real socket);
- the server's own stage timings for each answer, from the "listening" message.

The script: the order question, a yes to the read-back, the returns question, and a request for a person, which
ends the call with a hand-off. Every read-back is answered truthfully.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import struct
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .audio import FRAME, FRAME_MS, SAMPLE_RATE, float_to_pcm16

SCRIPT = ("Where is my order? It's 4471.", "How do returns work?", "Can I talk to a person, please?")
YES = "Yes, that's right."


@dataclass
class Chunk:
    id: int
    rate: int
    samples: int
    played: int = 0
    started: float | None = None


@dataclass
class Line:
    """What the caller's phone knows: the audio queued and playing, and what the desk has said."""

    queue: list[Chunk] = field(default_factory=list)
    paused: bool = False
    last_chunk_id: int = 0
    started_ids: list[tuple[int, float]] = field(default_factory=list)  # (chunk id, when it started playing)
    messages: list[dict[str, Any]] = field(default_factory=list)
    sentences: list[str] = field(default_factory=list)
    listening: int = 0  # how many "listening" messages: the agent has finished a stretch of speech
    stages: list[dict[str, Any]] = field(default_factory=list)
    ended: str | None = None
    refused: dict[str, Any] | None = None
    call: dict[str, Any] | None = None
    spend: dict[str, Any] | None = None


async def _receive(ws, line: Line) -> None:
    async for raw in ws:
        if isinstance(raw, bytes):
            cid, rate = struct.unpack("<II", raw[:8])
            line.queue.append(Chunk(cid, rate, (len(raw) - 8) // 2))
            line.last_chunk_id = max(line.last_chunk_id, cid)
            continue
        m = json.loads(raw)
        line.messages.append(m)
        kind = m.get("type")
        if kind == "call":
            line.call = m
        elif kind == "refused":
            line.refused = m
        elif kind == "sentence":
            line.sentences.append(m["text"])
        elif kind == "pause":
            line.paused = True
        elif kind == "resume":
            line.paused = False
        elif kind == "stop":
            line.queue.clear()
            line.paused = False
        elif kind == "listening":
            line.listening += 1
            if m.get("stages"):
                line.stages.append(m["stages"])
        elif kind == "spend":
            line.spend = m
        elif kind == "end":
            line.ended = m.get("how")


class Phone:
    def __init__(self, ws, line: Line):
        self.ws, self.line = ws, line
        self.last = time.perf_counter()
        self.last_ack = 0.0
        self.next_due = time.perf_counter()

    async def _send(self, msg: dict) -> None:
        await self.ws.send(json.dumps(msg))

    async def tick(self, mic: np.ndarray | None = None) -> None:
        """One 32 ms frame: play what is due, acknowledge it as the browser does, and send the microphone's frame."""
        now = time.perf_counter()
        elapsed, self.last = now - self.last, now
        acks, finished = [], False
        while self.line.queue and not self.line.paused and elapsed > 0:
            c = self.line.queue[0]
            if c.started is None:
                c.started = now
                self.line.started_ids.append((c.id, now))
                await self._send({"type": "playing", "chunk": c.id})
            take = min(int(elapsed * c.rate), c.samples - c.played)
            c.played += take
            elapsed -= take / c.rate
            acks.append((c.id, c.played))
            if c.played >= c.samples:
                self.line.queue.pop(0)
                finished = True
            else:
                break
        if acks and (finished or now - self.last_ack >= 0.1):  # as the browser: ten times a second, and at each chunk's end
            self.last_ack = now
            for cid, played in acks:
                await self._send({"type": "played", "chunk": cid, "samples": played})
        frame = np.zeros(FRAME, dtype=np.float32) if mic is None else np.pad(mic[:FRAME], (0, max(0, FRAME - len(mic))))
        await self.ws.send(float_to_pcm16(frame))
        self.next_due += FRAME_MS / 1000
        await asyncio.sleep(max(0.0, self.next_due - time.perf_counter()))

    @property
    def quiet(self) -> bool:
        return not self.line.queue

    async def idle(self, ms: float) -> None:
        for _ in range(int(ms / FRAME_MS)):
            await self.tick()

    async def speak(self, audio: np.ndarray) -> float:
        for f in range(0, len(audio), FRAME):
            await self.tick(audio[f:f + FRAME])
        return time.perf_counter()

    async def until(self, done, timeout_s: float = 40.0) -> bool:
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if done():
                return True
            await self.tick()
        return False


async def call(url: str, voice, script: tuple[str, ...] = SCRIPT, *, key: str | None = None, model: str | None = None,
               cap_usd: float | None = None, origin: str | None = None, timeout_s: float = 240.0) -> dict[str, Any]:
    """One scripted call. Returns the times at the caller's ear, the server's stage timings and what was said."""
    import websockets

    line = Line()
    first_audio: list[float] = []
    hello: dict[str, Any] = {"type": "hello"}
    if key:
        hello |= {"key": key, "model": model, "cap_usd": cap_usd}
    started = time.perf_counter()
    async with websockets.connect(url, max_size=2**22, origin=origin, open_timeout=30) as ws:
        await ws.send(json.dumps(hello))
        receiver = asyncio.create_task(_receive(ws, line))
        phone = Phone(ws, line)
        try:
            if not await phone.until(lambda: line.call or line.refused or line.ended, 30):
                raise TimeoutError("the desk did not answer the call")
            if line.refused:
                return {"refused": line.refused}
            await phone.until(lambda: line.listening >= 1 and phone.quiet or line.ended)  # the greeting
            for text in script:
                if line.ended:
                    break
                await phone.idle(400)
                said = text
                while True:
                    before, heard_before, said_before = line.last_chunk_id, line.listening, len(line.sentences)
                    end = await phone.speak(voice.audio(said))
                    if await phone.until(lambda: any(cid > before for cid, _ in line.started_ids) or line.ended, 30):
                        t = next((when for cid, when in line.started_ids if cid > before), None)
                        if t is not None:
                            first_audio.append(round((t - end) * 1000, 1))
                    await phone.until(lambda: (line.listening > heard_before and phone.quiet) or line.ended, 60)
                    answer = " ".join(line.sentences[said_before:]).lower()  # the read-back is two sentences
                    if line.ended or "just to check" not in answer:
                        break
                    await phone.idle(300)
                    said = YES  # the read-back is right: the caller means the order they said
                if time.perf_counter() - started > timeout_s:
                    break
            if not line.ended:
                await ws.send(json.dumps({"type": "hangup"}))
                await phone.until(lambda: line.ended, 5)
        finally:
            receiver.cancel()
    return {"first_audio_ms": first_audio, "server_stages": line.stages, "said_by_agent": line.sentences,
            "ended": line.ended, "agent": (line.call or {}).get("agent"), "spend": line.spend,
            "length_s": round(time.perf_counter() - started, 1)}


def summarise(calls: list[dict[str, Any]]) -> dict[str, Any]:
    xs = sorted(x for c in calls for x in c.get("first_audio_ms", []))
    if not xs:
        return {"answers": 0}
    p95 = xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]
    sent = [s.get("end_of_speech_to_first_audio_heard") for c in calls for s in c.get("server_stages", [])
            if s.get("end_of_speech_to_first_audio_heard") is not None]
    return {"answers": len(xs), "first_audio_ms": {"median": statistics.median(xs), "p95": p95, "max": xs[-1], "min": xs[0]},
            "server_heard_ms": {"median": statistics.median(sent)} if sent else None,
            "ended": [c.get("ended") for c in calls]}
