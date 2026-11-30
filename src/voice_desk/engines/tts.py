"""Text to speech, one sentence at a time, as a stream of audio chunks.

PiperTts runs a Piper voice (piper-tts, GPL-3.0-or-later) and KokoroTts runs Kokoro-82M
(kokoro-onnx, Apache-2.0); both need their model files (`voice-desk models fetch`).
ToneTts needs nothing: it makes a voice-like signal (a pitched buzz shaped into syllables,
one burst per word) whose length follows the text, after a configurable synthesis delay.
It stands in for a voice in tests and the offline measurements. It is not speech.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass
class Chunk:
    audio: np.ndarray  # float32, mono
    rate: int


class Tts(Protocol):
    name: str

    def synthesize(self, text: str) -> Iterator[Chunk]: ...


class PiperTts:
    def __init__(self, voice_path: str | Path, chunk_ms: int = 200, threads: int | None = None):
        from piper import PiperVoice

        self.voice = PiperVoice.load(str(voice_path))
        if threads:  # Piper opens its model with onnxruntime's defaults, a thread per core it sees: open it again, capped
            import onnxruntime

            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
            self.voice.session = onnxruntime.InferenceSession(str(voice_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.chunk_ms = chunk_ms
        self.name = f"piper:{Path(voice_path).stem}"
        for _ in self.synthesize("Hello."):  # the first synthesis loads the phonemiser: about 4 s, so do it before any call
            pass

    def synthesize(self, text: str) -> Iterator[Chunk]:
        for piece in self.voice.synthesize(text):
            audio = np.asarray(piece.audio_int16_array, dtype=np.float32) / 32768.0
            yield from _cut(audio, piece.sample_rate, self.chunk_ms)


class KokoroTts:
    def __init__(self, model_path: str | Path, voices_path: str | Path, voice: str = "af_heart", speed: float = 1.0, chunk_ms: int = 200):
        from kokoro_onnx import Kokoro

        self.kokoro = Kokoro(str(model_path), str(voices_path))
        self.voice, self.speed, self.chunk_ms = voice, speed, chunk_ms
        self.name = f"kokoro:{voice}"

    def synthesize(self, text: str) -> Iterator[Chunk]:
        samples, rate = self.kokoro.create(text, voice=self.voice, speed=self.speed, lang="en-us")
        yield from _cut(np.asarray(samples, dtype=np.float32), rate, self.chunk_ms)


def _cut(audio: np.ndarray, rate: int, chunk_ms: int) -> Iterator[Chunk]:
    step = max(int(rate * chunk_ms / 1000), 1)
    for i in range(0, len(audio), step):
        yield Chunk(audio[i:i + step], rate)


def voice_like(text: str, rate: int = 16_000, pitch: float = 140.0, ms_per_char: float = 55.0, gap_ms: float = 70.0,
               amplitude: float = 0.3) -> np.ndarray:
    """A buzz at `pitch` with a syllable envelope, one burst per word, as long as the text would take to say."""
    out = []
    for word in text.split():
        n = int(rate * max(len(word) * ms_per_char, 120) / 1000)
        t = np.arange(n) / rate
        buzz = sum(np.sin(2 * np.pi * pitch * k * t) / k for k in range(1, 6))
        syllables = max(1, round(len(word) / 3))
        envelope = np.abs(np.sin(np.pi * syllables * np.arange(n) / n)) ** 0.6
        out.append((amplitude * buzz * envelope / 2.3).astype(np.float32))
        out.append(np.zeros(int(rate * gap_ms / 1000), dtype=np.float32))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


class ToneTts:
    """A stand-in voice. first_audio_ms is the synthesis delay before the first chunk of each sentence."""

    def __init__(self, rate: int = 22_050, first_audio_ms: float = 0.0, chunk_ms: int = 200, pitch: float = 190.0):
        self.rate, self.first_audio_ms, self.chunk_ms, self.pitch = rate, first_audio_ms, chunk_ms, pitch
        self.name = "tone"

    def synthesize(self, text: str) -> Iterator[Chunk]:
        if self.first_audio_ms:
            time.sleep(self.first_audio_ms / 1000)
        audio = voice_like(text, self.rate, self.pitch)
        audio = np.concatenate([audio, np.zeros(int(self.rate * 0.12), dtype=np.float32)])  # the pause after a sentence
        yield from _cut(audio, self.rate, self.chunk_ms)
