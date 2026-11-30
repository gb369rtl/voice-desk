"""Speech to text.

FasterWhisperAsr runs Whisper through faster-whisper (CTranslate2). Whisper is not a
streaming model: partial text comes from transcribing the audio so far again, a few
times a second, which is the design's method. Its confidence comes from the segments'
average log-probability and no-speech probability.

ScriptedAsr is the stand-in for tests and the offline measurements: it is told what the
caller says and when, and reveals the words whose audio has been heard so far. It can
mishear on purpose (`mishear`), so the read-back can be tested against real errors.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..audio import SAMPLE_RATE


@dataclass
class Transcript:
    text: str
    confidence: float  # 0-1; below the session's threshold the caller is asked to repeat
    words: list[str] = field(default_factory=list)


class Asr(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, start_sample: int = 0, final: bool = False) -> Transcript: ...


class FasterWhisperAsr:
    name = "faster-whisper"

    def __init__(self, model: str = "base.en", device: str = "auto", compute_type: str = "default", download_root: str | None = None,
                 language: str = "en", beam_size: int = 1, local_files_only: bool = False, cpu_threads: int = 0,
                 revision: str | None = None):
        from faster_whisper import WhisperModel

        # revision: the pinned one (models.WHISPER_REVISIONS) when the model was fetched by it, as in the Docker image,
        # whose cache then has that snapshot and no "main"; None asks for "main".
        self.model = WhisperModel(model, device=device, compute_type=compute_type, download_root=download_root,
                                  local_files_only=local_files_only, cpu_threads=cpu_threads, revision=revision)  # 0 threads: CTranslate2's default
        self.language, self.beam_size = language, beam_size
        self.name = f"faster-whisper:{model}"

    def transcribe(self, audio: np.ndarray, start_sample: int = 0, final: bool = False) -> Transcript:
        segments, _ = self.model.transcribe(audio.astype(np.float32), language=self.language, beam_size=self.beam_size if final else 1,
                                            vad_filter=False, condition_on_previous_text=False, without_timestamps=True)
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments).strip()
        if not segments:
            return Transcript("", 0.0, [])
        logprob = sum(s.avg_logprob for s in segments) / len(segments)
        no_speech = max(s.no_speech_prob for s in segments)
        confidence = math.exp(logprob) * (1.0 - no_speech)
        return Transcript(text, confidence, text.split())


@dataclass
class Spoken:
    """One thing the caller says in a scripted call: its text, and where its audio sits in the call."""

    text: str
    start: int  # sample where the speech starts
    end: int  # sample where it ends


class ScriptedAsr:
    name = "scripted"

    def __init__(self, timeline: list[Spoken] | None = None, mishear: Callable[[str], str] | None = None, seed: int = 0):
        self.timeline = list(timeline or [])
        self.mishear = mishear
        self.rng = random.Random(seed)
        self.heard: dict[int, str] = {}  # what each utterance was (mis)heard as, fixed once decided

    def transcribe(self, audio: np.ndarray, start_sample: int = 0, final: bool = False) -> Transcript:
        end_sample = start_sample + len(audio)
        words: list[str] = []
        for i, s in enumerate(self.timeline):
            if s.end <= start_sample or s.start >= end_sample:
                continue
            text = self.heard.setdefault(i, self.mishear(s.text) if self.mishear else s.text)
            all_words = text.split()
            span = max(s.end - s.start, 1)
            heard_to = min(end_sample, s.end)
            n = len(all_words) if heard_to >= s.end else int(len(all_words) * (heard_to - s.start) / span)
            words += all_words[:n]
        text = " ".join(words)
        return Transcript(text, 0.95 if text else 0.0, words)


def digit_mishear(rate: float, seed: int = 0) -> Callable[[str], str]:
    """Change one digit of a number in `rate` of the utterances that contain one: the error the read-back exists for."""
    rng = random.Random(seed)

    def change(text: str) -> str:
        numbers = list(re.finditer(r"\d{3,}", text))
        if not numbers or rng.random() >= rate:
            return text
        m = rng.choice(numbers)
        digits = list(m.group(0))
        i = rng.randrange(len(digits))
        digits[i] = str((int(digits[i]) + rng.randrange(1, 9)) % 10)
        return text[: m.start()] + "".join(digits) + text[m.end():]

    return change


__all__ = ["SAMPLE_RATE", "Asr", "FasterWhisperAsr", "ScriptedAsr", "Spoken", "Transcript", "digit_mishear"]
