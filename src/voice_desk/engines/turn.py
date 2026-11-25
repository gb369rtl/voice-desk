"""Has the caller finished their turn?

Three policies, kept side by side so they can be measured against each other:

- SilencePolicy: the turn ends after a fixed silence.
- SilenceTextPolicy: the design's method. A shorter silence when the words so far read
  as finished, a longer one when they trail off ("and", "so", "um", a comma).
- SmartTurnPolicy: Pipecat's Smart Turn v3 audio model (BSD-2) decides from the sound of
  the last 8 seconds whether the caller is done, after a short silence; a long silence
  ends the turn anyway, because learned turn models can be too cautious.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ..audio import SAMPLE_RATE


@dataclass(frozen=True)
class TurnCheck:
    silence_ms: float
    text: str
    audio: np.ndarray  # the caller's audio for this turn so far


class TurnPolicy(Protocol):
    name: str
    min_silence_ms: float  # no decision is asked for before this much silence

    def is_done(self, check: TurnCheck) -> bool: ...


class SilencePolicy:
    def __init__(self, silence_ms: float = 600):
        self.min_silence_ms = silence_ms
        self.name = f"silence-{silence_ms:g}ms"

    def is_done(self, check: TurnCheck) -> bool:
        return check.silence_ms >= self.min_silence_ms


# Trailing off: a joining word or filler (with any punctuation after it), a comma or dash, or an ellipsis, which Whisper
# writes for a pause in mid-thought.
TRAILING = re.compile(r"(?:\b(?:and|so|but|or|because|um+|uh+|er+|like|then|which|that|the|a|my|is|it's|of|to|for)(?:\.\.\.|…|,)?|,|-|\.\.\.|…)\s*$",
                      re.IGNORECASE)


class SilenceTextPolicy:
    def __init__(self, done_ms: float = 550, trailing_ms: float = 1400):
        self.done_ms, self.trailing_ms = done_ms, trailing_ms
        self.min_silence_ms = done_ms
        self.name = f"silence+text-{done_ms:g}/{trailing_ms:g}ms"

    def is_done(self, check: TurnCheck) -> bool:
        text = check.text.strip()
        needed = self.trailing_ms if (not text or TRAILING.search(text)) else self.done_ms
        return check.silence_ms >= needed


class SmartTurnPolicy:
    """Smart Turn v3 (ONNX). Input: Whisper log-mel features of the last 8 s, zero-padded at the start."""

    SECONDS = 8

    def __init__(self, model_path: str | Path, after_ms: float = 200, threshold: float = 0.5, fallback_ms: float = 2000):
        import onnxruntime as ort
        from faster_whisper.feature_extractor import FeatureExtractor

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.features = FeatureExtractor(feature_size=80, sampling_rate=SAMPLE_RATE, chunk_length=self.SECONDS)
        self.min_silence_ms, self.threshold, self.fallback_ms = after_ms, threshold, fallback_ms
        self.name = f"smart-turn-v3+{fallback_ms:g}ms"
        self.last_probability: float | None = None

    def probability(self, audio: np.ndarray) -> float:
        """As the reference inference does: keep the last 8 s, normalise the real audio (do_normalize),
        then pad with silence at the end to 8 s and take Whisper's 80-bin log-mel features."""
        n = SAMPLE_RATE * self.SECONDS
        audio = audio[-n:].astype(np.float32)
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        audio = np.concatenate([audio, np.zeros(n - len(audio), dtype=np.float32)])
        mel = self.features(audio, padding=0)[:, : n // 160]
        out = self.session.run(None, {self.input_name: mel[np.newaxis].astype(np.float32)})
        return float(np.asarray(out[0]).reshape(-1)[0])

    def is_done(self, check: TurnCheck) -> bool:
        if check.silence_ms >= self.fallback_ms:
            return True
        self.last_probability = self.probability(check.audio)
        return self.last_probability >= self.threshold
