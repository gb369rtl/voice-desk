"""Voice activity: the probability that a 32 ms frame holds speech.

SileroVad runs the Silero VAD ONNX model (MIT) with onnxruntime; it needs the model file
(`voice-desk models fetch`). EnergyVad needs nothing: it compares the frame's loudness
with a running noise floor. It is the stand-in for tests and the offline demo, and a
baseline; it cannot tell speech from other loud sounds, which Silero can.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from ..audio import FRAME, SAMPLE_RATE, rms_dbfs


class Vad(Protocol):
    name: str

    def prob(self, frame: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class SileroVad:
    """Silero VAD v5/v6 ONNX: 512 samples at 16 kHz, with 64 samples of context and a recurrent state."""

    name = "silero"
    CONTEXT = 64

    def __init__(self, model_path: str | Path, threads: int = 1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, self.CONTEXT), dtype=np.float32)

    def prob(self, frame: np.ndarray) -> float:
        if len(frame) != FRAME:
            raise ValueError(f"Silero takes {FRAME} samples at {SAMPLE_RATE} Hz")
        x = np.concatenate([self.context, frame.reshape(1, -1).astype(np.float32)], axis=1)
        out, self.state = self.session.run(None, {"input": x, "state": self.state, "sr": np.array(SAMPLE_RATE, dtype=np.int64)})
        self.context = x[:, -self.CONTEXT:]
        return float(np.asarray(out).reshape(-1)[0])


class EnergyVad:
    """Loudness over an adaptive noise floor, mapped to a 0-1 score."""

    name = "energy"

    def __init__(self, margin_db: float = 18.0, floor_db: float = -60.0, adapt: float = 0.02):
        self.margin_db, self.initial_floor, self.adapt = margin_db, floor_db, adapt
        self.reset()

    def reset(self) -> None:
        self.floor = self.initial_floor

    def prob(self, frame: np.ndarray) -> float:
        db = rms_dbfs(frame)
        score = 1.0 / (1.0 + np.exp(-(db - self.floor - self.margin_db) / 2.0))
        if score < 0.5:  # learn the floor only from frames that are not speech
            self.floor += self.adapt * (db - self.floor)
        return float(score)
