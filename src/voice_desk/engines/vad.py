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
    """Loudness over a tracked noise floor, mapped to a 0-1 score.

    The floor is a low percentile of the last few seconds of frame levels (minimum
    statistics), so it learns steady background noise even when the noise is there from
    the first frame, and speech, which comes and goes, does not drag it up."""

    name = "energy"

    def __init__(self, margin_db: float = 10.0, floor_db: float = -60.0, window_s: float = 5.0, percentile: float = 5.0):
        from collections import deque

        self.margin_db, self.initial_floor, self.percentile = margin_db, floor_db, percentile
        self.levels: deque[float] = deque(maxlen=int(window_s * 1000 / 32))
        self.reset()

    def reset(self) -> None:
        self.levels.clear()
        self.floor = self.initial_floor

    def prob(self, frame: np.ndarray) -> float:
        db = rms_dbfs(frame)
        self.levels.append(db)
        if len(self.levels) >= 8:
            self.floor = float(np.percentile(np.fromiter(self.levels, float), self.percentile))
        return float(1.0 / (1.0 + np.exp(-(db - self.floor - self.margin_db) / 2.0)))
