"""Noise suppression before the voice detector and the speech recogniser: DTLN, in ONNX, on the CPU.

DTLN (Westhausen and Meyer, "Dual-signal Transformation LSTM Network for real-time noise suppression", Interspeech 2020,
MIT licence) is two small recurrent networks, 4 MB in all: the first masks the magnitude spectrum of a 32 ms block, the
second cleans what is left in the time domain. It works at 16 kHz on blocks of 512 samples every 128 samples (8 ms), so
it adds 24 ms between the microphone and the voice detector, and four hops of both networks for each 32 ms frame of the
call. It is opt-in (`--denoise dtln`, VOICE_DESK_DENOISE=dtln): see the README for what it did and did not help in the
measured test calls.

    d = DtlnDenoiser(model_1, model_2)
    clean = d.process(frame)       # 512 samples at 16 kHz in, 512 out, 24 ms late; state is kept between frames
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from ..audio import FRAME, SAMPLE_RATE

BLOCK = 512  # samples in the network's window
SHIFT = 128  # samples between windows


class Denoiser(Protocol):
    name: str
    delay_ms: float

    def process(self, frame: np.ndarray) -> np.ndarray: ...

    def reset(self) -> None: ...


class DtlnDenoiser:
    name = "dtln"
    delay_ms = (BLOCK - SHIFT) * 1000 / SAMPLE_RATE  # 24 ms: a sample is final once the window that follows it has passed

    def __init__(self, model_1: str | Path, model_2: str | Path, threads: int = 1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.mask = ort.InferenceSession(str(model_1), sess_options=options, providers=["CPUExecutionProvider"])
        self.clean = ort.InferenceSession(str(model_2), sess_options=options, providers=["CPUExecutionProvider"])
        self.names = ([i.name for i in self.mask.get_inputs()], [i.name for i in self.clean.get_inputs()])
        self.reset()

    def reset(self) -> None:
        self.window = np.zeros(BLOCK, dtype=np.float32)  # the last 512 samples heard
        self.out = np.zeros(BLOCK, dtype=np.float32)  # overlap-added output, oldest first
        self.state_1 = np.zeros((1, 2, 128, 2), dtype=np.float32)
        self.state_2 = np.zeros((1, 2, 128, 2), dtype=np.float32)

    def process(self, frame: np.ndarray) -> np.ndarray:
        if len(frame) != FRAME:
            raise ValueError(f"DTLN here takes {FRAME} samples at {SAMPLE_RATE} Hz")
        done = np.empty(FRAME, dtype=np.float32)
        for start in range(0, FRAME, SHIFT):
            self.window[:-SHIFT] = self.window[SHIFT:]
            self.window[-SHIFT:] = frame[start:start + SHIFT]
            spectrum = np.fft.rfft(self.window)
            magnitude = np.abs(spectrum).astype(np.float32).reshape(1, 1, -1)
            mask, self.state_1 = self.mask.run(None, {self.names[0][0]: magnitude, self.names[0][1]: self.state_1})
            masked = np.fft.irfft(magnitude * mask * np.exp(1j * np.angle(spectrum))).astype(np.float32).reshape(1, 1, -1)
            block, self.state_2 = self.clean.run(None, {self.names[1][0]: masked, self.names[1][1]: self.state_2})
            self.out[:-SHIFT] = self.out[SHIFT:]
            self.out[-SHIFT:] = 0.0
            self.out += block.reshape(-1)
            done[start:start + SHIFT] = self.out[:SHIFT]
        return np.clip(done, -1.0, 1.0)
