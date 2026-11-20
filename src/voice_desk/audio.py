"""Audio as the pipeline sees it: 16 kHz mono, 512-sample frames (32 ms), float32 in [-1, 1].

The browser sends 16-bit PCM at 16 kHz in frames of 512 samples, the size Silero VAD
takes at 16 kHz. Reply audio leaves at whatever rate the speech engine produces.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
FRAME = 512  # samples per frame: 32 ms at 16 kHz
FRAME_MS = FRAME * 1000 / SAMPLE_RATE


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def frames(audio: np.ndarray, size: int = FRAME) -> list[np.ndarray]:
    """Split into whole frames, padding the last one with silence."""
    n = -(-len(audio) // size)
    padded = np.zeros(n * size, dtype=np.float32)
    padded[: len(audio)] = audio
    return [padded[i * size:(i + 1) * size] for i in range(n)]


def resample(audio: np.ndarray, rate: int, to: int) -> np.ndarray:
    """Linear resampling: plenty for speech going to a recogniser or a meter, not for music."""
    if rate == to or len(audio) == 0:
        return audio.astype(np.float32)
    n = int(round(len(audio) * to / rate))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def rms_dbfs(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
    return 20 * np.log10(max(rms, 1e-9))


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV is read")
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            data = data.reshape(-1, w.getnchannels()).mean(axis=1)
        return data, w.getframerate()


def write_wav(path: str | Path, audio: np.ndarray, rate: int = SAMPLE_RATE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(float_to_pcm16(audio))
    return path
