"""Noise suppression before the voice detector and the recogniser (engines/denoise.py, DTLN).

The model tests are skipped when DTLN's files are not in models/ (`voice-desk models fetch`); the wiring tests use a
fake suppressor and need nothing.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from voice_desk.agent import Agent
from voice_desk.audio import FRAME, SAMPLE_RATE, float_to_pcm16, frames
from voice_desk.call import CallSession, Engines
from voice_desk.desk import Desk
from voice_desk.engines.asr import ScriptedAsr
from voice_desk.engines.tts import ToneTts, voice_like
from voice_desk.engines.turn import SilenceTextPolicy
from voice_desk.engines.vad import EnergyVad
from voice_desk.policy import policy_llm
from voice_desk.store import Store

MODELS = Path(__file__).resolve().parents[1] / "models"
need = pytest.mark.skipif(not (MODELS / "dtln_model_1.onnx").exists() or not (MODELS / "dtln_model_2.onnx").exists()
                          or not (MODELS / "en_GB-alan-medium.onnx").exists(),
                          reason="DTLN's files are not fetched: run `voice-desk models fetch`")


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(a))))


# ---- the wiring: what the call hears is what the suppressor gives back ------------------------------------------------
class Muffle:
    """A fake suppressor that removes everything."""

    name = "muffle"
    delay_ms = 0.0

    def __init__(self):
        self.seen = 0

    def process(self, frame):
        self.seen += 1
        return np.zeros_like(frame)

    def reset(self):
        pass


def session_with(denoise):
    sent: list = []

    async def send(message):
        sent.append(message)

    engines = Engines(EnergyVad(), ScriptedAsr(), ToneTts(), SilenceTextPolicy(), denoise)
    return CallSession("denoise-check", engines, Agent(policy_llm(), Desk()), send, Store()), sent


def feed(session: CallSession, audio: np.ndarray) -> None:
    async def go():
        for f in frames(audio):
            await session.on_audio(float_to_pcm16(f))

    asyncio.run(go())


def test_what_the_voice_detector_hears_is_what_the_suppressor_returns():
    loud = voice_like("where is my order please", SAMPLE_RATE, 120.0)
    plain, _ = session_with(None)
    feed(plain, np.concatenate([np.zeros(SAMPLE_RATE // 2, np.float32), loud]))
    assert plain.state == "caller"  # the call heard the caller start
    fake = Muffle()
    muffled, _ = session_with(fake)
    feed(muffled, np.concatenate([np.zeros(SAMPLE_RATE // 2, np.float32), loud]))
    assert muffled.state == "idle" and fake.seen > 10  # every frame went through it, and none of the speech got by


def test_the_engines_say_what_cleans_the_microphone_only_when_something_does():
    assert "denoise" not in Engines(EnergyVad(), ScriptedAsr(), ToneTts(), SilenceTextPolicy()).describe()
    assert Engines(EnergyVad(), ScriptedAsr(), ToneTts(), SilenceTextPolicy(), Muffle()).describe()["denoise"] == "muffle"


# ---- DTLN itself ------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dtln():
    from voice_desk.engines.denoise import DtlnDenoiser

    return lambda: DtlnDenoiser(MODELS / "dtln_model_1.onnx", MODELS / "dtln_model_2.onnx")


@pytest.fixture(scope="module")
def caller():
    from voice_desk.harness import PiperVoice

    return PiperVoice(MODELS / "en_GB-alan-medium.onnx")


def run_through(d, audio: np.ndarray) -> np.ndarray:
    return np.concatenate([d.process(f) for f in frames(audio)])[: len(audio)]


@need
def test_it_takes_a_frame_and_gives_a_frame_and_rejects_other_sizes(dtln):
    d = dtln()
    out = d.process(np.zeros(FRAME, np.float32))
    assert out.shape == (FRAME,) and out.dtype == np.float32 and np.isfinite(out).all() and np.abs(out).max() <= 1.0
    with pytest.raises(ValueError, match="takes 512 samples"):
        d.process(np.zeros(100, np.float32))


@need
def test_steady_noise_goes_down_a_lot(dtln):
    noise = np.random.default_rng(0).normal(0, 0.05, SAMPLE_RATE * 3).astype(np.float32)
    out = run_through(dtln(), noise)
    after = rms(out[SAMPLE_RATE:])  # after a second to settle
    assert 20 * np.log10(after / rms(noise)) < -10, "at least 10 dB of the white noise gone"


@need
def test_a_voice_comes_through_late_and_a_little_changed(dtln, caller):
    speech = caller.audio("where is my order please it is four four seven one")
    out = run_through(dtln(), np.concatenate([speech, np.zeros(SAMPLE_RATE // 2, np.float32)]))
    lags = range(0, 800)
    best = max(lags, key=lambda lag: float(np.dot(speech[: len(speech) - lag] if lag else speech, out[lag:lag + len(speech) - lag])))
    assert best == 384, f"output lags by {best} samples; DTLN's window leaves it 384 (24 ms) late"
    assert rms(out[best:best + len(speech) - best]) > 0.4 * rms(speech[: len(speech) - best]), "the speech is not swallowed"


@need
def test_it_is_deterministic_and_reset_starts_it_over(dtln, caller):
    speech = caller.audio("hello there, where is my order")[: SAMPLE_RATE]
    a, b = dtln(), dtln()
    first = run_through(a, speech)
    assert np.array_equal(first, run_through(b, speech))  # two new ones agree
    a.reset()
    assert np.array_equal(first, run_through(a, speech))  # and one that was reset agrees with itself


# ---- the choice: opt-in, said plainly, never a quiet failure -----------------------------------------------------------
def test_with_the_stand_ins_it_is_not_used_and_the_console_says_so(tmp_path):
    from voice_desk.runtime import choose_engines

    make, _, notes = choose_engines("standin", tmp_path, denoise="dtln")
    assert make().denoise is None and any("Noise suppression was asked for" in n and "real engines" in n for n in notes)
    _, _, off = choose_engines("standin", tmp_path, denoise="off")
    assert not any("Noise suppression" in n for n in off)


def test_a_missing_model_file_stops_local_and_is_a_note_on_auto(tmp_path, monkeypatch):
    from voice_desk import runtime

    for name in ("silero_vad.onnx", "en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json"):
        (tmp_path / name).write_bytes(b"x")
    monkeypatch.setattr(runtime, "missing_packages", lambda: [])
    monkeypatch.setattr(runtime, "missing_for_serving", lambda *a, **k: [])
    monkeypatch.setattr("voice_desk.harness.local_engines", lambda *a, **k: (lambda _: None))
    with pytest.raises(SystemExit, match="dtln_model_1.onnx"):
        runtime.choose_engines("local", tmp_path, denoise="dtln")
    _, why, notes = runtime.choose_engines("auto", tmp_path, denoise="dtln")
    assert "Real speech models" in why and "cleaned" not in why
    assert any("dtln_model_1.onnx" in n and "microphone is not cleaned" in n for n in notes)


def test_public_mode_ignores_it_and_says_so(tmp_path, monkeypatch, capsys):
    from voice_desk import cli

    monkeypatch.delenv("PUBLIC_MODE", raising=False)
    args = cli.parser().parse_args(["serve", "--engines", "standin", "--public", "--denoise", "dtln"])
    cli.build(args)
    assert args.denoise == "off" and "noise suppression is ignored" in capsys.readouterr().out


def test_the_models_listing_has_its_two_files_pinned_by_hash():
    from voice_desk import models

    for name in models.DENOISE_FILES:
        url, size, licence, digest = models.MODEL_FILES[name]
        assert "/1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc/" in url and licence == "MIT" and len(digest) == 64
