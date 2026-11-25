"""The real speech engines on this machine. Skipped when the model files are not there (voice-desk models fetch)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from voice_desk.audio import SAMPLE_RATE, frames

MODELS = Path(__file__).resolve().parents[1] / "models"
need = pytest.mark.skipif(not (MODELS / "silero_vad.onnx").exists() or not (MODELS / "en_GB-alan-medium.onnx").exists(),
                          reason="model files not fetched: run `voice-desk models fetch`")


@pytest.fixture(scope="module")
def caller():
    from voice_desk.harness import PiperVoice

    return PiperVoice(MODELS / "en_GB-alan-medium.onnx")


@need
def test_piper_speaks_and_silero_hears_it(caller):
    from voice_desk.engines.vad import SileroVad

    speech = caller.audio("Hi, where is my order? It is 4471.")
    assert len(speech) / SAMPLE_RATE > 1.0
    vad = SileroVad(MODELS / "silero_vad.onnx")
    silence = [vad.prob(f) for f in frames(np.zeros(SAMPLE_RATE, np.float32))]
    voiced = [vad.prob(f) for f in frames(speech)]
    assert max(silence) < 0.2 and sum(p > 0.5 for p in voiced) > 0.6 * len(voiced)


@need
def test_smart_turn_gives_a_probability(caller):
    from voice_desk.engines.turn import SmartTurnPolicy

    st = SmartTurnPolicy(MODELS / "smart-turn-v3.onnx")
    done = st.probability(caller.audio("Where is my order?"))
    trailing = st.probability(caller.audio("My order number is, um,"))
    assert 0.0 <= trailing < 0.5 < done <= 1.0


@need
def test_whisper_hears_the_order_number(caller):
    from voice_desk.desk import digits_in
    from voice_desk.engines.asr import FasterWhisperAsr

    asr = FasterWhisperAsr("base.en", device="cpu", compute_type="int8", download_root=str(MODELS / "whisper"))
    t = asr.transcribe(caller.audio("Hi, where is my order? It is 4471."), final=True)
    assert digits_in(t.text) == "4471" and t.confidence > 0.4
