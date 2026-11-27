"""Backchannels keep the agent talking; a real "no" or "wait" stops it.

The 2026-11-25 run stopped an answer on an "uh-huh" that Whisper wrote as "aha". The fix was a word list,
so these tests hold it to what Whisper base.en actually writes: the forms below include the ones it wrote
for two Piper voices on 2026-11-27 (RESULTS.md, "Offline checks of the recogniser").
"""

from __future__ import annotations

from pathlib import Path

import pytest

from voice_desk.call import BACKCHANNEL

MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.mark.parametrize("heard", [
    "uh-huh", "Uh-huh!", "Uh huh.", "Uh-huh, uh-huh.", "Aha!", "aha", "Oh, oh.",
    "mm-hmm", "Mm-hmm.", "Mm-hmm...", "Mm-hm.", "MMHM", "Mmhmm", "mhm", "MHM", "M.H.M.", "Hmm.", "Mm.",
    "yeah", "Yeah.", "Yeah?", "Yeah, yeah.", "right", "Right.", "Right, right.", "Okay.", "Uh-huh…",
])
def test_what_whisper_writes_for_a_backchannel_resumes_the_answer(heard):
    assert BACKCHANNEL.match(heard)


@pytest.mark.parametrize("heard", [
    "No.", "no", "No", "Wait.", "wait", "No, wait.", "No way.", "Wait, no.", "Okay, wait.", "Yeah, no.",
    "Right, but wait.", "Hmm, no.", "Mm-mm.", "Uh-uh.", "Hang on.", "Come on.", "Stop.", "Sorry?",
])
def test_a_real_no_or_wait_is_not_swallowed(heard):
    assert not BACKCHANNEL.match(heard)


need = pytest.mark.skipif(not (MODELS / "en_GB-alan-medium.onnx").exists() or not (MODELS / "whisper").exists(),
                          reason="model files not fetched: run `voice-desk models fetch`")


@need
def test_spoken_backchannels_through_whisper_resume_and_spoken_no_and_wait_stop():
    # Only the sounds every form of which the list takes, in every run so far. A murmured "mhm" or "mm-hm" came back as
    # "MHM", "MMHM", "M.H.N." or "MMA champ", and "aha" once as "Oh, ha.", depending on small differences in the synthetic
    # voice: no word list holds those (RESULTS.md, "Offline checks of the recogniser").
    from voice_desk.engines.asr import FasterWhisperAsr
    from voice_desk.harness import PiperVoice

    asr = FasterWhisperAsr("base.en", device="cpu", compute_type="int8", download_root=str(MODELS / "whisper"))
    # A fresh voice for each line: Piper's variation depends on what the voice said before, so this keeps each line's
    # audio the same from run to run.
    heard = lambda said: asr.transcribe(PiperVoice(MODELS / "en_GB-alan-medium.onnx").audio(said), final=True).text.strip()  # noqa: E731
    for said in ("uh-huh", "yeah", "right", "okay"):
        assert BACKCHANNEL.match(heard(said)), (said, heard(said))
    for said in ("no", "wait", "no, wait", "hang on"):
        assert not BACKCHANNEL.match(heard(said)), (said, heard(said))
