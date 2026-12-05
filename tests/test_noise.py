"""Background noise for the test calls: white, babble, TV and street, at a signal-to-noise ratio against the caller.

The test calls had only white noise, 15 to 20 dB below the caller, so nothing said how the desk does with people
talking behind the caller, a television or traffic (docs/market-gaps.md, noise suppression). These are made from the
project's own voices and numpy, the same every time.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from voice_desk import noise
from voice_desk.audio import FRAME, SAMPLE_RATE
from voice_desk.harness import TestCall, Step, ToneVoice, run_call, scripted_engines, policy_agent

VOICES = [ToneVoice()]


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(a))))


def band_share(a: np.ndarray, low: float, high: float) -> float:
    """Share of the signal's energy between low and high Hz."""
    spectrum = np.abs(np.fft.rfft(a)) ** 2
    freqs = np.fft.rfftfreq(len(a), 1 / SAMPLE_RATE)
    return float(spectrum[(freqs >= low) & (freqs <= high)].sum() / spectrum.sum())


@pytest.mark.parametrize("kind", ["babble", "tv", "street"])
def test_every_kind_is_unit_level_and_goes_round_without_a_gap(kind):
    source = noise.make_noise(kind, VOICES)
    assert source is not None and source.kind == kind
    assert abs(rms(source.samples) - 1.0) < 0.01
    start = source.pos
    block = source.next(len(source.samples) + FRAME)  # a whole loop and a bit: it wraps
    assert len(block) == len(source.samples) + FRAME and np.isfinite(block).all()
    assert np.array_equal(block[:FRAME], source.samples[start:start + FRAME])
    assert source.pos == (start + FRAME) % len(source.samples)
    assert np.abs(np.diff(source.samples)).max() < 12 * np.abs(source.samples).std(), "no click at the loop's seam"


def test_white_is_left_to_the_harness_and_an_unknown_kind_or_missing_voices_are_refused():
    assert noise.make_noise("white") is None
    with pytest.raises(ValueError, match="no noise called"):
        noise.make_noise("rain")
    with pytest.raises(ValueError, match="needs voices"):
        noise.make_noise("babble")


def test_the_same_kind_is_the_same_noise_and_a_seed_only_moves_where_a_call_starts():
    a, b, c = noise.make_noise("street", seed=1), noise.make_noise("street", seed=1), noise.make_noise("street", seed=2)
    assert np.array_equal(a.next(FRAME * 5), b.next(FRAME * 5))
    assert not np.array_equal(a.next(FRAME), c.next(FRAME)) and np.array_equal(a.samples, c.samples)


def test_street_is_low_and_babble_is_a_crowd_of_changing_levels():
    street = noise.make_noise("street").samples
    assert band_share(street, 0, 500) > 0.5  # a rumble, not a hiss
    babble = noise.make_noise("babble", VOICES).samples
    white = np.random.default_rng(0).normal(0, 1, len(babble)).astype(np.float32)
    frame_levels = lambda a: np.array([rms(a[i:i + FRAME]) for i in range(0, len(a) - FRAME, FRAME)])
    assert frame_levels(babble).std() / frame_levels(babble).mean() > 3 * frame_levels(white).std() / frame_levels(white).mean()


def test_a_call_with_babble_at_its_snr_runs_end_to_end():
    """The kind of noise reaches the caller's microphone, at the level the call says, and the call still completes."""
    call = TestCall(name="babble-line", steps=[Step("say", "where is my order four four seven one")], order="4471",
                    noise_snr_db=15.0, noise="babble", seed=3)
    source = noise.make_noise("babble", VOICES, seed=call.seed)
    heard: list[float] = []
    real_next = source.next
    source.next = lambda n: (lambda a: (heard.append(rms(a)), a)[1])(real_next(n))  # what the caller mixes in, per frame
    result = asyncio.run(run_call(call, policy_agent(0.0), scripted_engines(), noise=source))
    assert heard and abs(np.mean([h * h for h in heard]) ** 0.5 - 1.0) < 0.25  # unit level in, scaled by the caller
    assert result["completed"] and result["wrong_numbers_acted_on"] == 0
