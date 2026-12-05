"""Background noise for the test calls, mixed in at a signal-to-noise ratio: white, babble, TV and street.

The test calls had only white noise, 15 to 20 dB below the caller. A phone line in a shop, a car or a kitchen has
other people talking, a television, traffic. These four are made here, on the machine, from the project's own
voices and from numpy, so a run needs no recordings and is the same every time (a seed). They are stand-ins for the
real thing, not recordings of it, and the README says so:

- `white`: Gaussian noise, as before.
- `babble`: six talkers at once, each a Piper voice reading a different line at its own pitch and speed, so that no
  word can be picked out: the noise that is hardest on a voice detector and on a speech recogniser.
- `tv`: one talker over a chord that changes every few seconds, a little under the talker.
- `street`: a low rumble, cars passing (band noise that swells and fades) and a horn now and then.

The level is set against the caller's own speech: `snr_db` of 5 means the noise's RMS is 5 dB under the RMS of the
caller's speech while it sounds, which is how the harness has always measured it.
"""

from __future__ import annotations

import numpy as np

from .audio import SAMPLE_RATE, resample

KINDS = ("white", "babble", "tv", "street")
LENGTH_S = 40  # a loop of this length; its ends are cross-faded so nothing clicks where it starts over

LINES = (
    "I told her last week that the train is never on time and she just laughed about it",
    "so we went down to the market on Saturday and everything was twice what it was last year",
    "he said he would call back after lunch but I have not heard anything since the morning",
    "can you pass me the blue folder from the second shelf next to the window please",
    "the meeting was moved to Thursday afternoon because half of the team is away on holiday",
    "honestly I think we should have taken the motorway instead of going through the town",
    "and then the dog got out of the garden again and ran all the way down to the river",
    "she has been working on that report for three days and it still is not finished",
    "do you remember the little place near the station that used to do the lovely soup",
    "they said the delivery would arrive before noon but nobody has knocked on the door yet",
    "it is supposed to rain all weekend so we might just stay in and watch something",
    "my sister rang to say the flight was delayed again and they will be late for dinner",
)
NEWS = (
    "Good evening and welcome to the news. The government has announced new measures today after a week of "
    "talks with the unions. Prices of food and fuel rose again last month, according to figures released this "
    "morning, and the central bank said it would keep interest rates where they are. In sport, the home side "
    "won two goals to one in a match that went down to the final minute, and the weather for tomorrow will be "
    "dry and bright in the south with rain spreading from the west later in the day."
)


class NoiseSource:
    """An endless loop of noise at RMS 1, taken a frame at a time."""

    def __init__(self, samples: np.ndarray, kind: str, seed: int = 0):
        rng = np.random.default_rng(seed)
        samples = np.asarray(samples, dtype=np.float32)
        rms = float(np.sqrt(np.mean(samples ** 2))) or 1.0
        self.samples, self.kind = samples / rms, kind
        self.pos = int(rng.integers(0, len(samples)))  # where in the loop a call starts, so two calls do not hear the same noise

    def next(self, n: int) -> np.ndarray:
        out = np.empty(n, dtype=np.float32)
        filled = 0
        while filled < n:  # a frame that crosses the loop's end carries on from its start
            take = min(n - filled, len(self.samples) - self.pos)
            out[filled:filled + take] = self.samples[self.pos:self.pos + take]
            self.pos = (self.pos + take) % len(self.samples)
            filled += take
        return out


def _loop(a: np.ndarray, length: int, fade: int = 3200) -> np.ndarray:
    """`a` cut or repeated to `length` samples, its end cross-faded into its start so it can be played round."""
    while len(a) < length + fade:
        a = np.concatenate([a, a])
    a = a[: length + fade].astype(np.float32)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    out = a[:length].copy()
    out[:fade] = a[:fade] * ramp + a[length:length + fade] * (1.0 - ramp)
    return out


def _band(rng: np.random.Generator, n: int, low: float, high: float) -> np.ndarray:
    """White noise kept between `low` and `high` Hz, by cutting its spectrum."""
    spectrum = np.fft.rfft(rng.normal(0, 1, n))
    freqs = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    spectrum[(freqs < low) | (freqs > high)] = 0
    return np.fft.irfft(spectrum, n).astype(np.float32)


def _talker(voice, text: str, factor: float) -> np.ndarray:
    """A voice reading `text`, played `factor` times faster (and so higher), which makes a different talker of it."""
    a = np.asarray(voice.audio(text), dtype=np.float32)
    return resample(a, SAMPLE_RATE, int(SAMPLE_RATE * factor)) if abs(factor - 1.0) > 1e-3 else a


def _speech_track(voices, texts, factors, length: int, rng: np.random.Generator) -> np.ndarray:
    """One talker's track: their lines one after another with short random pauses, to `length` samples."""
    parts: list[np.ndarray] = []
    total = 0
    while total < length:
        line = _talker(voices[int(rng.integers(len(voices)))], texts[int(rng.integers(len(texts)))],
                       factors[int(rng.integers(len(factors)))])
        gap = np.zeros(int(SAMPLE_RATE * rng.uniform(0.2, 1.2)), dtype=np.float32)
        parts += [line, gap]
        total += len(line) + len(gap)
    return np.concatenate(parts)[:length]


def babble(voices, seed: int = 0, length_s: int = LENGTH_S, talkers: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    length = SAMPLE_RATE * length_s
    factors = (0.84, 0.92, 1.0, 1.09, 1.18, 1.3)
    mix = np.zeros(length, dtype=np.float32)
    for t in range(talkers):
        track = _speech_track(voices, LINES, (factors[t % len(factors)],), length, rng)
        mix += track / (float(np.sqrt(np.mean(track[np.abs(track) > 1e-3] ** 2))) or 1.0)
    return _loop(mix, length)


def tv(voices, seed: int = 0, length_s: int = LENGTH_S) -> np.ndarray:
    rng = np.random.default_rng(seed)
    length = SAMPLE_RATE * length_s
    voice = _speech_track(voices, (NEWS, NEWS[: len(NEWS) // 2], NEWS[len(NEWS) // 2:]), (1.0,), length, rng)
    voice = voice / (float(np.sqrt(np.mean(voice[np.abs(voice) > 1e-3] ** 2))) or 1.0)
    t = np.arange(length) / SAMPLE_RATE
    music = np.zeros(length, dtype=np.float32)
    chords = ((220.0, 277.2, 329.6), (196.0, 246.9, 293.7), (174.6, 220.0, 261.6), (196.0, 246.9, 311.1))
    for i, chord in enumerate(chords * (length_s // 8 + 1)):
        a, b = i * 4 * SAMPLE_RATE, min((i + 1) * 4 * SAMPLE_RATE, length)
        if a >= length:
            break
        env = np.hanning(b - a).astype(np.float32)
        music[a:b] += sum(np.sin(2 * np.pi * f * t[a:b]) + 0.4 * np.sin(2 * np.pi * 2 * f * t[a:b]) for f in chord) * env
    music /= float(np.sqrt(np.mean(music ** 2))) or 1.0
    return _loop(voice + 0.3 * music, length)


def street(seed: int = 0, length_s: int = LENGTH_S) -> np.ndarray:
    rng = np.random.default_rng(seed)
    length = SAMPLE_RATE * length_s
    out = _band(rng, length, 20, 400)  # the rumble
    out /= float(np.sqrt(np.mean(out ** 2)))
    t = np.arange(length) / SAMPLE_RATE
    for _ in range(max(2, length_s // 6)):  # a car passing: band noise that swells and fades
        centre, width = rng.uniform(0, length_s), rng.uniform(1.5, 3.0)
        swell = np.exp(-0.5 * ((t - centre) / (width / 2)) ** 2).astype(np.float32)
        low = rng.uniform(150, 400)
        car = _band(rng, length, low, low + rng.uniform(800, 2500))
        out += 1.0 * swell * car / float(car.std())
    for _ in range(max(1, length_s // 15)):  # a horn: two tones, a third apart, for under half a second
        start = int(rng.uniform(0, length_s - 1) * SAMPLE_RATE)
        n = int(SAMPLE_RATE * rng.uniform(0.25, 0.5))
        seg = np.arange(n) / SAMPLE_RATE
        out[start:start + n] += 0.8 * (np.sin(2 * np.pi * 420 * seg) + np.sin(2 * np.pi * 530 * seg)) * np.hanning(n)
    return _loop(out, length)


_CACHE: dict[tuple, np.ndarray] = {}


def make_noise(kind: str, voices=(), seed: int = 0) -> NoiseSource | None:
    """A noise of this kind, or None for `white` (the harness makes that itself, as it always has). `voices` are the
    voices that read the lines of babble and TV: anything with `.audio(text)` returning 16 kHz samples. The loop is made
    once and reused; `seed` sets where in it this call starts, so that two calls do not hear the same stretch."""
    if kind not in KINDS:
        raise ValueError(f"no noise called {kind!r}; the kinds are {', '.join(KINDS)}")
    if kind == "white":
        return None
    if kind in ("babble", "tv") and not voices:
        raise ValueError(f"{kind} noise needs voices to read it")
    key = (kind, tuple(getattr(v, "name", "voice") for v in voices))
    if key not in _CACHE:
        samples = babble(voices) if kind == "babble" else tv(voices) if kind == "tv" else street()
        _CACHE[key] = NoiseSource(samples, kind).samples
    return NoiseSource(_CACHE[key], kind, seed)
