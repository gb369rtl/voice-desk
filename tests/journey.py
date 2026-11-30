"""A visitor's call in a real browser, with the microphone faked by the scripted caller.

Chromium plays a WAV file into getUserMedia (--use-file-for-fake-audio-capture). The file is the test caller's
voice (a second Piper voice) saying a call's lines with the pauses a person leaves for the answers, so the page's
own capture worklet, WebSocket and playback carry a whole call: the read-back, a "yes", a barge-in over the answer,
a question about returns, and a request for a person, which hands the call off.

    uv run --extra speech python tests/journey.py wav /tmp/caller.wav                  # in this project's environment
    <a Python with Playwright> tests/journey.py run http://127.0.0.1:8030/ /tmp/caller.wav --out /tmp/journey [--width 390]

The second step prints every console error, page error and failed request; it does not run under pytest, since it
needs Chromium and the speech models.
"""

from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path

# (seconds into the call, line): the greeting takes about eight seconds; each line leaves room for its answer.
LINES = [
    (9.5, "Where is my order? It's four four seven one."),
    (19.0, "Yes, that's right."),
    (24.5, "Wait, how do returns work?"),  # over the answer: a barge-in
    (37.0, "Can I talk to a person, please?"),
]
LENGTH_S = 55.0


def make_wav(out: Path, models: Path) -> None:
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from voice_desk.audio import SAMPLE_RATE
    from voice_desk.harness import PiperVoice

    voice = PiperVoice(models / "en_GB-alan-medium.onnx")
    audio = np.zeros(int(LENGTH_S * SAMPLE_RATE), dtype=np.float32)
    for at, text in LINES:
        said = voice.audio(text) * 0.9
        start = int(at * SAMPLE_RATE)
        audio[start:start + len(said)] += said[: len(audio) - start]
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    print(f"wrote {out}: {LENGTH_S:.0f} s, {len(LINES)} lines")


def run(url: str, wav: Path, out: Path, width: int) -> int:
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    tag = "phone" if width < 600 else "desktop"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                                           f"--use-file-for-fake-audio-capture={wav}%noloop", "--autoplay-policy=no-user-gesture-required"])
        context = browser.new_context(viewport={"width": width, "height": 900 if width >= 600 else 844}, device_scale_factor=1)
        context.grant_permissions(["microphone"])
        page = context.new_page()
        page.on("console", lambda m: problems.append(f"console {m.type}: {m.text}") if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
        page.on("requestfailed", lambda r: problems.append(f"request failed: {r.url} {r.failure}"))
        page.goto(url, wait_until="networkidle")
        page.screenshot(path=str(out / f"{tag}-0-ready.png"), full_page=True)
        page.click("#start")
        started = time.time()
        shots = {17.5: "1-read-back", 31.0: "2-barge-in", 46.0: "3-hand-off"}
        for at, name in shots.items():
            page.wait_for_timeout(max(0, int((started + at - time.time()) * 1000)))
            page.screenshot(path=str(out / f"{tag}-{name}.png"), full_page=True)
        deadline = time.time() + 60  # polled from here: the page's CSP rightly refuses the eval wait_for_function needs
        while not page.inner_text("#line-state").startswith("ended") and time.time() < deadline:
            page.wait_for_timeout(500)
        ended = page.inner_text("#line-state")
        page.screenshot(path=str(out / f"{tag}-4-ended.png"), full_page=True)
        log = page.inner_text("#log")
        page.click("#nav-calls")
        page.wait_for_selector("#call-list .call-item")
        page.click("#call-list .call-item")
        page.wait_for_selector("#call-detail .transcript li")
        page.screenshot(path=str(out / f"{tag}-5-your-call.png"), full_page=True)
        browser.close()
    print(f"{ended}; the log:\n{log}\n")
    print("\n".join(problems) or "no console errors, page errors or failed requests")
    return 1 if problems else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="step", required=True)
    w = sub.add_parser("wav")
    w.add_argument("out", type=Path)
    w.add_argument("--models", type=Path, default=Path("models"))
    r = sub.add_parser("run")
    r.add_argument("url")
    r.add_argument("wav", type=Path)
    r.add_argument("--out", type=Path, default=Path("/tmp/journey"))
    r.add_argument("--width", type=int, default=1440)
    a = p.parse_args()
    if a.step == "wav":
        make_wav(a.out, a.models)
        return 0
    return run(a.url, a.wav.resolve(), a.out, a.width)


if __name__ == "__main__":
    raise SystemExit(main())
