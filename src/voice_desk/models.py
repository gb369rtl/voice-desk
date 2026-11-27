"""The speech models' files: where they come from, whether they are here, and fetching them.

    voice-desk models list      the files, their sizes, licences, sources, and which are present
    voice-desk models fetch     downloads what is missing into the models folder

Everything lands in one folder (models/ by default, VOICE_DESK_MODELS or --models to
move it), including faster-whisper's model, which is kept in Hugging Face's cache layout
under models/whisper. A download goes to a .part file first, so a broken one is never
taken for a model.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import urllib.request
from collections.abc import Callable
from pathlib import Path

DEFAULT_DIR = "models"
WHISPER = "base.en"  # the size measured in RESULTS.md: about 145 MB, quick enough on a CPU
MODEL_FILES = {
    "silero_vad.onnx": ("https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx", "about 2 MB", "MIT"),
    "smart-turn-v3.onnx": ("https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx", "about 8 MB", "BSD-2-Clause"),
    "en_US-lessac-medium.onnx": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
                                 "about 63 MB", "voice: see its model card"),
    "en_US-lessac-medium.onnx.json": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
                                      "about 5 KB", "voice: see its model card"),
    # A second voice, for the simulated caller in the test calls, so caller and agent do not share a voice.
    "en_GB-alan-medium.onnx": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx",
                               "about 63 MB", "voice: see its model card"),
    "en_GB-alan-medium.onnx.json": ("https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx.json",
                                    "about 5 KB", "voice: see its model card"),
}
SERVE_FILES = ("silero_vad.onnx", "en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json")
SPEECH_PACKAGES = {"onnxruntime": "onnxruntime", "faster_whisper": "faster-whisper", "piper": "piper-tts"}


def models_dir(path: str | Path | None = None) -> Path:
    return Path(path or os.environ.get("VOICE_DESK_MODELS") or DEFAULT_DIR)


def missing_packages() -> list[str]:
    """The speech extra's packages that are not installed (`uv sync --extra speech` installs them)."""
    return [dist for module, dist in SPEECH_PACKAGES.items() if importlib.util.find_spec(module) is None]


def whisper_dir(models: Path, name: str) -> Path:
    return models / "whisper" / f"models--Systran--faster-whisper-{name}"


def whisper_present(models: Path, name: str = WHISPER) -> bool:
    return any((snap / "model.bin").is_file() for snap in (whisper_dir(models, name) / "snapshots").glob("*"))


def present(models: Path, name: str) -> bool:
    f = models / name
    return f.is_file() and f.stat().st_size > 0


def missing_for_serving(models: Path, whisper: str = WHISPER, turn: str = "silence+text") -> list[str]:
    """What the console's real engines need and is not here."""
    missing = [f for f in SERVE_FILES if not present(models, f)]
    if not whisper_present(models, whisper):
        missing.append(f"faster-whisper {whisper}")
    if turn == "smart-turn" and not present(models, "smart-turn-v3.onnx"):
        missing.append("smart-turn-v3.onnx")
    return missing


def listing(models: Path, whisper: str = WHISPER) -> list[str]:
    lines = []
    for name, (url, size, licence) in MODEL_FILES.items():
        lines.append(f"{'here   ' if present(models, name) else 'missing'} {name:30} {size:>12}  {licence:26} {url}")
    lines.append(f"{'here   ' if whisper_present(models, whisper) else 'missing'} {'faster-whisper ' + whisper:30} "
                 f"{'about 145 MB' if whisper == 'base.en' else '':>12}  {'MIT':26} Hugging Face Systran/faster-whisper-{whisper}")
    return lines


def fetch(models: Path, whisper: str = WHISPER, log: Callable[[str], None] = print) -> list[str]:
    """Download whatever is missing. Returns the problems, one sentence each; an empty list means everything is here."""
    models.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    for name, (url, size, _) in MODEL_FILES.items():
        target = models / name
        if present(models, name):
            continue
        log(f"fetching {name} ({size}) ...")
        part = target.with_name(target.name + ".part")
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            part.replace(target)
        except OSError as exc:  # URLError and timeouts are OSErrors
            part.unlink(missing_ok=True)
            problems.append(f"{name} could not be downloaded ({exc})")
    if not whisper_present(models, whisper):
        try:
            from faster_whisper import download_model
        except ImportError:
            problems.append(f"faster-whisper {whisper} was not fetched: the speech extra is not installed (uv sync --extra speech)")
        else:
            log(f"fetching faster-whisper {whisper} ...")
            try:
                download_model(whisper, cache_dir=str(models / "whisper"))
            except Exception as exc:  # huggingface_hub raises its own errors for network and missing repos
                problems.append(f"faster-whisper {whisper} could not be downloaded ({type(exc).__name__}: {exc})")
    return problems
