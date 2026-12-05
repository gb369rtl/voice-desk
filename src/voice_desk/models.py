"""The speech models' files: where they come from, whether they are here, and fetching them.

    voice-desk models list      the files, their sizes, licences, sources, and which are present
    voice-desk models fetch     downloads what is missing into the models folder

Everything lands in one folder (models/ by default, VOICE_DESK_MODELS or --models to
move it), including faster-whisper's model, which is kept in Hugging Face's cache layout
under models/whisper. A download goes to a .part file first and is checked against its
SHA-256 before it is used, so neither a broken download nor a file changed upstream is
taken for the model this project measured; faster-whisper's model is pinned to a revision.

The Docker image fetches the models serving needs at build time, with this file alone:

    python -I models.py /app/models      # the serving set; exits 1 if any is missing or wrong
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path

DEFAULT_DIR = "models"
WHISPER = "base.en"  # the size measured in RESULTS.md: about 145 MB, quick enough on a CPU
WHISPER_REVISIONS = {"base.en": "3d3d5dee26484f91867d81cb899cfcf72b96be6c"}  # Systran/faster-whisper-base.en, as measured
# name: (where it comes from, its size, its licence, its SHA-256 as downloaded on 2026-11-25 and measured since).
# A downloaded file whose SHA-256 differs is reported, and not used.
# Every URL names a commit, not a branch: on 2026-12-01 upstream retrained the en_GB-alan voice under the same name, and a
# URL on `main` no longer served the file that was measured. The Piper voices are at the last commit of rhasspy/piper-voices
# before that (2026-11-30). en_GB-alan is the simulated caller of the test calls only: it is not in the Docker image, and
# its model card now reads "All rights reserved ... Not licensed for commercial use" (README, "With real speech models").
MODEL_FILES = {
    "silero_vad.onnx": ("https://github.com/snakers4/silero-vad/raw/57053ec6ef95ab4704d380e3ff5b98c2f093586c/src/silero_vad/data/silero_vad.onnx", "about 2 MB", "MIT",
                        "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"),
    "smart-turn-v3.onnx": ("https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx", "about 8 MB", "BSD-2-Clause",
                           "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"),
    "en_US-lessac-medium.onnx": ("https://huggingface.co/rhasspy/piper-voices/resolve/a2a2ad2739cb8a08e4fca97d6d08cd635d8333b7/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
                                 "about 63 MB", "voice: see its model card", "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f"),
    "en_US-lessac-medium.onnx.json": ("https://huggingface.co/rhasspy/piper-voices/resolve/a2a2ad2739cb8a08e4fca97d6d08cd635d8333b7/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
                                      "about 5 KB", "voice: see its model card", "efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0"),
    # A second voice, for the simulated caller in the test calls, so caller and agent do not share a voice.
    "en_GB-alan-medium.onnx": ("https://huggingface.co/rhasspy/piper-voices/resolve/a2a2ad2739cb8a08e4fca97d6d08cd635d8333b7/en/en_GB/alan/medium/en_GB-alan-medium.onnx",
                               "about 63 MB", "all rights reserved upstream: the test caller only", "0a309668932205e762801f1efc2736cd4b0120329622adf62be09e56339d3330"),
    "en_GB-alan-medium.onnx.json": ("https://huggingface.co/rhasspy/piper-voices/resolve/a2a2ad2739cb8a08e4fca97d6d08cd635d8333b7/en/en_GB/alan/medium/en_GB-alan-medium.onnx.json",
                                    "about 5 KB", "all rights reserved upstream: the test caller only", "c0f0d124e5895c00e7c03b35dcc8287f319a6998a365b182deb5c8e752ee8c1e"),
    # Noise suppression (`serve --denoise dtln`): DTLN's two networks, pinned to a commit of the authors' repository.
    "dtln_model_1.onnx": ("https://github.com/breizhn/DTLN/raw/1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc/pretrained_model/model_1.onnx",
                          "about 1.5 MB", "MIT", "22b91cae3855e5a0620e66a917ca6c82c58db0e842c770f58d86751c5e8d4ae3"),
    "dtln_model_2.onnx": ("https://github.com/breizhn/DTLN/raw/1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc/pretrained_model/model_2.onnx",
                          "about 2.5 MB", "MIT", "e20c92f9233fccf29cddf86970d0d0161a03aebccc26d6f4d5639c4d5ec2e639"),
}
SERVE_FILES = ("silero_vad.onnx", "en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json")
DENOISE_FILES = ("dtln_model_1.onnx", "dtln_model_2.onnx")  # 4 MB; in the image so `--denoise dtln` works with no network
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


def missing_denoiser(models: Path) -> list[str]:
    """The noise suppressor's files that are not here."""
    return [f for f in DENOISE_FILES if not present(models, f)]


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
    for name, (url, size, licence, *_) in MODEL_FILES.items():
        lines.append(f"{'here   ' if present(models, name) else 'missing'} {name:30} {size:>12}  {licence:26} {url}")
    lines.append(f"{'here   ' if whisper_present(models, whisper) else 'missing'} {'faster-whisper ' + whisper:30} "
                 f"{'about 145 MB' if whisper == 'base.en' else '':>12}  {'MIT':26} Hugging Face Systran/faster-whisper-{whisper}")
    return lines


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(models: Path, whisper: str = WHISPER, log: Callable[[str], None] = print, serve_only: bool = False) -> list[str]:
    """Download whatever is missing (with `serve_only`, only what `serve` needs). Returns the problems, one sentence
    each; an empty list means everything is here."""
    models.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    for name, (url, size, _, *checksum) in MODEL_FILES.items():
        target = models / name
        if present(models, name) or (serve_only and name not in SERVE_FILES + DENOISE_FILES):
            continue
        log(f"fetching {name} ({size}) ...")
        part = target.with_name(target.name + ".part")
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            if checksum and (got := sha256(part)) != checksum[0]:
                part.unlink(missing_ok=True)
                problems.append(f"{name} was downloaded but is not the file this project measured (SHA-256 {got[:12]}..., "
                                f"expected {checksum[0][:12]}...); it was not kept")
                continue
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
                download_model(whisper, cache_dir=str(models / "whisper"), revision=WHISPER_REVISIONS.get(whisper))
            except Exception as exc:  # huggingface_hub raises its own errors for network and missing repos
                problems.append(f"faster-whisper {whisper} could not be downloaded ({type(exc).__name__}: {exc})")
    return problems


if __name__ == "__main__":  # the Docker build: python -I models.py <folder>
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR)
    found = fetch(folder, WHISPER, serve_only=True)
    for problem in found:
        print(f"problem: {problem}", file=sys.stderr)
    missing = missing_for_serving(folder, WHISPER)
    for name in missing:
        print(f"missing: {name}", file=sys.stderr)
    raise SystemExit(1 if found or missing else 0)
