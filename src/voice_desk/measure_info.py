"""Where a measurement ran: the machine, the operating system and the versions that matter."""

from __future__ import annotations

import os
import platform
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any


def _cpu() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    if sys.platform.startswith("linux"):  # platform.processor() says only "x86_64" here
        try:
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def _version(p: str) -> str | None:
    try:
        return version(p)
    except PackageNotFoundError:
        return None


def describe() -> dict[str, Any]:
    return {
        "measured_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "cpu": _cpu(), "logical_cpus": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})", "python": platform.python_version(),
        "packages": {p: _version(p) for p in ("voice-desk", "numpy", "onnxruntime", "faster-whisper", "piper-tts", "fastapi")},
    }
