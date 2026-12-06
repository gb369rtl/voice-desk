"""The call console's behaviour while a call connects, run against the real client.js and console.html.

The console is plain JavaScript with no build step and no JavaScript dependencies, so its tests are `node --test` files
in tests/web_client/ (a fake page in Node: the real element ids and client.js, fakes for the WebSocket, the microphone
and the timers). This runs them with the rest of the suite. Without Node on the machine they are skipped; CI has it.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

TESTS = sorted((Path(__file__).parent / "web_client").glob("*.test.mjs"))


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_the_console_while_a_call_connects() -> None:
    assert TESTS, "tests/web_client has no *.test.mjs files"
    run = subprocess.run(["node", "--test", *map(str, TESTS)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
