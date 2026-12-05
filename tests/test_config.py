"""Honest configuration: what the server runs, why, and that a key is never shown."""

from __future__ import annotations

import json
import struct

import pytest
from fastapi.testclient import TestClient

from voice_desk import cli, models
from voice_desk.agent import Agent
from voice_desk.llm import ScriptedLLM
from voice_desk.runtime import choose_agent, choose_engines, resolve
from voice_desk.server import app, default_agent, standin_engines
from voice_desk.store import Store

FAKE_KEY = "sk-test-not-a-real-key-123"


def test_config_and_health_say_what_runs(tmp_path):
    c = TestClient(app(standin_engines, default_agent(None), Store(tmp_path / "calls.db")))
    cfg = c.get("/api/config").json()
    assert cfg["engines"]["standin"] and cfg["agent"]["standin"] and cfg["agent"]["label"] == "rule-based stand-in"
    assert {x["kind"]: x["label"] for x in cfg["engines"]["stages"]}["tts"] == "a tone, not speech (stand-in)"
    health = c.get("/healthz").json()
    assert health == {**health, "status": "ok", "engines": "standin", "standin_engines": True, "agent": "rule-based stand-in",
                      "standin_agent": True, "calls_stored": 0}


def test_the_agent_without_a_key_is_the_stand_in_and_says_why(monkeypatch):
    _, spec, why = choose_agent(None, env={})
    assert spec is None and "rule-based stand-in" in why
    _, spec, why = choose_agent("openai:some-model", env={"ANTHROPIC_API_KEY": FAKE_KEY})
    assert spec is None and "OPENAI_API_KEY is not set" in why
    make, spec, why = choose_agent(None, env={"ANTHROPIC_API_KEY": FAKE_KEY})
    assert spec == "anthropic:claude-haiku-5-5" and "Haiku" in why and FAKE_KEY not in why
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)  # the provider's client reads the real environment
    _, spec, _ = choose_agent("gemini:some-model")
    assert spec == "gemini:some-model"
    with pytest.raises(SystemExit):
        choose_agent("no-colon", env={})


def test_a_key_in_the_environment_is_never_served(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    setup = resolve("standin", tmp_path)
    c = TestClient(app(setup.make_engines, setup.make_agent, Store(tmp_path / "calls.db"), config=setup.describe()))
    for route in ("/api/config", "/healthz", "/"):
        assert FAKE_KEY not in c.get(route).text
    assert c.get("/api/config").json()["agent"]["label"] == "anthropic:claude-haiku-5-5"


def test_engines_fall_back_to_stand_ins_and_say_why(tmp_path):
    make, why, _ = choose_engines("auto", tmp_path / "empty")
    assert make().describe()["tts"] == "tone"
    assert why.startswith("Stand-ins, because") and ("voice-desk models fetch" in why or "uv sync --extra speech" in why)
    make, why, _ = choose_engines("standin", tmp_path)
    assert make().describe()["asr"] == "scripted" and "as asked" in why
    with pytest.raises(SystemExit):
        choose_engines("local", tmp_path / "empty")
    make, _, notes = choose_engines("standin", tmp_path, turn="smart-turn")
    assert make().describe()["turn"].startswith("silence+text") and "Smart Turn" in notes[0]


def test_a_failed_download_leaves_nothing_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "MODEL_FILES", {"silero_vad.onnx": ((tmp_path / "nowhere.onnx").as_uri(), "about 2 MB", "MIT"),
                                                "here.onnx": ("file:///unused", "1 KB", "MIT")})
    monkeypatch.setattr(models, "whisper_present", lambda *_: True)
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "here.onnx").write_bytes(b"model")
    problems = models.fetch(tmp_path / "m", log=lambda _: None)
    assert len(problems) == 1 and "silero_vad.onnx could not be downloaded" in problems[0]
    assert sorted(p.name for p in (tmp_path / "m").iterdir()) == ["here.onnx"]
    (tmp_path / "src.onnx").write_bytes(b"silero")
    monkeypatch.setattr(models, "MODEL_FILES", {"silero_vad.onnx": ((tmp_path / "src.onnx").as_uri(), "about 2 MB", "MIT")})
    assert models.fetch(tmp_path / "m", log=lambda _: None) == []
    assert (tmp_path / "m" / "silero_vad.onnx").read_bytes() == b"silero"


def test_serve_takes_host_and_port_from_flags_or_the_environment(tmp_path, monkeypatch):
    import uvicorn

    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda api, host, port, log_level: seen.update(host=host, port=port, api=api))
    monkeypatch.setenv("VOICE_DESK_HOST", "0.0.0.0")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert cli.main(["serve", "--engines", "standin", "--port", "8039", "--db", str(tmp_path / "c.db")]) == 0
    assert seen["host"] == "0.0.0.0" and seen["port"] == 8039
    assert TestClient(seen["api"]).get("/healthz").json()["engines"] == "standin"


def test_a_model_that_fails_is_said_on_the_line_and_in_the_log(tmp_path):
    def broken(_request):
        raise RuntimeError("the provider said no")

    store = Store(tmp_path / "calls.db")
    c = TestClient(app(standin_engines, lambda desk: Agent(ScriptedLLM(broken), desk), store))
    with c.websocket_connect("/ws") as ws:
        seen = []
        ws.send_text(json.dumps({"type": "typed", "text": "Where is my order?"}))
        for _ in range(400):
            msg = ws.receive()
            if msg.get("bytes"):
                struct.unpack("<II", msg["bytes"][:8])
                continue
            m = json.loads(msg["text"])
            seen.append(m)
            if m["type"] == "sentence" and "colleague" in m["text"]:
                break
        ws.send_text(json.dumps({"type": "hangup"}))
    errors = [m for m in seen if m["type"] == "agent_error"]
    assert errors and "RuntimeError: the provider said no" in errors[0]["message"]
    call_id = c.get("/api/calls").json()[0]["id"]
    rows = c.get(f"/api/calls/{call_id}/transcript").json()["rows"]
    assert any("the provider said no" in e for r in rows if r["who"] == "agent" for e in r["errors"])


def test_a_downloaded_model_that_is_not_the_measured_file_is_not_kept(tmp_path, monkeypatch):
    """Each model file in the table carries the SHA-256 of the file this project measured; a download that differs (a
    file changed upstream, a page in its place) is reported and removed, so `serve` never takes it for the model."""
    import hashlib

    (tmp_path / "src.onnx").write_bytes(b"silero")
    good = hashlib.sha256(b"silero").hexdigest()
    monkeypatch.setattr(models, "whisper_present", lambda *_: True)
    monkeypatch.setattr(models, "MODEL_FILES", {"silero_vad.onnx": ((tmp_path / "src.onnx").as_uri(), "about 2 MB", "MIT", "0" * 64)})
    problems = models.fetch(tmp_path / "m", log=lambda _: None)
    assert len(problems) == 1 and "not the file this project measured" in problems[0]
    assert list((tmp_path / "m").iterdir()) == []
    monkeypatch.setattr(models, "MODEL_FILES", {"silero_vad.onnx": ((tmp_path / "src.onnx").as_uri(), "about 2 MB", "MIT", good)})
    assert models.fetch(tmp_path / "m", log=lambda _: None) == [] and (tmp_path / "m" / "silero_vad.onnx").read_bytes() == b"silero"
    monkeypatch.undo()
    assert all(len(entry) == 4 and len(entry[3]) == 64 for entry in models.MODEL_FILES.values())  # every real file is pinned


def test_every_model_download_is_pinned_to_a_revision_not_a_branch():
    """A file's SHA-256 says what it must be, but a URL on `main` or `master` stops serving it when upstream changes it:
    on 2026-12-01 the Piper voice used for the test caller was retrained and re-licensed under the same name, and a fresh
    `voice-desk models fetch` (and CI's on-demand measurement) failed its hash check."""
    import re

    from voice_desk import models

    for name, (url, *_rest) in models.MODEL_FILES.items():
        assert not re.search(r"/(?:resolve|raw)/(?:main|master)/", url), f"{name} is fetched from a branch: {url}"
        assert re.search(r"/(?:resolve|raw)/[0-9a-f]{40}/", url), f"{name} is not pinned to a commit: {url}"
