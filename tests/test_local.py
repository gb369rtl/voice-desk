"""The agent on a local model: Ollama, LM Studio, llama.cpp or vLLM on the user's own machine, through agentllm's
`local:` provider, with no API key and no API cost.

Self-hosters want any model, and a fully local desk (docs/market-gaps.md). These tests run against a fake
OpenAI-compatible server on localhost (tests/fake_openai.py), which streams as those servers do; nothing is installed
and nothing is downloaded. The desk's rules in code (read-back, the claim check, the hand-off) do not depend on which
model answers, and these check that they hold on this one too.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from fake_openai import FakeLocal
from voice_desk.runtime import choose_agent
from voice_desk.server import app, standin_engines
from voice_desk.store import Store


@pytest.fixture
def local(monkeypatch):
    with FakeLocal() as fake:
        monkeypatch.setenv("LOCAL_LLM_BASE_URL", fake.url)
        monkeypatch.delenv("LOCAL_LLM_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-the-users-openai-key")  # must never reach a local server
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        yield fake


def test_a_local_model_answers_with_no_key(local):
    make, spec, why = choose_agent("local:qwen3:8b", env={})
    assert spec == "local:qwen3:8b" and "local model" in why and "no API cost" in why
    agent = make(None)
    assert agent.effort is None  # effort is left to the local server


def test_no_local_server_means_the_stand_in_and_says_where_it_looked(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:9/v1")  # nothing listens on the discard port
    _, spec, why = choose_agent("local:qwen3:8b", env={})
    assert spec is None and "No local model server at http://127.0.0.1:9/v1" in why and "rule-based stand-in" in why


def test_a_model_the_server_does_not_have_is_said_plainly(local):
    _, spec, why = choose_agent("local:llama3.2", env={})
    assert spec is None and "has no model 'llama3.2'" in why and "ollama pull llama3.2" in why


def test_compat_needs_its_base_url(monkeypatch):
    monkeypatch.delenv("COMPAT_LLM_BASE_URL", raising=False)
    _, spec, why = choose_agent("compat:some-model", env={})
    assert spec is None and "COMPAT_LLM_BASE_URL" in why


def test_a_whole_call_on_a_local_model_keeps_the_desks_rules(local, tmp_path):
    make, spec, _ = choose_agent("local:qwen3:8b", env={})
    config = {"version": None, "engines": {"mode": "standin", "standin": True, "reason": "", "stages": []},
              "agent": {"spec": spec, "standin": False, "label": spec, "reason": "", "effort": None}, "notes": []}
    c = TestClient(app(standin_engines, make, Store(tmp_path / "calls.db"), config=config))
    seen: list[dict] = []
    with c.websocket_connect("/ws") as ws:
        def until(kind, text=""):
            for _ in range(3000):
                msg = ws.receive()
                if msg.get("bytes"):
                    continue
                m = json.loads(msg["text"])
                seen.append(m)
                if m["type"] == kind and text in m.get("text", ""):
                    return m
            raise AssertionError(kind)

        ws.send_text(json.dumps({"type": "typed", "text": "Where is my order? It's 4471."}))
        assert "Just to check" in until("sentence", "Just to check")["text"]  # read back in code, whichever model
        ws.send_text(json.dumps({"type": "typed", "text": "Yes, that's right."}))
        until("sentence", "delivered")
        ws.send_text(json.dumps({"type": "typed", "text": "Great, can you book me in for Friday too?"}))
        blocked = until("claim_blocked")
        ws.send_text(json.dumps({"type": "hangup"}))
    assert blocked["said"] == "All done, you're booked in for Friday at 2 pm."
    spend = [m for m in seen if m["type"] == "spend"][-1]
    assert spend["usd"] == 0 and spend["billing"] == "local" and spend["input_tokens"] > 0
    looked_up = [b for p, h, b in local.requests if p == "/v1/chat/completions"]
    assert looked_up and all(h.get("authorization") == "Bearer not-needed" for p, h, b in local.requests if p == "/v1/chat/completions")
    assert not any("sk-the-users-openai-key" in json.dumps(h) for _, h, _ in local.requests)
