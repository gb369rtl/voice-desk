"""A real model on the line: Claude Haiku 5.5 and Opus 5.5 set up as the voice loop needs, checked without a key or network.

The coordinator measures their first-words time through `voice-desk measure --llm ...`; these tests make sure that
command and `serve` build the right agent, send what both models accept, and keep the history valid for them.
"""

from __future__ import annotations

import json
import threading

import pytest

from voice_desk import cli
from voice_desk.agent import Agent
from voice_desk.desk import Desk
from voice_desk.llm import LLM, AssistantMessage, Response, ScriptedLLM, ToolCall, Turn, Usage
from voice_desk.llm.anthropic_llm import build_request, to_wire_messages
from voice_desk.runtime import choose_agent

FAKE_KEY = "sk-test-not-a-real-key-456"


@pytest.mark.parametrize("spec, fallback", [("anthropic:claude-haiku-5-5", False), ("anthropic:claude-opus-5-5", True)])
def test_both_claude_models_are_built_for_the_voice_loop(spec, fallback, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)  # the client reads it; nothing is sent
    make, chosen, _ = choose_agent(spec)
    agent = make(Desk())
    assert chosen == spec and agent.llm.model == spec.split(":")[1] and agent.llm._fallback is fallback
    assert agent.effort == "low"  # the default for the voice loop: first words matter more than depth here
    assert agent.max_tokens >= 4096  # adaptive thinking counts against it: 400 left no room for the answer
    make, _, _ = choose_agent(spec, effort="medium")
    assert make(Desk()).effort == "medium"


def test_other_providers_get_no_effort_unless_asked(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    make, _, _ = choose_agent("openai:some-model")
    assert make(Desk()).effort is None


def test_the_request_has_effort_and_nothing_either_model_rejects():
    req = build_request(model="claude-opus-5-5", system="s", messages=[], tools=[], max_tokens=4096, json_schema=None, effort="low")
    assert req["output_config"] == {"effort": "low"}
    # Opus 5.5 returns 400 for a disabled thinking config, sampling parameters and a forced tool choice
    assert not {"thinking", "temperature", "top_p", "top_k", "tool_choice"} & set(req)


def test_effort_reaches_the_model():
    llm = ScriptedLLM([Turn("Hello.")])
    Agent(llm, Desk(), effort="low").respond("Hi", lambda t: None, lambda *a: None, threading.Event())
    assert llm.requests[0].effort == "low"


class ThinkingLLM(LLM):
    """Answers as Claude does: each reply's own record holds a thinking block, which must be sent back unchanged."""

    provider = "anthropic"

    def __init__(self, turns):
        super().__init__("claude-haiku-5-5")
        self.turns = iter(turns)

    def _complete(self, **kw):
        raise NotImplementedError

    def _stream(self, *, system, messages, tools, max_tokens, effort, on_text, cancelled, started):
        text, calls = next(self.turns)
        if text:
            on_text(text)
        tool_calls = tuple(ToolCall(f"t{i}", name, args) for i, (name, args) in enumerate(calls))
        raw = [{"type": "thinking", "thinking": "", "signature": "bound-to-what-came-before"}]
        raw += [{"type": "text", "text": text}] if text else []
        raw += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in tool_calls]
        msg = AssistantMessage(text, tool_calls, raw=raw, provider="anthropic")
        return Response(msg, "tool_use" if calls else "end", Usage(), "anthropic", self.model, 1.0, None, {"first_text_ms": 1.0})


def thinking_blocks(history) -> list[int]:
    wire = to_wire_messages(history)
    return [i for i, m in enumerate(wire) if isinstance(m["content"], list) and any(b.get("type") == "thinking" for b in m["content"])]


def test_after_a_cut_in_the_history_sent_back_stays_valid_for_claude():
    # Claude rejects a thinking block whose earlier conversation was edited, so once the cut edits a reply, that reply
    # and every later one go back without their thinking blocks; earlier replies keep theirs.
    agent = Agent(ThinkingLLM([("Hi there. How can I help?", []),
                               ("Let me look at that now.", [("lookup_order", {"order_id": "4471"})]),
                               ("", [("search_articles", {"query": "delivery times"})]),  # a reply with no words to cut
                               ("Order four four seven one was delivered on Tuesday.", [])]), Desk())
    agent.readback.confirmed.add("4471")
    agent.respond("Hello", lambda t: None, lambda *a: None, threading.Event())
    assert thinking_blocks(agent.history) == [1]
    agent.respond("Where is order 4471?", lambda t: None, lambda *a: None, threading.Event())
    assert thinking_blocks(agent.history) == [1, 3, 5, 7]
    agent.keep_heard(len("Let me look"))  # cut in during the first reply of the turn
    assert thinking_blocks(agent.history) == [1]
    assert agent.history[3].text.startswith("Let me look") and "interrupted" in agent.history[3].text


def test_measure_with_a_model_needs_its_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        cli.main(["measure", "--llm", "anthropic:claude-haiku-5-5", "--only", "returns-question", "--out", str(tmp_path),
                  "--db", str(tmp_path / "c.db")])


def test_measure_runs_a_named_model_and_reports_its_first_words(tmp_path):
    script = tmp_path / "script.json"
    script.write_text(json.dumps([{"tool_calls": [["search_articles", {"query": "returns and refunds"}]]},
                                  {"text": "You can return anything within 30 days for a full refund. Anything else?"}]))
    assert cli.main(["measure", "--llm", f"scripted:{script}", "--only", "returns-question", "--out", str(tmp_path),
                     "--db", str(tmp_path / "c.db")]) == 0
    out = next(tmp_path.glob("calls-standin-silence-text-scripted-*.json"))
    result = json.loads(out.read_text())
    assert result["settings"]["llm"] == f"scripted:{script}" and "rule-based" not in result["settings"]["described"]
    assert result["summary"]["completed"] == 1 and result["summary"]["llm_first_text_ms"]["n"] >= 1
