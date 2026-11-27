"""The agent: a short tool loop whose answer streams out as text, sentence by sentence.

Two rules are enforced in code rather than left to the model:

- Read-back. A lookup by order number, or by name and date, does not run until the
  caller has confirmed the value as it was read back to them. The first time the model
  asks for a lookup with a new value, the tool is not run: the agent reads the value back
  ("Just to check, that's order four four seven one?") and waits. Speech recognition
  gets identifiers wrong often enough that acting on one unconfirmed is not acceptable.
- What was heard. After each answer the session tells the agent how much of it the
  caller actually heard; the history keeps only that.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .desk import TOOLS, Desk, ToolFailed, digits_in, spell
from .llm import LLM, AssistantMessage, Message, ToolResult, ToolResultsMessage, UserMessage

SYSTEM = """You are the voice of a furniture shop's support line. Everything you write is spoken aloud.

- Answer in one to three short sentences. No lists, no markdown, no emoji.
- Order numbers are digits only. Ask for the order number if you need it and do not have it.
- Use the tools for order status, bookings and help articles. Never guess an order's status.
- Answer questions about returns, damage, delivery or any other policy only from the article search_articles returns. If it returns no article, say you don't know and offer to pass the caller to a colleague. Never make up a policy.
- If a lookup tool says the value is waiting for the caller to confirm it, do not call it again until they have confirmed.
- If a tool fails, apologise once and offer to pass the caller to a colleague.
- If the caller asks for a person, or the question is beyond these tools, call transfer with a one-sentence summary.
- If you did not understand, ask the caller to say it again."""

YES = re.compile(r"\b(yes|yeah|yep|yup|correct|right|that's it|that is it|exactly|sure|affirmative|uh-huh|it is)\b", re.IGNORECASE)
NO = re.compile(r"\b(no|nope|wrong|not right|incorrect|that's not)\b", re.IGNORECASE)

BRIDGE = {"lookup_order": "Let me check that order.", "find_booking": "Let me find that booking.",
          "search_articles": "Let me look that up.", "transfer": ""}


@dataclass
class ReadBack:
    """Values the caller has confirmed, and the one waiting for an answer."""

    confirmed: set[str] = field(default_factory=set)
    pending: str | None = None
    log: list[dict[str, Any]] = field(default_factory=list)

    def caller_said(self, text: str) -> None:
        if self.pending is None:
            return
        new = digits_in(text)
        if new and new != self.pending:
            self.log.append({"value": self.pending, "outcome": "corrected", "to": new})
            self.pending = None
        elif YES.search(text) and not NO.search(text):
            self.confirmed.add(self.pending)
            self.log.append({"value": self.pending, "outcome": "confirmed"})
            self.pending = None
        elif NO.search(text):
            self.log.append({"value": self.pending, "outcome": "rejected"})
            self.pending = None

    @staticmethod
    def key(tool: str, args: dict[str, Any]) -> tuple[str, str] | None:
        """The value that must be confirmed before this tool runs, and how to read it back."""
        if tool == "lookup_order":
            digits = re.sub(r"\D", "", str(args.get("order_id", "")))
            return digits, f"Just to check, that's order {spell(digits)}. Is that right?" if digits else "What's the order number?"
        if tool == "find_booking":
            value = f"{str(args.get('name', '')).strip().lower()}|{str(args.get('date', '')).strip().lower()}"
            return value, f"Just to check, a booking under {str(args.get('name', '')).strip().title()} on {str(args.get('date', '')).strip().title()}. Is that right?"
        return None


@dataclass
class TurnResult:
    spoken: list[str]  # pieces of text in the order they were handed to speech
    stop: str  # end | readback | transfer | cancelled | error
    tools: list[dict[str, Any]] = field(default_factory=list)
    transfer_summary: str | None = None
    first_text_ms: float | None = None


class Agent:
    def __init__(self, llm: LLM, desk: Desk | None = None, *, max_steps: int = 4, max_tokens: int = 400, effort: str | None = None):
        self.llm, self.desk = llm, desk or Desk()
        self.max_steps, self.max_tokens, self.effort = max_steps, max_tokens, effort
        self.history: list[Message] = []
        self.readback = ReadBack()
        self.segments: list[tuple[int | None, str]] = []  # this turn's spoken pieces: (history index of their message, or None; text)
        self.turn_start = 0
        self.readback_before: tuple[set[str], str | None, int] = (set(), None, 0)

    def respond(self, caller_text: str, on_text: Callable[[str], None], on_tool: Callable[[str, dict, str], None],
                cancelled: threading.Event, preface: str | None = None) -> TurnResult:
        """Run one turn. Text goes to on_text as it streams; on_tool(name, args, phase) marks tool starts and ends.
        `preface` is a fixed line said before the model's answer (the AI disclosure, when the greeting was cut short);
        the caller hears it, but it is not put in the model's mouth."""
        self.turn_start = len(self.history)
        self.readback_before = (set(self.readback.confirmed), self.readback.pending, len(self.readback.log))
        self.readback.caller_said(caller_text)
        self.history.append(UserMessage(caller_text))
        self.segments = []
        result = TurnResult([], "end")
        owner: list[int | None] = [None]  # the streamed text belongs to the message appended next

        def text(piece: str, who: int | None | str = "stream") -> None:
            result.spoken.append(piece)
            self.segments.append((owner[0] if who == "stream" else who, piece))
            on_text(piece)

        if preface:
            text(preface, None)
        for _ in range(self.max_steps):
            spoken_before = len(result.spoken)
            owner[0] = len(self.history)

            resp = self.llm.stream(system=SYSTEM, messages=self.history, tools=TOOLS, on_text=text, cancelled=cancelled.is_set,
                                   max_tokens=self.max_tokens, effort=self.effort)
            if result.first_text_ms is None:
                result.first_text_ms = resp.extra.get("first_text_ms")
            self.history.append(resp.message)
            if resp.stop == "cancelled" or cancelled.is_set():
                result.stop = "cancelled"
                return result
            if not resp.message.tool_calls:
                return result
            outputs = []
            for call in resp.message.tool_calls:
                need = ReadBack.key(call.name, call.arguments)
                if need is not None and need[0] not in self.readback.confirmed:
                    # Not run: read the value back and wait for the caller.
                    self.readback.pending = need[0] or None
                    self.readback.log.append({"value": need[0], "outcome": "read back", "line": need[1]})
                    outputs.append(ToolResult(call.id, call.name, "Not looked up yet: the value was read back to the caller, "
                                                                  "who has not confirmed it. Wait for their answer.", False))
                    result.tools.append({"tool": call.name, "arguments": call.arguments, "status": "read back"})
                    result.stop = "readback"
                    continue
                if len(result.spoken) == spoken_before and BRIDGE.get(call.name):
                    text(BRIDGE[call.name] + " ", None)  # the caller hears something while the tool runs; it is not the model's
                on_tool(call.name, call.arguments, "start")
                t0 = time.perf_counter()
                try:
                    value = self.desk.run(call.name, call.arguments, cancelled)
                    status, content = "ok", json.dumps(value)
                except ToolFailed as exc:
                    value, status, content = str(exc), "cancelled" if cancelled.is_set() else "failed", f"The tool failed: {exc}"
                ms = (time.perf_counter() - t0) * 1000
                on_tool(call.name, call.arguments, status)
                result.tools.append({"tool": call.name, "arguments": call.arguments, "status": status, "result": value, "ms": round(ms, 1)})
                outputs.append(ToolResult(call.id, call.name, content, status != "ok"))
                if call.name == "transfer" and status == "ok":
                    result.stop, result.transfer_summary = "transfer", str(call.arguments.get("summary", ""))
            self.history.append(ToolResultsMessage(tuple(outputs)))
            if cancelled.is_set():
                result.stop = "cancelled"
                return result
            if result.stop in ("readback", "transfer"):
                # The read-back line, or the hand-off line, is spoken and stands as the agent's words for this turn.
                line = self.readback.log[-1]["line"] if result.stop == "readback" else "I'll pass you to a colleague now. Please hold."
                lead = " " if result.spoken and not result.spoken[-1].endswith(" ") else ""
                self.history.append(AssistantMessage(line))
                text(lead + line, len(self.history) - 1)
                return result
        return result

    def undo_turn(self) -> None:
        """Forget the last turn entirely: the caller had not finished speaking when it started."""
        del self.history[self.turn_start:]
        confirmed, pending, n = self.readback_before
        self.readback.confirmed, self.readback.pending = confirmed, pending
        del self.readback.log[n:]
        self.segments = []

    def keep_heard(self, heard_chars: int) -> str:
        """Cut this turn's spoken text down to the first `heard_chars` characters the caller heard,
        message by message, never keeping half a word. Returns the text that was heard."""
        remaining = heard_chars
        heard: list[str] = []
        per_message: dict[int, str] = {}
        for owner, piece in self.segments:
            take = piece if remaining >= len(piece) else piece[:max(remaining, 0)]
            if len(take) < len(piece) and not piece[len(take)].isspace():  # the cut fell inside a word: drop that word
                space = take.rfind(" ")
                take = take[:space + 1] if space >= 0 else ""
            remaining -= len(piece)
            heard.append(take)
            if owner is not None:
                per_message[owner] = per_message.get(owner, "") + take
        for index in sorted({o for o, _ in self.segments if o is not None}):
            m = self.history[index] if index < len(self.history) else None
            if not isinstance(m, AssistantMessage):
                continue
            kept = per_message.get(index, "").rstrip()
            if kept == m.text.rstrip():
                continue
            # Edited text cannot be replayed with the provider's own record of the reply, so that record is dropped.
            self.history[index] = AssistantMessage((kept + " " if kept else "") + "[the caller interrupted here]", m.tool_calls)
        return "".join(heard)
