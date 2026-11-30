"""The agent: a short tool loop whose answer streams out as text, sentence by sentence.

Two rules are enforced in code rather than left to the model:

- Read-back. A lookup by order number, or by name and date, does not run until the
  caller has confirmed the value as it was read back to them. The first time the model
  asks for a lookup with a new value, the tool is not run: the agent reads the value back
  ("Just to check, that's order four four seven one?") and waits. Speech recognition
  gets identifiers wrong often enough that acting on one unconfirmed is not acceptable.
- What was heard. After each answer the session tells the agent how much of it the
  caller actually heard; the history keeps only that.
- Another way in. A number keyed in on the keypad is exact, so it needs no read-back. The
  agent offers the keypad when the caller says a read-back is wrong, and whenever a number
  has failed twice (corrected, rejected or not found).
- A person, at any point. A caller who asks for a person, or says yes when offered one,
  is handed off at once, without asking the model, with a record built in code (handoff.py)
  that a person can act on without asking the caller again.
- A spending cap. With a Spend, every model request's cost is added up, and once the call
  has spent its cap no further request is made (the turn stops with "cap").
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import handoff
from .desk import TOOLS, Desk, ToolFailed, digits_in, spell
from .llm import LLM, AssistantMessage, Message, ToolResult, ToolResultsMessage, Usage, UserMessage
from .sentences import split_all

SYSTEM = """You are the voice of a furniture shop's support line. Everything you write is spoken aloud.

- Answer in one to three short sentences. No lists, no markdown, no emoji.
- Order numbers are digits only. Ask for the order number if you need it and do not have it.
- Do not ask the caller to confirm an order number yourself: call the tool with it. The desk reads the number back to the caller and waits for a yes before the lookup runs.
- Use the tools for order status, bookings and help articles. Never guess an order's status.
- Answer questions about returns, damage, delivery or any other policy only from the article search_articles returns. If it returns no article, say you don't know and offer to pass the caller to a colleague. Never make up a policy.
- If a lookup tool says the value is waiting for the caller to confirm it, do not call it again until they have confirmed.
- If a tool fails, apologise once and offer to pass the caller to a colleague.
- If the caller asks for a person, or the question is beyond these tools, call transfer with a one-sentence summary.
- If you did not understand, ask the caller to say it again."""

YES = re.compile(r"\b(yes|yeah|yep|yup|correct|right|that's it|that is it|exactly|sure|affirmative|uh-huh|it is)\b", re.IGNORECASE)
# A no wins over a yes in the same answer ("Yes... no, it isn't"), and "not" alone is a no: "It is not." used to confirm,
# because "it is" counted as yes. A read-back left unanswered is safe; a wrong one confirmed is not.
NO = re.compile(r"\b(no|nope|nah|not|isn[\u2019']?t|wasn[\u2019']?t|wrong|incorrect|negative|uh-uh|mm-mm)\b", re.IGNORECASE)

BRIDGE = {"lookup_order": "Let me check that order.", "find_booking": "Let me find that booking.",
          "search_articles": "Let me look that up.", "transfer": ""}

# Asking for a person works at any point in the call, whatever the model would have said: 87% of customers say a
# company using AI for service must give access to a person (Gartner, 2026-08).
PERSON = re.compile(r"\b(person|human|someone|somebody|colleague|operator|representative|agent|manager|staff)\b", re.IGNORECASE)
OFFERED_PERSON = re.compile(r"\b(colleague|person|someone|human|team member|specialist)\b[^.!?]*\?$", re.IGNORECASE)
# Speech recognition gets digit strings wrong far more often than words; the keypad does not.
KEYPAD_AFTER_NO = "Sorry, I got that wrong. Please say the order number again, or key it in on your keypad and press the hash key."
KEYPAD_OFFER = "If it's easier, you can key the order number in on your keypad and press the hash key."
HANDOFF_LINE = "I'll put you through to a colleague now, with everything you've told me, so you won't need to repeat it. Please hold."


@dataclass
class ReadBack:
    """Values the caller has confirmed, and the one waiting for an answer."""

    confirmed: set[str] = field(default_factory=set)
    pending: str | None = None
    log: list[dict[str, Any]] = field(default_factory=list)

    def keyed(self, digits: str) -> None:
        """A number keyed in on the keypad: exact, so it is confirmed as it is, and replaces one waiting for its read-back."""
        if self.pending is not None and self.pending != digits:
            self.log.append({"value": self.pending, "outcome": "corrected", "to": digits})
        self.pending = None
        self.confirmed.add(digits)
        self.log.append({"value": digits, "outcome": "keyed"})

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
class Spend:
    """What the model requests of one call have cost, as tokens and dollars, against an optional cap.

    The cost is the price table's (llm/prices.json) for the usage Anthropic reports. An answer cut off by the caller is
    closed before Anthropic reports its full use: its input is known, its output is estimated from the text received,
    and `estimated` says so; any thinking before that text is not counted."""

    cap_usd: float | None = None
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    usd: float = 0.0
    estimated: bool = False
    unpriced: bool = False  # a request whose model is not in the price table: its cost is not in `usd`

    def add(self, usage: Usage, estimated: bool = False) -> None:
        self.requests += 1
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.cache_read_tokens += usage.cache_read_tokens
        self.cache_write_tokens += usage.cache_write_tokens
        if usage.cost_usd is None:
            self.unpriced = self.unpriced or bool(usage.input_tokens or usage.output_tokens)
        else:
            self.usd += usage.cost_usd
        self.estimated = self.estimated or estimated

    @property
    def exceeded(self) -> bool:
        return self.cap_usd is not None and self.usd >= self.cap_usd

    def as_dict(self) -> dict[str, Any]:
        return {"requests": self.requests, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "cache_read_tokens": self.cache_read_tokens, "cache_write_tokens": self.cache_write_tokens,
                "usd": round(self.usd, 6), "cap_usd": self.cap_usd, "exceeded": self.exceeded, "estimated": self.estimated,
                "unpriced": self.unpriced}


@dataclass
class TurnResult:
    spoken: list[str]  # pieces of text in the order they were handed to speech
    stop: str  # end | readback | transfer | cancelled | error | cap (the call's spending cap is spent)
    tools: list[dict[str, Any]] = field(default_factory=list)
    transfer_summary: str | None = None
    first_text_ms: float | None = None
    handoff: dict[str, Any] | None = None  # the hand-off record (handoff.py), when the call was handed to a person
    offered_keypad: bool = False


class Agent:
    # max_tokens counts a model's thinking as well as its answer: Claude Haiku 5.5 and Opus 5.5 think before they write, and
    # 400 could be spent before the first word. The answer's length is kept short by the prompt, not by this ceiling.
    def __init__(self, llm: LLM, desk: Desk | None = None, *, max_steps: int = 4, max_tokens: int = 4096, effort: str | None = None,
                 spend: Spend | None = None):
        self.llm, self.desk = llm, desk or Desk()
        self.max_steps, self.max_tokens, self.effort = max_steps, max_tokens, effort
        self.spend = spend  # the model requests' cost so far, and the cap; None for the rule-based stand-in
        self.on_spend: Callable[[dict[str, Any]], None] | None = None  # told the running total after each request
        self.history: list[Message] = []
        self.said_numbers: set[str] = set()  # identifiers the caller has said or keyed in this call
        self.readback = ReadBack()
        self.segments: list[tuple[int | None, str]] = []  # this turn's spoken pieces: (history index of their message, or None; text)
        self.turn_start = 0
        self.readback_before: tuple[set[str], str | None, int] = (set(), None, 0)
        self.actions: list[dict[str, Any]] = []  # every tool the agent ran in this call, with its result, for the hand-off record
        self.offered_person = False  # the agent's last words offered a person: a "yes" now hands off
        self.number_failures = 0  # order numbers corrected, rejected or not found in this call: from two, the keypad is offered
        self.before: tuple[int, bool, int] = (0, False, 0)
        self.call_id: str | None = None  # set by the call session, so the hand-off record names the call

    def respond(self, caller_text: str, on_text: Callable[[str], None], on_tool: Callable[[str, dict, str], None],
                cancelled: threading.Event, preface: str | None = None, keyed: str | None = None) -> TurnResult:
        """Run one turn. Text goes to on_text as it streams; on_tool(name, args, phase) marks tool starts and ends.
        `preface` is a fixed line said before the model's answer (the AI disclosure, when the greeting was cut short);
        the caller hears it, but it is not put in the model's mouth. `keyed` is a number the caller keyed in on the
        keypad (caller_text then says so, for the model): it is confirmed as it is; "0" asks for a person."""
        self.turn_start = len(self.history)
        self.readback_before = (set(self.readback.confirmed), self.readback.pending, len(self.readback.log))
        self.before = (len(self.actions), self.offered_person, self.number_failures)
        if keyed and keyed != "0":
            self.readback.keyed(keyed)
        else:
            self.readback.caller_said(caller_text)
        for e in self.readback.log[self.readback_before[2]:]:
            if e["outcome"] in ("corrected", "rejected") and "|" not in e["value"]:
                self.number_failures += 1
        self.history.append(UserMessage(caller_text))
        if found := digits_in(caller_text):
            self.said_numbers.add(found)
        self.segments = []
        result = TurnResult([], "end")
        owner: list[int | None] = [None]  # the streamed text belongs to the message appended next

        def text(piece: str, who: int | None | str = "stream") -> None:
            result.spoken.append(piece)
            self.segments.append((owner[0] if who == "stream" else who, piece))
            on_text(piece)

        if preface:
            text(preface, None)
        result = self._turn(caller_text, result, text, owner, on_tool, cancelled, keyed)
        if (result.stop in ("end", "readback") and not result.offered_keypad and self.number_failures >= 2
                and self.number_failures > self.before[2]):  # a number has failed twice: offer another way in
            lead = " " if result.spoken and not result.spoken[-1].endswith(" ") else ""
            text(lead + KEYPAD_OFFER, None)
            result.offered_keypad = True
        last = split_all("".join(result.spoken))[-1:]
        self.offered_person = result.stop in ("end", "error") and bool(last) and bool(OFFERED_PERSON.search(last[0]))
        return result

    def wants_person(self, caller_text: str, keyed: str | None = None) -> str | None:
        """Why the caller is to be handed off now, or None: they asked for a person, or said yes when offered one."""
        if keyed == "0":
            return "The caller pressed 0 on the keypad for a person."
        if keyed:
            return None
        if PERSON.search(caller_text):
            return "The caller asked for a person."
        if self.offered_person and YES.search(caller_text) and not NO.search(caller_text) and not digits_in(caller_text):
            return "The caller said yes when offered a person."
        return None

    def record(self, reason: str, note: str | None = None) -> dict[str, Any]:
        asked = [m.text for m in self.history if isinstance(m, UserMessage)]
        return handoff.build(reason, asked, self.readback.log, self.readback.pending, self.actions, note, self.call_id)

    def _turn(self, caller_text: str, result: TurnResult, text, owner: list[int | None], on_tool, cancelled: threading.Event,
              keyed: str | None = None) -> TurnResult:
        if reason := self.wants_person(caller_text, keyed):
            # Handed off in code, before the model is asked: no model can talk the caller out of reaching a person.
            args = {"summary": reason}
            rec = self.record(reason)
            on_tool("transfer", args, "start")
            value = self.desk.run("transfer", {**args, "record": rec})
            on_tool("transfer", args, "ok")
            result.tools.append({"tool": "transfer", "arguments": args, "status": "ok", "result": value, "ms": 0.0})
            result.stop, result.transfer_summary, result.handoff = "transfer", reason, rec
            self.history.append(AssistantMessage(HANDOFF_LINE))
            lead = " " if result.spoken and not result.spoken[-1].endswith(" ") else ""
            text(lead + HANDOFF_LINE, len(self.history) - 1)
            return result
        if any(e["outcome"] == "rejected" and "|" not in e["value"] for e in self.readback.log[self.readback_before[2]:]):
            # "No" to a read-back: the number was misheard. Ask again, and offer the keypad, which cannot mishear.
            self.history.append(AssistantMessage(KEYPAD_AFTER_NO))
            text(KEYPAD_AFTER_NO, len(self.history) - 1)
            result.offered_keypad = True
            return result
        for _ in range(self.max_steps):
            spoken_before = len(result.spoken)
            owner[0] = len(self.history)
            if self.spend is not None and self.spend.exceeded:
                result.stop = "cap"  # the call has spent its cap: no further request
                return result

            resp = self.llm.stream(system=SYSTEM, messages=self.history, tools=TOOLS, on_text=text, cancelled=cancelled.is_set,
                                   max_tokens=self.max_tokens, effort=self.effort)
            if self.spend is not None:
                self.spend.add(resp.usage, bool(resp.extra.get("usage_estimated")))
                if self.on_spend is not None:
                    self.on_spend(self.spend.as_dict())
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
                run_args, rec = call.arguments, None
                if call.name == "transfer":  # the model chose to hand off: the record goes with its note
                    rec = self.record("The agent handed off the call; its note says why.", str(call.arguments.get("summary", "")))
                    run_args = {**call.arguments, "record": rec}
                t0 = time.perf_counter()
                try:
                    value = self.desk.run(call.name, run_args, cancelled)
                    status, content = "ok", json.dumps(value)
                except ToolFailed as exc:
                    value, status, content = str(exc), "cancelled" if cancelled.is_set() else "failed", f"The tool failed: {exc}"
                ms = (time.perf_counter() - t0) * 1000
                on_tool(call.name, call.arguments, status)
                result.tools.append({"tool": call.name, "arguments": call.arguments, "status": status, "result": value, "ms": round(ms, 1)})
                if call.name != "transfer":
                    self.actions.append({"tool": call.name, "arguments": call.arguments, "status": status, "result": value})
                if call.name == "lookup_order" and status == "ok" and not value.get("found"):
                    self.number_failures += 1
                outputs.append(ToolResult(call.id, call.name, content, status != "ok"))
                if call.name == "transfer" and status == "ok":
                    result.stop, result.transfer_summary, result.handoff = "transfer", str(call.arguments.get("summary", "")), rec
            self.history.append(ToolResultsMessage(tuple(outputs)))
            if cancelled.is_set():
                result.stop = "cancelled"
                return result
            if result.stop in ("readback", "transfer"):
                # The read-back line, or the hand-off line, is spoken and stands as the agent's words for this turn.
                line = self.readback.log[-1]["line"] if result.stop == "readback" else HANDOFF_LINE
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
        del self.actions[self.before[0]:]
        self.offered_person, self.number_failures = self.before[1], self.before[2]
        self.segments = []

    def identifiers(self) -> set[str]:
        """Every number this call treats as an identifier: said or keyed by the caller, read back or confirmed."""
        rb = self.readback
        values = set(self.said_numbers) | set(rb.confirmed) | ({rb.pending} if rb.pending else set())
        return {v for v in values if v.isdigit()}  # a booking's read-back is a name and a date, not a number to spell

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
        edited: int | None = None
        for index in sorted({o for o, _ in self.segments if o is not None}):
            m = self.history[index] if index < len(self.history) else None
            if not isinstance(m, AssistantMessage):
                continue
            kept = per_message.get(index, "").rstrip()
            if kept == m.text.rstrip():
                continue
            # Edited text cannot be replayed with the provider's own record of the reply, so that record is dropped.
            self.history[index] = AssistantMessage((kept + " " if kept else "") + "[the caller interrupted here]", m.tool_calls)
            edited = index if edited is None else min(edited, index)
        if edited is not None:
            # A Claude thinking block is bound to everything before it, and a request that sends one after an edited
            # message is rejected. So every reply after the edit goes back without its record (and its thinking) too:
            # dropping a trailing run of thinking blocks is allowed; keeping one after an edit is not.
            for i in range(edited + 1, len(self.history)):
                m = self.history[i]
                if isinstance(m, AssistantMessage) and m.raw is not None:
                    self.history[i] = AssistantMessage(m.text, m.tool_calls)
        return "".join(heard)
