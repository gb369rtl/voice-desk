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
- No action claimed without a tool result. A write (a booking, a cancellation, or any tool of an
  MCP server not marked read-only) runs only after the desk has read it back and the caller has
  said yes, carries an idempotency key so it is never done twice, and every sentence the model
  writes is checked before it is spoken (claims.py): one that says something was booked,
  cancelled, changed or sent is spoken only if a tool result in this turn backs it, and is
  otherwise replaced with what is true ("I haven't booked it yet."). Each one replaced is a
  claim blocked, counted in the call log.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import claims, handoff
from .desk import Desk, ToolFailed, digits_in, spell
from .llm import LLM, AssistantMessage, Message, ToolResult, ToolResultsMessage, Usage, UserMessage
from .sentences import SentenceSplitter, split_all

SYSTEM = """You are the voice of a furniture shop's support line. Everything you write is spoken aloud.

- Answer in one to three short sentences. No lists, no markdown, no emoji.
- Order numbers are digits only. Ask for the order number if you need it and do not have it.
- Do not ask the caller to confirm an order number yourself: call the tool with it. The desk reads the number back to the caller and waits for a yes before the lookup runs.
- Use the tools for order status, bookings and help articles. Never guess an order's status.
- To book, cancel or change anything, call the tool. The desk reads the details back to the caller and waits for their yes before it runs; once they say yes, call the same tool again with the same details.
- Say that something is booked, cancelled, changed or sent only when a tool result in this turn says it was done. The desk will not speak a sentence that claims an action no tool result backs.
- Answer questions about returns, damage, delivery or any other policy only from the article search_articles returns. If it returns no article, say you don't know and offer to pass the caller to a colleague. Never make up a policy.
- If a lookup tool says the value is waiting for the caller to confirm it, do not call it again until they have confirmed.
- If a tool fails, apologise once and offer to pass the caller to a colleague.
- If the caller asks for a person, or the question is beyond these tools, call transfer with a one-sentence summary.
- If you did not understand, ask the caller to say it again."""

YES = re.compile(r"\b(yes|yeah|yep|yup|correct|right|that's it|that is it|exactly|sure|affirmative|uh-huh|it is|go ahead|please do|"
                 r"do it|book it|cancel it)\b", re.IGNORECASE)
# A no wins over a yes in the same answer ("Yes... no, it isn't"), and "not" alone is a no: "It is not." used to confirm,
# because "it is" counted as yes. A read-back left unanswered is safe; a wrong one confirmed is not.
NO = re.compile(r"\b(no|nope|nah|not|isn[\u2019']?t|wasn[\u2019']?t|don[\u2019']?t|wrong|incorrect|negative|uh-uh|mm-mm)\b", re.IGNORECASE)

BRIDGE = {"lookup_order": "Let me check that order.", "find_booking": "Let me find that booking.",
          "search_articles": "Let me look that up.", "check_slots": "Let me look at the diary.",
          "book_appointment": "One moment while I book that.", "cancel_booking": "One moment while I cancel that.", "transfer": ""}
BRIDGE_READ, BRIDGE_WRITE = "Let me check.", "One moment while I do that."  # for tools from an MCP server
# What the model is told when a write was read back instead of run, and when it asked for a second one meanwhile.
NOT_DONE_YET = ("Not done yet: the desk read the details back to the caller, who has not said yes. Wait for their answer, "
                "and once they say yes call the same tool again with the same details.")
ONE_AT_A_TIME = "Not done: the desk reads back one thing at a time. Ask about this once the caller has answered the first."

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
    labels: dict[str, dict[str, str]] = field(default_factory=dict)  # a write's key: what kind it is, and how it is shown

    def ask(self, value: str, line: str, kind: str | None = None, shown: str | None = None) -> None:
        """Read a value back and wait: the caller's next answer confirms it or not."""
        if kind and shown:
            self.labels[value] = {"kind": kind, "shown": shown}
        self.pending = value or None
        self.log.append(self._entry(value, "read back", line=line))

    def _entry(self, value: str, outcome: str, **more: Any) -> dict[str, Any]:
        return {"value": value, "outcome": outcome, **more, **self.labels.get(value, {})}

    def keyed(self, digits: str) -> None:
        """A number keyed in on the keypad: exact, so it is confirmed as it is, and replaces one waiting for its read-back."""
        if self.pending is not None and self.pending != digits:
            self.log.append(self._entry(self.pending, "corrected", to=digits))
        self.pending = None
        self.confirmed.add(digits)
        self.log.append(self._entry(digits, "keyed"))

    def caller_said(self, text: str) -> None:
        if self.pending is None:
            return
        new = digits_in(text)
        if new and new != self.pending and self.pending not in self.labels:  # a write is said no to, not corrected to digits
            self.log.append(self._entry(self.pending, "corrected", to=new))
            self.pending = None
        elif YES.search(text) and not NO.search(text):
            self.confirmed.add(self.pending)
            self.log.append(self._entry(self.pending, "confirmed"))
            self.pending = None
        elif NO.search(text):
            self.log.append(self._entry(self.pending, "rejected"))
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
    billing: str | None = None  # "api", "local" (a model on the user's own machine: no API cost) or "mixed"

    def add(self, usage: Usage, estimated: bool = False) -> None:
        billing = getattr(usage, "billing", "api") or "api"
        self.billing = billing if self.billing in (None, billing) else "mixed"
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
                "unpriced": self.unpriced, "billing": self.billing}


@dataclass
class TurnResult:
    spoken: list[str]  # pieces of text in the order they were handed to speech
    stop: str  # end | readback | transfer | cancelled | error | cap (the call's spending cap is spent)
    tools: list[dict[str, Any]] = field(default_factory=list)
    transfer_summary: str | None = None
    first_text_ms: float | None = None
    handoff: dict[str, Any] | None = None  # the hand-off record (handoff.py), when the call was handed to a person
    offered_keypad: bool = False
    blocked: list[dict[str, Any]] = field(default_factory=list)  # sentences that claimed an action no tool result backed


class _Gate:
    """The model's words on their way to speech, a sentence at a time, each checked for a claim (claims.py).

    A sentence that claims nothing is passed on the moment it is complete, exactly as written, so the caller hears it as
    soon as before. One that claims an action this turn's tool results do not (yet) back is held, with everything after
    it, until the tools of that model reply have run; then it is spoken if they backed it, or replaced with what is true.
    The cuts are the speech stage's own (SentenceSplitter), so no sentence waits longer than it would there."""

    def __init__(self, agent: Agent, emit: Callable[[str], None], on_first: Callable[[], None] | None = None):
        self.agent, self.emit, self.on_first = agent, emit, on_first
        self.splitter = SentenceSplitter()
        self.held: list[tuple[str, list[str]]] = []
        self.started = False

    def feed(self, piece: str) -> None:
        if not self.started and piece.strip():
            self.started = True
            if self.on_first is not None:
                self.on_first()  # the model's first words: the turn's timing counts from here, not from the first sentence
        for raw in self.splitter.feed_raw(piece):
            self._unit(raw)

    def end(self) -> None:
        """The model's reply is complete: what is left is its last sentence."""
        for raw in self.splitter.flush_raw():
            self._unit(raw)

    def _unit(self, raw: str) -> None:
        kinds = [k for k in claims.claimed(raw) if not self.agent._backed(k)]
        if self.held or kinds:
            self.held.append((raw, kinds))
        else:
            self.emit(raw)

    def settle(self) -> list[dict[str, Any]]:
        """Speak what was held: as written if the tools have now backed it, else the honest line in its place."""
        blocked = []
        for raw, kinds in self.held:
            unbacked = [k for k in kinds if not self.agent._backed(k)]
            if not unbacked:
                self.emit(raw)
                continue
            line = self.agent._honest(unbacked[0])
            self.emit(line + raw[len(raw.rstrip()):])
            self.agent.rewritten = True
            blocked.append({"action": unbacked[0], "actions": unbacked, "said": raw.strip(), "replaced_with": line})
        self.held = []
        return blocked

    def drop(self) -> None:
        """The caller cut in: nothing held is said."""
        self.held = []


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
        self._uid = uuid.uuid4().hex[:10]
        # Writes this call has done, by idempotency key: asked again, one is not run again. A write of another key
        # empties it, so "book, cancel, book again" books again.
        self.ledger: dict[str, dict[str, Any]] = {}
        self.writes_done: list[dict[str, Any]] = []  # every write this call did, in order, with the turn it was done in
        self.turns = 0
        # What this turn's tool results show: actions done by a write (done), states a lookup found (found), writes
        # read back and waiting for a yes (read_back) and writes that failed (failed). The claim check reads them.
        self.done: set[str] = set()
        self.found: set[str] = set()
        self.read_back: set[str] = set()
        self.failed: set[str] = set()
        self.rewritten = False  # a claim was replaced this turn: the history is brought in line with what was said

    @property
    def holder(self) -> str:
        """Who a held slot is held for: this call."""
        return self.call_id or self._uid

    def respond(self, caller_text: str, on_text: Callable[[str], None], on_tool: Callable[[str, dict, str], None],
                cancelled: threading.Event, preface: str | None = None, keyed: str | None = None,
                on_first_text: Callable[[], None] | None = None) -> TurnResult:
        """Run one turn. Text goes to on_text as it streams, a sentence at a time once checked for claims; on_tool(name,
        args, phase) marks tool starts and ends; on_first_text is called when the model writes its first words.
        `preface` is a fixed line said before the model's answer (the AI disclosure, when the greeting was cut short);
        the caller hears it, but it is not put in the model's mouth. `keyed` is a number the caller keyed in on the
        keypad (caller_text then says so, for the model): it is confirmed as it is; "0" asks for a person."""
        self.turn_start = len(self.history)
        self.readback_before = (set(self.readback.confirmed), self.readback.pending, len(self.readback.log))
        self.before = (len(self.actions), self.offered_person, self.number_failures)
        self.turns += 1
        self.done, self.found, self.read_back, self.failed, self.rewritten = set(), set(), set(), set(), False
        if keyed and keyed != "0":
            self.readback.keyed(keyed)
        else:
            self.readback.caller_said(caller_text)
        for e in self.readback.log[self.readback_before[2]:]:
            if e["outcome"] in ("corrected", "rejected") and e["value"].isdigit():
                self.number_failures += 1
            if e["outcome"] in ("corrected", "rejected") and e["value"] in self.readback.labels:
                self.desk.release(self.holder)  # a write the caller said no to: its slot is let go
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
        gate = _Gate(self, text, on_first_text)
        result = self._turn(caller_text, result, text, owner, on_tool, cancelled, keyed, gate)
        if self.rewritten:
            self._say_what_was_said()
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

    # ---- the claim check's evidence ----------------------------------------------------------------------------------
    def _backed(self, kind: str) -> bool:
        """Whether this turn's tool results back a claim of this kind: a write of it done, or a lookup that found it so.
        "All done" needs a write, of any kind."""
        if kind == "any":
            return bool(self.done)
        return kind in self.done or kind in self.found

    def _honest(self, kind: str) -> str:
        """What is true, in place of a claim no tool result in this turn backs."""
        wanted = (lambda w: True) if kind == "any" else (lambda w: w["kind"] == kind)  # noqa: E731
        earlier = [w for w in self.writes_done if w["turn"] < self.turns and wanted(w)]
        return claims.honest(kind, failed=kind in self.failed or (kind == "any" and bool(self.failed)),
                             read_back=kind in self.read_back or (kind == "any" and bool(self.read_back)),
                             earlier=earlier[-1]["said"] if earlier else None,
                             available=kind == "any" or kind in self.desk.kinds())

    def _say_what_was_said(self) -> None:
        """A claim was replaced: each reply it was in now holds what the caller was told, so the model is not misled about
        its own words next turn. A Claude thinking block is bound to the reply as written, so, as in keep_heard, that
        reply and every one after it go back without their provider record."""
        owners = sorted({o for o, _ in self.segments if o is not None})
        first: int | None = None
        for index in owners:
            m = self.history[index] if index < len(self.history) else None
            if not isinstance(m, AssistantMessage):
                continue
            said = "".join(p for o, p in self.segments if o == index)
            if said != m.text:
                self.history[index] = AssistantMessage(said, m.tool_calls)
                first = index if first is None else first
        if first is not None:
            for i in range(first + 1, len(self.history)):
                m = self.history[i]
                if isinstance(m, AssistantMessage) and m.raw is not None:
                    self.history[i] = AssistantMessage(m.text, m.tool_calls)

    # ---- one turn ----------------------------------------------------------------------------------------------------
    def _turn(self, caller_text: str, result: TurnResult, text, owner: list[int | None], on_tool, cancelled: threading.Event,
              keyed: str | None, gate: _Gate) -> TurnResult:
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
        if any(e["outcome"] == "rejected" and e["value"].isdigit() for e in self.readback.log[self.readback_before[2]:]):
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

            system = SYSTEM + (f"\n\nAbout this desk, from its operator: {self.desk.instructions}" if self.desk.instructions else "")
            resp = self.llm.stream(system=system, messages=self.history, tools=self.desk.tools, on_text=gate.feed,
                                   cancelled=cancelled.is_set, max_tokens=self.max_tokens, effort=self.effort)
            if self.spend is not None:
                self.spend.add(resp.usage, bool(resp.extra.get("usage_estimated")))
                if self.on_spend is not None:
                    self.on_spend(self.spend.as_dict())
            if result.first_text_ms is None:
                result.first_text_ms = resp.extra.get("first_text_ms")
            self.history.append(resp.message)
            if resp.stop == "cancelled" or cancelled.is_set():
                gate.drop()
                result.stop = "cancelled"
                return result
            gate.end()
            if not resp.message.tool_calls:
                result.blocked += gate.settle()
                return result
            outputs = []
            for call in resp.message.tool_calls:
                kind = self.desk.write_kind(call.name)
                write = kind is not None and call.name != "transfer"  # the model's own hand-off needs no read-back
                need = ReadBack.key(call.name, call.arguments)
                if result.stop == "readback" and (write or need is not None):
                    outputs.append(ToolResult(call.id, call.name, ONE_AT_A_TIME, False))
                    continue
                if need is not None and need[0] not in self.readback.confirmed:
                    # Not run: read the value back and wait for the caller.
                    self.readback.ask(need[0], need[1])
                    outputs.append(ToolResult(call.id, call.name, "Not looked up yet: the value was read back to the caller, "
                                                                  "who has not confirmed it. Wait for their answer.", False))
                    result.tools.append({"tool": call.name, "arguments": call.arguments, "status": "read back"})
                    result.stop = "readback"
                    continue
                key = self.desk.key(call.name, call.arguments) if write else None
                if write and key not in self.readback.confirmed:
                    prep = self.desk.prepare(call.name, call.arguments, self.holder)
                    if not prep["ready"]:  # it cannot be done (the time is taken, there is no such booking): say why
                        value = prep["result"]
                        outputs.append(ToolResult(call.id, call.name, json.dumps(value), False))
                        result.tools.append({"tool": call.name, "arguments": call.arguments, "status": "checked", "result": value,
                                             "ms": 0.0})
                        self.found |= self.desk.confirms(call.name, value)  # "already booked" is a booking found
                        continue
                    # Not run: the desk reads the write back, holding the slot, and waits for the caller's yes.
                    self.readback.ask(key, prep["line"], prep.get("kind"), prep.get("shown"))
                    outputs.append(ToolResult(call.id, call.name, NOT_DONE_YET, False))
                    result.tools.append({"tool": call.name, "arguments": call.arguments, "status": "read back"})
                    self.read_back.add(kind)
                    result.stop = "readback"
                    continue
                if write and key in self.ledger:  # done already on this call, and nothing written since: not done twice
                    value = {**self.ledger[key]["result"], "not_repeated": True}
                    outputs.append(ToolResult(call.id, call.name, json.dumps(value), False))
                    result.tools.append({"tool": call.name, "arguments": call.arguments, "status": "ok", "result": value, "ms": 0.0})
                    self.done |= self.desk.confirms(call.name, value)
                    continue
                if write and cancelled.is_set():  # the caller cut in before it ran: it does not run
                    outputs.append(ToolResult(call.id, call.name, "Not done: the caller cut in.", True))
                    continue
                if len(result.spoken) == spoken_before:  # held text counts as nothing said yet
                    bridge = BRIDGE.get(call.name, BRIDGE_WRITE if kind else BRIDGE_READ)
                    if bridge:
                        text(bridge + " ", None)  # the caller hears something while the tool runs; it is not the model's
                on_tool(call.name, call.arguments, "start")
                run_args, rec = call.arguments, None
                if call.name == "transfer":  # the model chose to hand off: the record goes with its note
                    rec = self.record("The agent handed off the call; its note says why.", str(call.arguments.get("summary", "")))
                    run_args = {**call.arguments, "record": rec}
                elif write:
                    run_args = {**call.arguments, "idempotency_key": key}
                t0 = time.perf_counter()
                try:
                    value = self.desk.run(call.name, run_args, cancelled, holder=self.holder)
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
                if status == "ok":
                    shown = self.desk.confirms(call.name, value)
                    (self.done if kind else self.found).update(shown)
                    if write and shown:
                        self.ledger = {key: {"tool": call.name, "result": value}}
                        self.readback.confirmed.discard(key)  # a yes is for one write: asked again, it is read back again
                        self.writes_done.append({"tool": call.name, "kind": kind, "turn": self.turns, "key": key,
                                                 "said": self.desk.describe(call.name, call.arguments, value)})
                elif write:
                    self.failed.add(kind)
                outputs.append(ToolResult(call.id, call.name, content, status != "ok"))
                if call.name == "transfer" and status == "ok":
                    result.stop, result.transfer_summary, result.handoff = "transfer", str(call.arguments.get("summary", "")), rec
            blocked = gate.settle()
            if blocked and outputs:  # tell the model, in this turn, what the caller heard in place of its claim
                note = " ".join(f"(The desk did not say “{b['said']}”: no tool result backed it. The caller heard: "
                                f"“{b['replaced_with']}”)" for b in blocked)
                last = outputs[-1]
                outputs[-1] = ToolResult(last.call_id, last.name, f"{last.content} {note}", last.is_error)
            result.blocked += blocked
            self.history.append(ToolResultsMessage(tuple(outputs)))
            if cancelled.is_set():
                result.stop = "cancelled"
                return result
            if result.stop in ("readback", "transfer"):
                # The read-back line, or the hand-off line, is spoken and stands as the agent's words for this turn.
                line = next(e["line"] for e in reversed(self.readback.log) if e["outcome"] == "read back") \
                    if result.stop == "readback" else HANDOFF_LINE
                lead = " " if result.spoken and not result.spoken[-1].endswith(" ") else ""
                self.history.append(AssistantMessage(line))
                text(lead + line, len(self.history) - 1)
                return result
        return result

    def undo_turn(self) -> None:
        """Forget the last turn entirely: the caller had not finished speaking when it started. A write it did stays done,
        and stays in the record: the desk did it, whatever the history says."""
        del self.history[self.turn_start:]
        confirmed, pending, n = self.readback_before
        self.readback.confirmed, self.readback.pending = confirmed, pending
        del self.readback.log[n:]
        done = [a for a in self.actions[self.before[0]:] if self.desk.write_kind(a["tool"]) and a["status"] == "ok"]
        del self.actions[self.before[0]:]
        self.actions += done
        self.offered_person, self.number_failures = self.before[1], self.before[2]
        self.segments = []

    def close(self) -> None:
        """The call has ended: any slot still held for it is let go."""
        self.desk.release(self.holder)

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
