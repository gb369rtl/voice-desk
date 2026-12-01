"""Privacy in the call log: names, phone numbers, emails, card-like and ID numbers masked in what is kept; how long a
call is kept; and an optional line at the start of the call saying so.

The call itself hears everything. Masking applies where a call is written down (the call log in SQLite, and the
transcript public mode gives the visitor's page at the end), not to the live audio, the console's live view or the
agent's memory during the call; the hand-off record a person gets (Desk.transfers, and the live console) keeps the real
values, since they need them to act. Retell ships redaction "when possible" and advises spot-checks; Vapi users write
their own middleware (docs/market-gaps.md). Here it is on by default for the console and always on in public mode.

What is masked, and how it reads in the log:

- an email address, also spelled out ("p dot shah at example dot com"): `[email]`;
- a card-like number (13 to 19 digits, maybe in groups): `[card ending 1234]`;
- a phone number (7 to 15 digits, with a + or a leading 0, or in groups): `[phone ending 89]`;
- any run of six or more digits, or of six or more digits said as words: `[number ending 89]`;
- a reference of letters and digits (six or more, two digits at least): `[reference ending 4EA]`;
- the numbers this call treats as identifiers (an order number the caller said, keyed in or confirmed, however short),
  as digits or as words: `[number ending 71]`. The last two digits stay, so a log can still show that 4471 was heard
  where 4472 was meant;
- names the call learned: from a tool's arguments (any field with "name" in it), and from what the caller said ("my
  name is ...", "this is ...", "under ...", "in the name of ..."): `[name]`, and each part of a name on its own.

Dates, times, prices and short numbers are kept: they are what a log is read for, and not who called. A name the call
never learned (one said in passing, with no "my name is") is not masked; masking is by what the call knows, not by a
model guessing at names.

The whole call is masked again when it ends, with everything learned by then, so a name learned late is masked in the
early turns too.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

DIGIT_WORDS = {"zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
               "seven": "7", "eight": "8", "nine": "9"}
_WORD_DIGIT = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
SPOKEN_EMAIL = re.compile(r"\b[\w-]+(?:\s+dot\s+[\w-]+)*\s+at\s+[\w-]+(?:\s+dot\s+[\w-]+)+\b", re.IGNORECASE)
CARD = re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])")
PHONE = re.compile(r"(?<![\w+])(?:\+\d[\d ().-]{5,20}\d|0\d[\d ().-]{4,18}\d|\(\d+\)[\d .-]{4,18}\d|\d{2,5}(?:[ .-]\d{2,5}){2,4})(?![\d])")
LONG_DIGITS = re.compile(r"(?<!\d)\d{6,}(?!\d)")
SPOKEN_DIGITS = re.compile(rf"\b{_WORD_DIGIT}(?:[\s,-]+{_WORD_DIGIT}){{5,}}\b", re.IGNORECASE)
REFERENCE = re.compile(r"\b(?=[A-Z0-9]*\d[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{6,}\b")
# How a caller says their name. Two or three words after it, each a word of letters.
SAYS_NAME = re.compile(r"\b(?:my name is|my name's|name is|name's|this is|it's|i'm|i am|under|in the name of|booked as|for)\s+"
                       r"([A-Za-z][A-Za-z'-]+(?:\s+[A-Za-z][A-Za-z'-]+){1,2})", re.IGNORECASE)
NOT_NAMES = {"the", "a", "an", "my", "your", "our", "this", "that", "it", "is", "at", "on", "in", "and", "or", "to", "for", "of",
             "please", "thanks", "thank", "you", "calling", "here", "about", "booking", "order", "delivery", "fitting", "visit",
             "chair", "showroom", "appointment", "just", "not", "sure", "fine", "good", "okay", "ok", "yes", "no", "sorry",
             "looking", "trying", "wondering", "ringing", "phoning", "afraid", "still", "there", "going", "really", "very",
             "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
             "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "today", "tomorrow",
             "morning", "afternoon", "evening", "noon", "midday", "pm", "am", "person", "human", "someone", "colleague", "agent",
             "support", "desk", "assistant", "ai", "help", "lamp", "desk", "bookshelves", "monitor", "arm", "office", "returns",
             "refund", "refunds", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "one", "late", "wrong",
             "calling", "back", "again", "now", "then", "what", "when", "where", "which", "who", "how", "with", "from", "after"}


def _ending(digits: str, keep: int = 2) -> str:
    return digits[-keep:] if len(digits) > keep else ""


def _spoken_to_digits(text: str) -> str:
    return "".join(DIGIT_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in DIGIT_WORDS)


@dataclass
class Masker:
    """Masks one call's text, by patterns and by what the call has learned of the caller."""

    names: set[str] = field(default_factory=set)  # lower case, whole names and their parts
    identifiers: set[str] = field(default_factory=set)  # digit strings this call treats as identifiers
    known: Callable[[], set[str]] | None = None  # more identifiers, asked for when masking (the agent's own)

    # ---- learning ------------------------------------------------------------------------------------------------------
    def learn_name(self, name: str) -> None:
        words = [w for w in re.findall(r"[a-z][a-z'-]+", str(name).lower()) if w not in NOT_NAMES]
        if not words:
            return
        if len(words) > 1:
            self.names.add(" ".join(words))
        self.names.update(w for w in words if len(w) >= 3)

    def learn_text(self, text: str) -> None:
        """Names a caller gives: "my name is Priya Shah", "a booking under Priya Shah"."""
        for m in SAYS_NAME.finditer(str(text or "")):
            words = m.group(1).split()
            while words and words[-1].lower() in NOT_NAMES:
                words.pop()
            if len(words) >= 2 and words[0].lower() not in NOT_NAMES:
                self.learn_name(" ".join(words))

    def learn_args(self, args: Any) -> None:
        """Names and identifiers in a tool's arguments: a field with "name" in it is a name; one with id, number, phone or
        email in it is an identifier."""
        if isinstance(args, dict):
            for k, v in args.items():
                key = str(k).lower()
                if isinstance(v, str) and "name" in key:
                    self.learn_name(v)
                elif isinstance(v, (str, int)) and re.search(r"id|number|phone|email|account|reference|ref", key):
                    if (digits := re.sub(r"\D", "", str(v))) and len(digits) >= 3:
                        self.identifiers.add(digits)
                else:
                    self.learn_args(v)
        elif isinstance(args, list):
            for v in args:
                self.learn_args(v)

    # ---- masking -------------------------------------------------------------------------------------------------------
    def mask(self, value: Any) -> Any:
        """The value with every string in it masked: a string, or a dict or list of them (JSON as stored)."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {k: self.mask(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.mask(v) for v in value]
        return value

    def text(self, text: str) -> str:
        if not text:
            return text
        t = EMAIL.sub("[email]", text)
        t = SPOKEN_EMAIL.sub("[email]", t)
        t = CARD.sub(lambda m: f"[card ending {_ending(re.sub(r'\D', '', m[0]), 4)}]", t)
        t = PHONE.sub(self._phone, t)
        t = LONG_DIGITS.sub(lambda m: f"[number ending {_ending(m[0])}]", t)
        t = SPOKEN_DIGITS.sub(lambda m: f"[number ending {_ending(_spoken_to_digits(m[0]))}]", t)
        t = REFERENCE.sub(lambda m: f"[reference ending {m[0][-3:]}]", t)
        known = set(self.identifiers) | (self.known() if self.known is not None else set())
        for ident in sorted((i for i in known if i.isdigit() and len(i) >= 3), key=len, reverse=True):
            t = re.sub(rf"(?<![\d.,]){re.escape(ident)}(?!\d)(?![.,]\d)", f"[number ending {_ending(ident)}]", t)
            spoken = r"[\s,-]+".join(next(w for w, d in DIGIT_WORDS.items() if d == c and w not in ("oh", "o")) for c in ident)
            t = re.sub(rf"\b{spoken}\b", f"[number ending {_ending(ident)}]", t, flags=re.IGNORECASE)
        for name in sorted(self.names, key=len, reverse=True):
            t = re.sub(rf"(?<![\w-]){re.escape(name)}(?![\w-])", "[name]", t, flags=re.IGNORECASE)
        return t

    @staticmethod
    def _phone(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m[0])
        if not 7 <= len(digits) <= 15:
            return m[0]
        return f"[phone ending {_ending(digits)}]"


class MaskedStore:
    """A call's view of the store that masks everything written for it, and learns names and identifiers as it goes.
    Reading passes through: what was written is what is read, masked."""

    def __init__(self, store: Any, masker: Masker):
        self.store, self.masker = store, masker

    def __getattr__(self, name: str) -> Any:
        return getattr(self.store, name)

    def turn(self, call_id: str, turn: int, **fields: Any) -> None:
        if fields.get("caller_text"):
            self.masker.learn_text(fields["caller_text"])
        self.store.turn(call_id, turn, **{k: self.masker.mask(v) for k, v in fields.items()})

    def tool_call(self, call_id: str, turn: int, tool: str, arguments: dict, result: Any, ms: float, status: str) -> None:
        self.masker.learn_args(arguments)
        self.store.tool_call(call_id, turn, tool, self.masker.mask(arguments), self.masker.mask(_plain(result)), ms, status)

    def event(self, call_id: str, t_ms: float, kind: str, detail: Any = None, turn: int | None = None) -> None:
        if kind == "caller_turn" and isinstance(detail, dict):
            self.masker.learn_text(detail.get("text", ""))
        self.store.event(call_id, t_ms, kind, self.masker.mask(_plain(detail)), turn)

    def finish(self, call_id: str) -> None:
        """Mask the whole call again with everything learned by its end."""
        self.store.rewrite(call_id, self.masker.mask)


def _plain(value: Any) -> Any:
    """A value as JSON would store it, so every string in it can be masked."""
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return str(value)


def consent_line(masked: bool, retention_days: float | None, public: bool = False) -> str:
    """The line said at the start of a call when the desk is set to say it: what is kept, and for how long."""
    if public:
        return "This call is transcribed for your page only, and nothing is kept once it ends."
    if retention_days == 0:
        return "This call is transcribed, and the transcript is deleted when the call ends."
    masked_part = ", with names and numbers masked" if masked else ""
    if retention_days:
        days = f"{retention_days:g} day" + ("" if retention_days == 1 else "s")
        return f"This call is transcribed and kept for {days}{masked_part}."
    return f"This call is transcribed and kept{masked_part}."
