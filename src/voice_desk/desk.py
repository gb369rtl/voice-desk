"""The support desk's data and the tools the agent may use.

The orders, bookings and articles are made up for this project. A real deployment would
put its own systems behind the same functions.

Four tools only read (an order, a booking, the help articles, the free times on a day). Two
write: `book_appointment` and `cancel_booking`, on the showroom's calendar. A write never
runs on the model's say-so alone (agent.py):

1. When the model first asks for one, `prepare` checks it can be done (the time is free, the
   booking exists) and, for a booking, holds the slot for this call for `HOLD_S` seconds. The
   desk then reads the details back to the caller.
2. Only after the caller's yes does `run` write. It checks the slot again (free, or held by
   this call), so a slot another caller took meanwhile is not booked twice.
3. Every write carries an idempotency key made from what it does (the name, the date and the
   time), so a retry after a lost reply, a callback an hour later or a second "yes" finds the
   write already done and returns it, rather than booking again. One name has at most one
   booking a day.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .llm import ToolSpec

ORDERS = {
    "4471": {"status": "delivered", "when": "Tuesday the 17th", "item": "a desk lamp"},
    "4472": {"status": "out for delivery", "when": "today before 6 pm", "item": "two bookshelves"},
    "5180": {"status": "delayed at the depot", "when": "Friday the 20th at the latest", "item": "a monitor arm"},
    "6203": {"status": "being packed", "when": "Monday the 23rd", "item": "an office chair"},
}
BOOKINGS = {
    ("priya shah", "march 12"): {"time": "10:30 am", "what": "a chair fitting", "where": "the Leeds showroom"},
    ("tom okafor", "march 14"): {"time": "2 pm", "what": "a delivery slot", "where": "his home address"},
}
# The showroom's calendar: the days it takes appointments on, and the times they start.
DAYS = tuple(f"march {d}" for d in range(12, 22))
SLOTS = ("9:30 am", "10:30 am", "12 pm", "2 pm", "3:30 pm")
WHAT = {"fitting": "a chair fitting", "visit": "a showroom visit"}
HOLD_S = 120.0  # a slot read back to a caller is kept for them this long, waiting for their yes
ARTICLES = [
    {"title": "Returns", "text": "You can return anything within 30 days for a full refund, as long as it is unused and in its box."},
    {"title": "Damaged items", "text": "If something arrives damaged, we replace it free of charge; a photo of the damage is all we need."},
    {"title": "Delivery times", "text": "Most orders arrive in three to five working days; large furniture can take up to ten."},
]

TOOLS = [
    ToolSpec("lookup_order", "Get an order's status by its order number. Only after the caller has confirmed the number.",
             {"type": "object", "properties": {"order_id": {"type": "string", "description": "the order number, digits only"}},
              "required": ["order_id"]}, read_only=True),
    ToolSpec("find_booking", "Find a booking by the name it is under and its date.",
             {"type": "object", "properties": {"name": {"type": "string"}, "date": {"type": "string", "description": "e.g. March 12"}},
              "required": ["name", "date"]}, read_only=True),
    ToolSpec("search_articles", "Search the help articles for a question about returns, damage or delivery. Returns no article "
             "when none answers the question.",
             {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}, read_only=True),
    ToolSpec("check_slots", "The appointment times still free on a day at the Leeds showroom (March 12 to March 21).",
             {"type": "object", "properties": {"date": {"type": "string", "description": "month and day, e.g. March 20"}},
              "required": ["date"]}, read_only=True),
    ToolSpec("book_appointment", "Book a chair fitting or a showroom visit at the Leeds showroom. The desk reads the details back "
             "to the caller and books only after they say yes; call it again with the same details once they have.",
             {"type": "object", "properties": {
                 "name": {"type": "string", "description": "the caller's full name, as the booking is to be under"},
                 "date": {"type": "string", "description": "month and day, e.g. March 20"},
                 "time": {"type": "string", "description": "one of 9:30 am, 10:30 am, 12 pm, 2 pm, 3:30 pm"},
                 "what": {"type": "string", "enum": ["fitting", "visit"], "description": "a chair fitting or a showroom visit"}},
              "required": ["name", "date", "time"]}),
    ToolSpec("cancel_booking", "Cancel a booking, by the name it is under and its date. The desk reads it back to the caller and "
             "cancels only after they say yes; call it again with the same details once they have.",
             {"type": "object", "properties": {"name": {"type": "string"}, "date": {"type": "string", "description": "e.g. March 12"}},
              "required": ["name", "date"]}),
    ToolSpec("transfer", "Hand the call to a person, with a one-sentence summary of what the caller needs.",
             {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}),
]
WRITES = {"book_appointment": "book", "cancel_booking": "cancel", "transfer": "transfer"}  # tool: the action it does

MONTHS = {m[:3]: m for m in ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
                             "november", "december")}


def norm_date(text: Any) -> str | None:
    """'March 20', 'march 20th', '20 March', 'Mar. 20' are all 'march 20'; anything else is None."""
    t = str(text or "").lower()
    m = (re.search(r"\b([a-z]{3})[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b", t)
         or re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-z]{3})[a-z]*\b", t))
    if not m:
        return None
    mon, day = (m[1], m[2]) if m[1].isalpha() else (m[2], m[1])
    return f"{MONTHS[mon]} {int(day)}" if mon in MONTHS and 1 <= int(day) <= 31 else None


def norm_time(text: Any) -> str | None:
    """'2pm', '2:00 pm', '14:00' and '2 p.m.' are all '2 pm'; '10:30am' is '10:30 am'. A bare hour from 1 to 7 is afternoon,
    as the showroom is open 9:30 am to 4:30 pm."""
    t = str(text or "").lower().replace(".", "").strip()
    if t in ("noon", "midday", "12 noon"):
        return "12 pm"
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?(?:\s*o'?clock)?", t)
    if not m:
        return None
    hour, minute, half = int(m[1]), m[2] or "00", m[3]
    if half is None:
        half = "pm" if hour == 12 or 1 <= hour <= 7 or hour >= 13 else "am"
    if hour >= 13:
        hour -= 12
    if not 1 <= hour <= 12 or int(minute) > 59:
        return None
    return f"{hour} {half}" if minute == "00" else f"{hour}:{minute} {half}"


def norm_name(text: Any) -> str:
    return " ".join(str(text or "").lower().split())


def title(value: str) -> str:
    """'priya shah' -> 'Priya Shah', 'march 20' -> 'March 20'."""
    return " ".join(w[:1].upper() + w[1:] for w in value.split())


def idempotency_key(tool: str, args: dict[str, Any]) -> str:
    """The same write asked for twice gets the same key, whoever asks and whenever: the tool, and its arguments with
    the case and spacing of every string evened out. A backend that keeps the keys it has seen does each write once."""
    def even(v: Any) -> Any:
        if isinstance(v, str):
            return " ".join(v.lower().split())
        if isinstance(v, dict):
            return {k: even(x) for k, x in sorted(v.items()) if k != "idempotency_key"}
        if isinstance(v, list):
            return [even(x) for x in v]
        return v

    digest = hashlib.sha256(json.dumps([tool, even(args)], sort_keys=True, default=str).encode()).hexdigest()
    return f"vd-{digest[:24]}"

DIGIT_WORDS = {"zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
               "seven": "7", "eight": "8", "nine": "9"}


def digits_in(text: str) -> str | None:
    """The first identifier in what the caller said, as digits: "4471", "four four seven one" or "44 71"."""
    words = re.findall(r"[a-z]+|\d+", text.lower())
    run: list[str] = []
    best: list[str] = []
    for w in words:
        if w.isdigit():
            run.append(w)
        elif w in DIGIT_WORDS and (run or w not in ("o", "oh")):
            run.append(DIGIT_WORDS[w])
        else:
            if len("".join(run)) > len("".join(best)):
                best = run
            run = []
    if len("".join(run)) > len("".join(best)):
        best = run
    found = "".join(best)
    return found if len(found) >= 3 else None


def spell(digits: str) -> str:
    """How a number is read back: one digit at a time."""
    names = {v: k for k, v in DIGIT_WORDS.items() if k not in ("oh", "o")}
    return " ".join(names[d] for d in digits)


def speakable(text: str, identifiers: set[str]) -> str:
    """The text as it should be spoken: each identifier the call knows about, digit by digit.

    A model writes an order number as "4471", and a speech engine reads that as "four thousand four hundred and
    seventy-one", which a caller cannot check against their order. Only numbers known to be identifiers in this call are
    spelled out, so a price, a date or a year is still read as a number."""
    for ident in sorted(identifiers, key=len, reverse=True):
        if len(ident) >= 3 and ident.isdigit():
            text = re.sub(rf"(?<![\d.,]){re.escape(ident)}(?!\d)(?![.,]\d)", spell(ident), text)
    return text


FILLER = {"and", "the", "are", "you", "can", "for", "how", "what", "does", "its", "with", "that", "this", "your", "any", "all",
          "has", "have", "was", "will", "would", "about", "please", "thanks", "thank",
          # words of asking, not of what is asked about
          "hello", "there", "here", "want", "wanted", "ask", "asking", "know", "tell", "question", "could", "should", "when",
          "where", "which", "who", "why", "need", "like", "just", "work", "works", "get", "got", "instead", "actually",
          "sorry", "okay", "hang", "wait", "policy", "policies", "also", "really", "then", "but", "not", "our", "from"}
MIN_MATCH = 0.5  # an article answers a question only if it holds more than half of the question's own words
NO_ARTICLE = ("No help article answers this question. Do not answer it from general knowledge: say you do not know, "
              "and offer to pass the caller to a colleague.")


def _stems(text: str) -> set[str]:
    """Words for matching a question to an article: no filler, and cut to five letters, so "deliveries" meets "delivery"."""
    return {w[:5] for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in FILLER}


def match(question: str, article: dict[str, str]) -> float:
    """The share of the question's words that the article holds: 1.0 when every one is there, 0.0 when none is."""
    q = _stems(question)
    return len(q & _stems(article["title"] + " " + article["text"])) / len(q) if q else 0.0


class ToolFailed(Exception):
    pass


@dataclass
class Hold:
    holder: str  # the call the slot is kept for
    until: float  # time.monotonic() when it lapses


@dataclass
class Desk:
    """The tools' back end. `latency_s` makes lookups slow; `failing` makes a tool fail, and `lose_reply` makes a write
    happen and then fail to answer (as a timeout does), for tests and test calls.

    One desk may serve many calls at once (the console shares one, so a caller who rings back finds their booking):
    its calendar is behind a lock. `extra` is a second back end whose tools the agent also has (the MCP servers of
    mcp.py): any tool name the desk does not know is passed to it."""

    latency_s: float = 0.0
    failing: set[str] = field(default_factory=set)
    transfers: list[dict[str, Any]] = field(default_factory=list)  # the hand-off records a person would receive
    lose_reply: set[str] = field(default_factory=set)
    hold_s: float = HOLD_S
    extra: Any = None
    bookings: dict[tuple[str, str], dict[str, Any]] = field(default_factory=lambda: {k: dict(v) for k, v in BOOKINGS.items()})
    holds: dict[tuple[str, str], Hold] = field(default_factory=dict)
    done: dict[str, dict[str, Any]] = field(default_factory=dict)  # idempotency key: what that write returned
    lock: threading.RLock = field(default_factory=threading.RLock)

    # ---- what the agent asks of its back end --------------------------------------------------------------------------
    @property
    def tools(self) -> list[ToolSpec]:
        return TOOLS + (list(self.extra.tools) if self.extra is not None else [])

    @property
    def instructions(self) -> str:
        """What the extra back end says the desk is for, added to the agent's prompt (an MCP config's "instructions")."""
        return str(getattr(self.extra, "instructions", "") or "")

    def write_kind(self, name: str) -> str | None:
        """The action a tool does ("book", "cancel", "transfer", ...), or None for a tool that only reads."""
        if name in WRITES:
            return WRITES[name]
        if any(t.name == name for t in TOOLS):
            return None
        return self.extra.write_kind(name) if self.extra is not None else None

    def kinds(self) -> set[str]:
        """Every action some tool here can do."""
        return set(WRITES.values()) | (self.extra.kinds() if self.extra is not None else set())

    def confirms(self, name: str, result: Any) -> set[str]:
        """The actions a tool's result shows are done: a booking made or found, one cancelled, a call handed over."""
        if not isinstance(result, dict):
            return set()
        if name in ("book_appointment", "find_booking"):
            return {"book"} if result.get("booked") or result.get("found") else set()
        if name == "cancel_booking":
            return {"cancel"} if result.get("cancelled") else set()
        if name == "transfer":
            return {"transfer"} if result.get("transferred") else set()
        if any(t.name == name for t in TOOLS):
            return set()
        return self.extra.confirms(name, result) if self.extra is not None else set()

    def key(self, name: str, args: dict[str, Any]) -> str:
        """A write's idempotency key, from its arguments as this back end reads them (so '2pm' and '2 pm' agree)."""
        if name == "book_appointment":
            a = self._slot(args)
            return idempotency_key(name, {k: a.get(k) for k in ("name", "date", "time")} if "error" not in a else args)
        if name == "cancel_booking":
            return idempotency_key(name, {"name": norm_name(args.get("name")), "date": norm_date(args.get("date"))})
        if self.extra is not None and self.write_kind(name) is not None and name not in WRITES:
            return self.extra.key(name, args)
        return idempotency_key(name, args)

    def prepare(self, name: str, args: dict[str, Any], holder: str) -> dict[str, Any]:
        """Before a write is read back: can it be done? If so, the value the caller confirms, the line that reads it back,
        and (for a booking) the slot held for `holder`. If not, `result` is what the model is told instead."""
        if self.extra is not None and name not in WRITES:
            return self.extra.prepare(name, args, holder)
        with self.lock:
            if name == "book_appointment":
                a = self._slot(args)
                if "error" in a:
                    return {"ready": False, "result": {"booked": False, "reason": a["error"]}}
                refused = self._refuse(a, holder)
                if refused is not None:
                    return {"ready": False, "result": refused}
                self.holds[(a["date"], a["time"])] = Hold(holder, time.monotonic() + self.hold_s)
                return {"ready": True, "value": f"book|{a['name']}|{a['date']}|{a['time']}", "kind": "booking to make",
                        "shown": f"{a['what']} on {title(a['date'])} at {a['time']}, under {title(a['name'])}",
                        "line": f"Just to check, I'll book {a['what']} on {title(a['date'])} at {a['time']}, under "
                                f"{title(a['name'])}. Shall I book it?"}
            if name == "cancel_booking":
                person, date = norm_name(args.get("name")), norm_date(args.get("date"))
                booking = self.bookings.get((person, date or ""))
                if not person or date is None or booking is None:
                    return {"ready": False, "result": {"cancelled": False, "reason": f"there is no booking under "
                                                       f"{title(person) or 'that name'} on {title(date or str(args.get('date', '')))}"}}
                shown = f"{booking['what']} on {title(date)} at {booking['time']}, under {title(person)}"
                return {"ready": True, "value": f"cancel|{person}|{date}", "kind": "booking to cancel", "shown": shown,
                        "line": f"Just to check, I'll cancel {shown}. Shall I cancel it?"}
        return {"ready": False, "result": {"error": f"no tool called {name}"}}

    def release(self, holder: str) -> None:
        """Let go of every slot held for this call: the caller said no, or hung up."""
        with self.lock:
            for slot in [s for s, h in self.holds.items() if h.holder == holder]:
                del self.holds[slot]
        if self.extra is not None:
            self.extra.release(holder)

    def describe(self, name: str, args: dict[str, Any], result: Any) -> str:
        """A write that was done, as the agent says it when it must be exact: 'I booked a chair fitting on ...'."""
        r = result if isinstance(result, dict) else {}
        if name == "book_appointment" and r.get("booked"):
            return f"I booked {r['what']} on {r['date']} at {r['time']}, under {r['name']}"
        if name == "cancel_booking" and r.get("cancelled"):
            return f"I cancelled {r['what']} on {r['date']} at {r['time']}, under {r['name']}"
        if self.extra is not None and name not in WRITES:
            return self.extra.describe_write(name, args, result)
        return f"I ran {name.replace('_', ' ')}, and it succeeded"

    # ---- running a tool -----------------------------------------------------------------------------------------------
    def run(self, name: str, args: dict[str, Any], cancelled: threading.Event | None = None, holder: str | None = None) -> Any:
        if name in self.failing:
            raise ToolFailed(f"the {name.replace('_', ' ')} system did not answer")
        if self.latency_s and name != "transfer":
            deadline = time.monotonic() + self.latency_s
            while time.monotonic() < deadline:
                if cancelled is not None and cancelled.is_set():
                    raise ToolFailed("cancelled")
                time.sleep(0.01)
        if name == "lookup_order":
            order = ORDERS.get(str(args.get("order_id", "")).strip())
            return {"found": False} if order is None else {"found": True, "order_id": args["order_id"], **order}
        if name == "find_booking":
            person, date = norm_name(args.get("name")), str(args.get("date", "")).lower().strip()
            with self.lock:
                booking = self.bookings.get((person, date)) or self.bookings.get((person, norm_date(date) or ""))
            return {"found": False} if booking is None else {"found": True, **booking}
        if name == "search_articles":
            # The nearest article is not an answer: one that shares a word or two with the question would be read out
            # as if it were the policy. Below the threshold there is no article, and the agent says it does not know.
            question = str(args.get("query", ""))
            best = max(ARTICLES, key=lambda a: match(question, a))
            if match(question, best) > MIN_MATCH:
                return {"articles": [best]}
            return {"articles": [], "note": NO_ARTICLE}
        if name == "check_slots":
            date = norm_date(args.get("date"))
            if date is None or date not in DAYS:
                return {"error": _date_error(date)}
            with self.lock:
                return {"date": title(date), "free": [t for t in SLOTS if self._taken((date, t), holder or "") is None]}
        if name == "book_appointment":
            return self._book(args, holder or "", name)
        if name == "cancel_booking":
            return self._cancel(args, name)
        if name == "transfer":  # a real deployment queues the call for a person here, with the record
            self.transfers.append(args.get("record") or {"agent_note": str(args.get("summary", ""))})
            return {"transferred": True}
        if self.extra is not None:
            return self.extra.run(name, args, cancelled, holder)
        raise ToolFailed(f"no tool called {name}")

    # ---- the calendar -------------------------------------------------------------------------------------------------
    def _slot(self, args: dict[str, Any]) -> dict[str, Any]:
        person, date, at = norm_name(args.get("name")), norm_date(args.get("date")), norm_time(args.get("time"))
        what = WHAT.get(str(args.get("what") or "visit").lower().split()[-1].removeprefix("chair-"), WHAT["visit"])
        if len(person.split()) < 2:
            return {"error": "the booking needs the caller's full name, first and last"}
        if date is None or date not in DAYS:
            return {"error": _date_error(date)}
        if at not in SLOTS:
            return {"error": f"appointments start at {', '.join(SLOTS[:-1])} and {SLOTS[-1]}"}
        return {"name": person, "date": date, "time": at, "what": what}

    def _taken(self, slot: tuple[str, str], holder: str) -> str | None:
        """Why a slot cannot be booked for `holder`: booked already, or held for another call; None if it is free."""
        if any(d == slot[0] and b["time"] == slot[1] for (_, d), b in self.bookings.items()):
            return "that time is already booked"
        hold = self.holds.get(slot)
        if hold is not None and hold.holder != holder and hold.until > time.monotonic():
            return "another caller is booking that time right now"
        return None

    def _refuse(self, a: dict[str, Any], holder: str) -> dict[str, Any] | None:
        """Why this booking cannot be made, as the tool's answer; None if it can."""
        mine = self.bookings.get((a["name"], a["date"]))
        if mine is not None and mine["time"] == a["time"]:  # it is there already: nothing to do, and say so
            return {"booked": True, "already_booked": True, **self._shown(a["name"], a["date"], mine)}
        if mine is not None:
            return {"booked": False, "reason": f"{title(a['name'])} already has {mine['what']} on {title(a['date'])} at "
                                               f"{mine['time']}, and a name can have one booking a day"}
        why = self._taken((a["date"], a["time"]), holder)
        if why is not None:
            return {"booked": False, "reason": why,
                    "free": [t for t in SLOTS if self._taken((a["date"], t), holder) is None]}
        return None

    def _book(self, args: dict[str, Any], holder: str, name: str) -> dict[str, Any]:
        a = self._slot(args)
        if "error" in a:
            return {"booked": False, "reason": a["error"]}
        key = str(args.get("idempotency_key") or self.key(name, args))
        with self.lock:
            if key in self.done:  # this very booking was made before: a retry, a second yes, or a callback
                return {**self.done[key], "already_booked": True}
            refused = self._refuse(a, holder)  # checked again now: the hold may have lapsed and the slot gone
            if refused is not None:
                return refused
            booking = {"time": a["time"], "what": a["what"], "where": "the Leeds showroom", "ref": key[3:11].upper()}
            self.bookings[(a["name"], a["date"])] = booking
            self.holds.pop((a["date"], a["time"]), None)
            result = {"booked": True, **self._shown(a["name"], a["date"], booking)}
            # A cancellation done before is of an older booking: cancelling this one is a new write, not a repeat.
            self.done = {k: v for k, v in self.done.items()
                         if not (v.get("cancelled") and v.get("name") == result["name"] and v.get("date") == result["date"])}
            self.done[key] = result
        if name in self.lose_reply:
            raise ToolFailed("the booking system did not answer in time")
        return result

    def _cancel(self, args: dict[str, Any], name: str) -> dict[str, Any]:
        person, date = norm_name(args.get("name")), norm_date(args.get("date"))
        key = str(args.get("idempotency_key") or self.key(name, args))
        with self.lock:
            if key in self.done:
                return {**self.done[key], "already_cancelled": True}
            booking = self.bookings.pop((person, date or ""), None)
            if booking is None:
                return {"cancelled": False, "reason": f"there is no booking under {title(person)} on {title(date or '')}"}
            result = {"cancelled": True, **self._shown(person, date or "", booking)}
            self.done[key] = result
            # The slot is free again, and so is the booking it held: booking it anew is a new write, not a repeat.
            self.done = {k: v for k, v in self.done.items()
                         if not (v.get("booked") and v.get("name") == title(person) and v.get("date") == title(date or ""))}
        if name in self.lose_reply:
            raise ToolFailed("the booking system did not answer in time")
        return result

    @staticmethod
    def _shown(person: str, date: str, booking: dict[str, Any]) -> dict[str, Any]:
        return {"name": title(person), "date": title(date), "time": booking["time"], "what": booking["what"],
                "where": booking["where"], **({"ref": booking["ref"]} if booking.get("ref") else {})}


def _date_error(date: str | None) -> str:
    if date is None:
        return "give the date as a month and a day, for example March 20"
    return f"the showroom diary has March 12 to March 21 only, not {title(date)}"
