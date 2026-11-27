"""The support desk's data and the four tools the agent may use.

The orders, bookings and articles are made up for this project. A real deployment would
put its own systems behind the same four functions.
"""

from __future__ import annotations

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
    ToolSpec("transfer", "Hand the call to a person, with a one-sentence summary of what the caller needs.",
             {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}),
]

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
class Desk:
    """The tools' back end. `latency_s` makes lookups slow; `failing` makes a tool fail, for tests and test calls."""

    latency_s: float = 0.0
    failing: set[str] = field(default_factory=set)
    transfers: list[dict[str, Any]] = field(default_factory=list)  # the hand-off records a person would receive

    def run(self, name: str, args: dict[str, Any], cancelled: threading.Event | None = None) -> Any:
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
            key = (str(args.get("name", "")).lower().strip(), str(args.get("date", "")).lower().strip())
            booking = BOOKINGS.get(key)
            return {"found": False} if booking is None else {"found": True, **booking}
        if name == "search_articles":
            # The nearest article is not an answer: one that shares a word or two with the question would be read out
            # as if it were the policy. Below the threshold there is no article, and the agent says it does not know.
            question = str(args.get("query", ""))
            best = max(ARTICLES, key=lambda a: match(question, a))
            if match(question, best) > MIN_MATCH:
                return {"articles": [best]}
            return {"articles": [], "note": NO_ARTICLE}
        if name == "transfer":  # a real deployment queues the call for a person here, with the record
            self.transfers.append(args.get("record") or {"agent_note": str(args.get("summary", ""))})
            return {"transferred": True}
        raise ToolFailed(f"no tool called {name}")
