"""The hand-off record: what the person taking the call needs, so the caller does not have to say it all again.

83% of consumers say they still have to repeat themselves after being transferred (Five9, 2026-06). A
one-sentence summary written by the model is not enough to act on, so the record is built in code from what
the call holds:

- why the call is being handed off;
- who called, as far as the call knows: a name only from a booking the caller confirmed (a browser call has
  no caller ID);
- what the caller said, turn by turn, as it was heard;
- every identifier the caller confirmed by read-back or keyed in, and the ones that were wrong or never
  confirmed, so nobody acts on those;
- what the agent looked up and what it found, or that a system did not answer;
- the model's own note, when the model chose to hand off.

The real phone transfer is not here: there is no telephony. The record goes to the desk's back end
(`Desk.transfers`), is stored with the call, shown in the console and served at /api/calls/{id}/handoff.
"""

from __future__ import annotations

import time
from typing import Any

HOW = {"confirmed": "read back and confirmed", "keyed": "keyed in on the keypad"}


def shown(value: str) -> str:
    """'4472' stays as it is; a booking's 'priya shah|march 12' reads 'Priya Shah, March 12'."""
    return ", ".join(part.strip().title() for part in value.split("|")) if "|" in value else value


def kind_of(value: str) -> str:
    return "booking" if "|" in value else "order"


def describe(action: dict[str, Any]) -> str:
    """One thing the agent did, in a sentence a person can read out."""
    tool, args, status, result = action["tool"], action.get("arguments") or {}, action["status"], action.get("result")
    if tool == "lookup_order":
        order = str(args.get("order_id", ""))
        if status != "ok":
            return f"Tried to look up order {order}: {result if status == 'failed' else 'stopped when the caller cut in'}."
        if not result.get("found"):
            return f"Looked up order {order}: there is no such order."
        return f"Looked up order {order}: {result['status']}, due {result['when']} ({result['item']})."
    if tool == "find_booking":
        who = f"{str(args.get('name', '')).strip().title()} on {str(args.get('date', '')).strip().title()}"
        if status != "ok":
            return f"Tried to find the booking under {who}: {result if status == 'failed' else 'stopped when the caller cut in'}."
        if not result.get("found"):
            return f"Found no booking under {who}."
        return f"Found the booking under {who}: {result['what']} at {result['time']}, at {result['where']}."
    if tool == "search_articles":
        query = str(args.get("query", ""))
        if status != "ok":
            return f"Tried to search the help articles for “{query}”: {result}."
        articles = result.get("articles") or []
        if not articles:
            return f"Searched the help articles for “{query}”: none answers it, so the agent said it did not know."
        return f"Searched the help articles for “{query}” and read out “{articles[0]['title']}”."
    return f"Ran {tool}: {status}."


def build(reason: str, asked: list[str], readback_log: list[dict[str, Any]], pending: str | None,
          actions: list[dict[str, Any]], agent_note: str | None = None, call_id: str | None = None) -> dict[str, Any]:
    confirmed: dict[str, str] = {}
    for e in readback_log:
        if e.get("outcome") in HOW:
            confirmed.setdefault(e["value"], HOW[e["outcome"]])
    wrong: dict[str, str] = {}
    for e in readback_log:
        value = e.get("value", "")
        if value in confirmed or not value:
            continue
        if e.get("outcome") == "corrected":
            wrong[value] = f"corrected to {shown(str(e.get('to', '')))}"
        elif e.get("outcome") == "rejected":
            wrong[value] = "the caller said it was wrong"
    if pending and pending not in confirmed:
        wrong.setdefault(pending, "read back, not yet confirmed")
    name = next((shown(v).split(", ")[0] for v in confirmed if kind_of(v) == "booking"), None)
    return {
        "call_id": call_id,
        "at": round(time.time(), 1),
        "reason": reason,
        "caller": {"name": name, "phone": None},
        "asked": list(asked),
        "confirmed": [{"kind": kind_of(v), "value": shown(v), "how": how} for v, how in confirmed.items()],
        "not_confirmed": [{"kind": kind_of(v), "value": shown(v), "what_happened": what} for v, what in wrong.items()],
        "done": [{**a, "said": describe(a)} for a in actions],
        "agent_note": agent_note or None,
    }
