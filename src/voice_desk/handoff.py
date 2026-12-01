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
# A booking or cancellation read back and confirmed is said "confirmed by the caller", whether or not it then went through:
# what went through is under "done".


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
    if tool == "check_slots":
        if status != "ok" or not isinstance(result, dict) or result.get("error"):
            return f"Tried to see the free times on {args.get('date', '')}: {(result or {}).get('error') if isinstance(result, dict) else result}."
        return f"Looked at the free times on {result['date']}: {', '.join(result['free']) or 'none'}."
    if tool in ("book_appointment", "cancel_booking"):
        verb = "book" if tool == "book_appointment" else "cancel"
        r = result if isinstance(result, dict) else {}
        what = f"{r.get('what', '')} on {r.get('date', '')} at {r.get('time', '')}, under {r.get('name', '')}"
        if status != "ok":
            return (f"Tried to {verb} {', '.join(str(v) for v in args.values())}: {result}. It may or may not have gone "
                    "through: check the diary before doing it again.")
        if r.get("already_booked") or r.get("already_cancelled") or r.get("not_repeated"):
            return f"Asked to {verb} {what} again: it was done already, so it was not done twice."
        if r.get("booked"):
            return f"Booked {what} (reference {r.get('ref', 'none')})."
        if r.get("cancelled"):
            return f"Cancelled {what}."
        return f"Did not {verb} it: {r.get('reason', 'the diary refused it')}."
    if tool == "search_articles":
        query = str(args.get("query", ""))
        if status != "ok":
            return f"Tried to search the help articles for “{query}”: {result}."
        articles = result.get("articles") or []
        if not articles:
            return f"Searched the help articles for “{query}”: none answers it, so the agent said it did not know."
        return f"Searched the help articles for “{query}” and read out “{articles[0]['title']}”."
    if status == "ok":
        return f"Ran {tool.replace('__', ': ').replace('_', ' ')}, and it succeeded."
    return f"Tried to run {tool.replace('__', ': ').replace('_', ' ')}: {result}."


def build(reason: str, asked: list[str], readback_log: list[dict[str, Any]], pending: str | None,
          actions: list[dict[str, Any]], agent_note: str | None = None, call_id: str | None = None) -> dict[str, Any]:
    labels = {e["value"]: e for e in readback_log if e.get("shown")}  # a write read back: its kind and how it is shown
    show = lambda v: labels[v]["shown"] if v in labels else shown(v)  # noqa: E731
    kind = lambda v: labels[v]["kind"] if v in labels else kind_of(v)  # noqa: E731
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
            wrong[value] = f"corrected to {show(str(e.get('to', '')))}"
        elif e.get("outcome") == "rejected":
            wrong[value] = "the caller said it was wrong"
    if pending and pending not in confirmed:
        wrong.setdefault(pending, "read back, not yet confirmed")
    name = next((shown(v).split(", ")[0] for v in confirmed if v not in labels and kind_of(v) == "booking"), None)
    return {
        "call_id": call_id,
        "at": round(time.time(), 1),
        "reason": reason,
        "caller": {"name": name, "phone": None},
        "asked": list(asked),
        "confirmed": [{"kind": kind(v), "value": show(v), "how": how} for v, how in confirmed.items()],
        "not_confirmed": [{"kind": kind(v), "value": show(v), "what_happened": what} for v, what in wrong.items()],
        "done": [{**a, "said": describe(a)} for a in actions],
        "agent_note": agent_note or None,
    }
