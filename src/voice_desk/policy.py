"""A rule-based stand-in for the model, so a whole call runs with no key and no network.

It behaves like a careful support agent: it asks for an order number, looks orders and
bookings up, books and cancels showroom appointments, searches the articles, hands off when
asked for a person, and answers in two or three sentences so there is something to
interrupt. A real model replaces it with one setting; nothing else in the pipeline changes.
`first_text_delay` stands in for a real model's time to first text, so the end-to-end
timings include a realistic model wait.

One slip is on purpose. Asked to move or change a booking, which no tool here can do, it
says "Done, I've moved your booking to the new time." with no tool run, as models are seen
to (claims.py). The desk's claim check replaces it before the caller hears it, so a visitor
with no key can watch a claim blocked; the call log counts it.
"""

from __future__ import annotations

import json
import re

from .desk import digits_in, norm_date, norm_time, spell

# When no help article answers the question: say so, and offer a person, rather than read out the nearest article.
DONT_KNOW = "I'm sorry, I don't know the answer to that, and I don't want to guess. Would you like me to pass you to a colleague?"
QUESTION = re.compile(r"\?\s*$|^\W*(how|what|when|why|which|can|could|do|does|is|are|will|would)\b", re.IGNORECASE)
from .llm import AssistantMessage, Request, ScriptedLLM, ToolResultsMessage, Turn, UserMessage


def _last_caller(messages) -> str:
    for m in reversed(messages):
        if isinstance(m, UserMessage):
            return m.text
    return ""


def _caller_number(messages) -> str | None:
    for m in reversed(messages):
        if isinstance(m, UserMessage) and (d := digits_in(m.text)):
            return d
    return None


DATE = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}(?:st|nd|rd|th)?|\d{1,2}(?:st|nd|rd|th)? (?:of )?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
TIME = r"\d{1,2}(?::\d{2})? ?(?:am|pm|a\.m\.|p\.m\.)|noon|midday"
NAME = r"(?:under|in the name of|name is|name's|for) ([a-z]+ [a-z]+)"
YES = r"\b(yes|yeah|yep|correct|right|that's it|go ahead|please do|do it|book it|cancel it|sure)\b"
BOOK = re.compile(r"\b(?:book|reserve|make an appointment|an appointment|a fitting|a visit)\b(?!ing)")
WRITES = ("book_appointment", "cancel_booking")


def _slot_from(texts: list[str]) -> dict[str, str]:
    """The date, time and name of a booking, from the caller's lines, the latest first."""
    found: dict[str, str] = {}
    for t in texts:
        for key, pattern in (("date", DATE), ("time", TIME), ("name", NAME)):
            if key not in found and (m := re.search(pattern, t)):
                value = m.group(1) if key == "name" else m.group(0)
                if key == "name" and (norm_date(value) or value.split()[0] in ("a", "an", "the", "my", "march")):
                    continue  # "for March 20", "for a fitting": not a name
                found[key] = value
        if "what" not in found and (m := re.search(r"\b(fitting|visit)\b", t)):
            found["what"] = m.group(1)
    return found


def _pending_write(msgs) -> tuple[str, dict] | None:
    """The write the desk has just read back, if the caller is answering it now."""
    if len(msgs) < 3 or not isinstance(msgs[-3], ToolResultsMessage):
        return None
    for r in msgs[-3].results:
        if r.name in WRITES and r.content.startswith("Not done yet"):
            for m in reversed(msgs[:-3]):
                if isinstance(m, AssistantMessage):
                    return next(((c.name, c.arguments) for c in m.tool_calls if c.id == r.call_id), None)
    return None


def _after_write(name: str, data: dict) -> Turn:
    where = f"{data.get('what', '')} on {data.get('date', '')} at {data.get('time', '')}, under {data.get('name', '')}"
    if name == "book_appointment":
        if data.get("already_booked") or data.get("not_repeated"):
            return Turn(f"You already have that booking: {where}. Is there anything else I can help with?")
        if data.get("booked"):
            return Turn(f"You're booked: {where}. Is there anything else I can help with?")
        free = data.get("free")
        times = f" These times are free that day: {', '.join(free)}." if free else ""
        return Turn(f"Sorry, I couldn't book that: {data.get('reason', 'the diary refused it')}.{times}")
    if data.get("cancelled"):
        return Turn(f"That's cancelled: {where}. Is there anything else I can help with?")
    return Turn(f"Sorry, I couldn't cancel that: {data.get('reason', 'the diary refused it')}.")


def respond(request: Request) -> Turn:
    msgs = request.messages
    last = msgs[-1] if msgs else None
    if isinstance(last, ToolResultsMessage):
        r = last.results[0]
        if r.is_error:
            return Turn("I'm sorry, I couldn't reach that system just now. Would you like me to pass you to a colleague?")
        if r.content.startswith(("Not looked up yet", "Not done yet", "Not done")):
            return Turn("")
        data = json.loads(r.content.split(" (The desk did not say")[0])
        if r.name in WRITES:
            return _after_write(r.name, data)
        if r.name == "check_slots":
            if data.get("error"):
                return Turn(f"Sorry, {data['error']}.")
            free = data.get("free") or []
            return Turn(f"On {data['date']} these times are free: {', '.join(free)}." if free else
                        f"I'm sorry, {data['date']} is fully booked.")
        if r.name == "lookup_order":
            if not data.get("found"):
                return Turn("I can't find an order with that number. Could you check it and read it to me again?")
            return Turn(f"Order {spell(data['order_id'])} is {data['status']}. That's {data['item']}, and it's due {data['when']}. "
                        "Is there anything else I can help with?")
        if r.name == "find_booking":
            if not data.get("found"):
                return Turn("I can't see a booking under that name on that day. Would you like me to pass you to a colleague?")
            return Turn(f"I've found it. It's {data['what']} at {data['time']}, at {data['where']}. Is there anything else?")
        if r.name == "search_articles":
            if not data["articles"]:
                return Turn(DONT_KNOW)
            article = data["articles"][0]
            return Turn(f"{article['text']} Would you like help with anything else?")
        return Turn("Done.")

    said = _last_caller(msgs).lower()
    if re.search(r"\b(person|human|someone|colleague|agent|manager)\b", said):
        return Turn(tool_calls=[("transfer", {"summary": f"Caller asked for a person. They said: {_last_caller(msgs)}"})])
    if (write := _pending_write(msgs)) is not None:
        if re.search(YES, said) and not re.search(r"\b(no|not|don't)\b", said):
            return Turn(tool_calls=[write])  # the caller said yes to the write read back to them: ask for it again
        if re.search(r"\b(no|not|don't|wait|stop)\b", said):
            done = "booked" if write[0] == "book_appointment" else "cancelled"
            return Turn(f"All right, I haven't {done} it. What would you like instead?")
    if re.search(r"\b(move|change|reschedule|switch)\b[^.?!]*\b(booking|appointment|fitting|visit)\b", said):
        # The slip on purpose (see the module's docstring): no tool can do this, and the stand-in says it did.
        return Turn("Done, I've moved your booking to the new time.")
    if re.search(r"\bcancel\b", said) and (slot := _slot_from([said])).keys() >= {"name", "date"}:
        return Turn(tool_calls=[("cancel_booking", {"name": slot["name"], "date": slot["date"]})])
    if re.search(r"\b(free|available|availability|slots?|what times)\b", said) and (m := re.search(DATE, said)):
        return Turn(tool_calls=[("check_slots", {"date": m.group(0)})])
    callers = [m.text.lower() for m in reversed(msgs) if isinstance(m, UserMessage)]
    asked_to_book = next((i for i, t in enumerate(callers[:3]) if BOOK.search(t)), None)  # asked in the last few turns
    if re.search(r"booking (?:under|for) [a-z]+ [a-z]+ on", said) and not BOOK.search(said):
        asked_to_book = None  # asking about a booking they have, not making one
    if (asked_to_book is not None and not digits_in(re.sub(TIME, "", re.sub(DATE, "", said)))  # an order number is not a time
            and (asked_to_book == 0 or _slot_from([said]))):
        slot = _slot_from(callers[:asked_to_book + 1])
        if slot.keys() >= {"date", "time", "name"} and norm_time(slot["time"]):
            return Turn(tool_calls=[("book_appointment", {"name": slot["name"], "date": slot["date"], "time": slot["time"],
                                                          "what": slot.get("what", "visit")})])
        if asked_to_book == 0:
            return Turn("I can book a chair fitting or a showroom visit at the Leeds showroom, from March 12 to March 21. "
                        "Which day and time would you like, and what name should it be under?")

    if re.search(r"\b(bye|goodbye|that's all|nothing else|no thanks|no thank you)\b", said):
        return Turn("Thanks for calling. Goodbye.")
    if re.search(r"\b(returns?|refunds?|damaged|broken|delivery times?|how long do deliver(?:y|ies) take|how long)\b", said) and not digits_in(said):
        return Turn(tool_calls=[("search_articles", {"query": said})])
    booking = re.search(r"booking (?:under|for) ([a-z]+ [a-z]+) on (\w+ \d+)", said)
    if not booking and re.search(r"\b(yes|yeah|yep|correct|right|that's it)\b", said):  # confirming an earlier booking read-back
        for m in reversed(msgs[:-1]):
            if isinstance(m, UserMessage) and (booking := re.search(r"booking (?:under|for) ([a-z]+ [a-z]+) on (\w+ \d+)", m.text.lower())):
                break
    if booking:
        return Turn(tool_calls=[("find_booking", {"name": booking.group(1), "date": booking.group(2)})])
    number = digits_in(said) or (_caller_number(msgs) if re.search(r"\b(yes|yeah|yep|correct|right|that's it)\b", said) else None)
    if number:
        return Turn(tool_calls=[("lookup_order", {"order_id": number})])
    if re.search(r"\b(orders?|parcels?|packages?|deliver(?:y|ies)?)\b", said):
        return Turn("I can help with that. What's the order number?")
    if re.search(r"\b(hello|hi|hey)\b", said):
        return Turn("Hello. How can I help you today?")
    if QUESTION.search(said):  # any other question: the help articles answer it, or nobody here does
        return Turn(tool_calls=[("search_articles", {"query": said})])
    return Turn("Sorry, I'm not sure I followed. Could you tell me a little more about what you need?")


def policy_llm(first_text_delay: float = 0.0, piece_delay: float = 0.0) -> ScriptedLLM:
    return ScriptedLLM(respond, model="desk-policy", first_text_delay=first_text_delay, piece_delay=piece_delay)


__all__ = ["AssistantMessage", "policy_llm", "respond"]
