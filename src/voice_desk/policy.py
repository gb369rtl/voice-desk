"""A rule-based stand-in for the model, so a whole call runs with no key and no network.

It behaves like a careful support agent: it asks for an order number, looks orders and
bookings up, searches the articles, hands off when asked for a person, and answers in two
or three sentences so there is something to interrupt. A real model replaces it with one
setting; nothing else in the pipeline changes. `first_text_delay` stands in for a real
model's time to first text, so the end-to-end timings include a realistic model wait.
"""

from __future__ import annotations

import json
import re

from .desk import digits_in, spell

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


def respond(request: Request) -> Turn:
    msgs = request.messages
    last = msgs[-1] if msgs else None
    if isinstance(last, ToolResultsMessage):
        r = last.results[0]
        if r.is_error:
            return Turn("I'm sorry, I couldn't reach that system just now. Would you like me to pass you to a colleague?")
        if r.content.startswith("Not looked up yet"):
            return Turn("")
        data = json.loads(r.content)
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
