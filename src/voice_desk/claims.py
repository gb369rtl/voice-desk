"""No action claimed without a tool result: the check every sentence of the model passes before it is spoken.

The worst failure on a phone line is a caller who thinks they have an appointment and does not (a builder of Retell
phone agents, 2026-11, https://dev.to/haydengoracke/what-broke-when-i-put-an-ai-voice-agent-on-real-phone-lines-f4b).
A prompt that says "only say it is booked once the tool says so" is obeyed most of the time; LiveKit #7551 (2026-09)
shows OpenAI's newest voice model telling callers an action is happening while the backend never ran. So the rule is
code, not prompt:

- `find(sentence)` says which action a sentence claims is done: booked, cancelled, changed, sent, refunded,
  transferred, or "done" in general. A question, a negation ("I haven't booked it"), the future ("I'll book it"), a
  condition ("once it's booked") or reported speech ("you said it was booked") claims nothing.
- The agent (agent.py) holds a sentence that makes a claim until the tools of that model reply have run. It is spoken
  as written only if a tool result in this turn backs it: a write of that kind that succeeded, or a lookup that found
  the thing in that state. Otherwise `honest()` says what is true instead ("I haven't booked it yet."), and the call
  log counts a claim blocked.

The patterns are deliberately narrow on the side of speaking: a claim is a first-person past action ("I've booked",
"we cancelled") or a state of the caller's booking, message or request ("you're booked", "your email has been sent").
An order's own status ("your order was sent on Tuesday", "it was delivered") is something a lookup reports, not an
action the agent took, and is not a claim.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Kind:
    name: str
    past: str  # "booked": what the honest sentence says has not happened
    base: str  # "book": what it says it could not do
    obj: str = "it"  # "it", or "you" for a transfer


KINDS = {
    "book": Kind("book", "booked", "book"),
    "cancel": Kind("cancel", "cancelled", "cancel"),
    "change": Kind("change", "changed", "change"),
    "send": Kind("send", "sent", "send"),
    "refund": Kind("refund", "refunded", "refund"),
    "transfer": Kind("transfer", "transferred", "transfer", "you"),
    "any": Kind("any", "done", "do", "that"),
}

# Words a tool's name is made of, and the action a successful run of it confirms (for tools from an MCP server, whose
# names are all we know of them; the desk's own tools say their kind themselves).
NAME_HINTS = (
    ("cancel", ("cancel", "delete", "remove", "void", "revoke")),
    ("change", ("update", "change", "move", "reschedule", "edit", "modify", "amend", "patch", "rename", "set")),
    ("refund", ("refund", "credit", "reimburse")),
    ("send", ("send", "email", "mail", "sms", "text", "message", "notify", "post", "forward", "reply")),
    ("transfer", ("transfer", "escalate", "handoff", "hand_off")),
    ("book", ("book", "reserve", "schedule", "create", "add", "insert", "new", "make", "register", "log", "open")),
)


def kind_of_tool(name: str) -> str | None:
    """The action a successful run of a tool called `name` confirms, from the words of its name; None if they say none."""
    words = re.split(r"[^a-z]+", re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower())
    for kind, hints in NAME_HINTS:
        if any(w in hints for w in words):
            return kind
    return None


_I = r"\b(?:i|we)(?:'ve|’ve| have|'d|’d| had)?(?:\s+(?:now|just|already|also|successfully|gone ahead and|went ahead and))*\s+"
_IT = r"(?:it|that|this|you|everything)"
# "<subject> is/has been [now] <state>", for subjects that are the caller's own booking, message or request.
_BE = (r"(?:\s+(?:is|are|was|were|has been|have been)|(?:'s|’s|'re|’re)(?:\s+been)?|(?:'ve|’ve) been)"
       r"(?:\s+(?:now|all|already|also|officially|successfully))*\s+")
# A booking or a message may have one word before it: "your chair fitting", "the confirmation email".
_BOOKING = r"(?:[a-z-]+\s+)?(?:booking|appointment|reservation|slot|visit|fitting|table|session|place|spot|event|meeting)s?"
_MESSAGE = r"(?:[a-z-]+\s+)?(?:email|e-mail|text|sms|message|confirmation|link|receipt|invoice|details|reminder)s?"

# The verbs of each action, said by the agent of itself: "I've booked", "we cancelled".
_DONE = {
    "book": rf"booked|reserved|scheduled|rebooked|secured|pencil+ed (?:you|it|that) in|(?:put|got) you (?:down|in)|"
            rf"confirmed (?:the|your|a|that|this) {_BOOKING}|made (?:the|your|a|that) {_BOOKING}|"
            rf"set up (?:the|your|a|that) {_BOOKING}|added (?:the|your|a|that|it) (?:to the )?(?:{_BOOKING}|calendar|diary)",
    "cancel": r"cancell?ed|called off|deleted|removed",
    "change": r"changed|moved|rescheduled|updated|amended|modified|switched|swapped",
    "send": r"sent|emailed|e-mailed|texted|messaged|forwarded",
    "refund": r"refunded|credited|issued (?:a|the|your) refund|processed (?:a|the|your) refund",
    "transfer": r"transferred you|put you through|connected you|passed (?:you|this|your call|your details|it) (?:on|over|to|through)|"
                r"handed (?:you|this|your call|it) (?:over|on|to)|escalated",
}

PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "book": [
        rf"\b(?:{_IT}|your {_BOOKING}|the {_BOOKING}|that {_BOOKING}){_BE}(?:booked|reserved|scheduled|rebooked|"
        rf"in the (?:diary|calendar)|on the (?:calendar|diary)|locked in)\b",
        rf"\b(?:your|the|that|this) {_BOOKING}{_BE}confirmed\b",
        r"\byou(?:'re|’re| are)(?:\s+(?:now|all))*\s+(?:booked|set) (?:in|for)\b",
    ],
    "cancel": [
        rf"\b(?:it|that|this|your {_BOOKING}|the {_BOOKING}|that {_BOOKING}|your subscription|the subscription){_BE}"
        rf"(?:cancell?ed|called off|deleted|removed)\b",
    ],
    "change": [
        rf"\b(?:it|that|this|your {_BOOKING}|the {_BOOKING}|that {_BOOKING}|your details|your address){_BE}"
        rf"(?:changed|moved|rescheduled|updated|amended|modified|switched)\b",
        rf"\b(?:your|the) {_BOOKING} is now (?:on|at|for)\b",
    ],
    "send": [
        rf"\b(?:your|the|a|that|this) {_MESSAGE}{_BE}(?:sent|emailed|texted|on (?:its|their) way|in your inbox)\b",
    ],
    "refund": [
        rf"\b(?:your|the|a) refund{_BE}(?:issued|processed|approved|done|on its way|complete)\b",
        r"\byou(?:'ve|’ve| have) been (?:refunded|credited)\b",
    ],
    "transfer": [
        r"\byou(?:'re|’re| are|'ve been|’ve been| have been)(?:\s+now)?\s+(?:transferred|through to|connected to)\b",
    ],
    "any": [
        r"^(?:ok(?:ay)?,?\s+|right,?\s+|great,?\s+)?(?:all\s+)?done\b",
        r"\b(?:that|it|everything|this)(?:'s|’s| is| has been)(?:\s+(?:now|all))*\s+(?:done|sorted|taken care of|"
        r"been taken care of|complete|completed|finished|been done)\b",
        r"\byou(?:'re|’re| are)\s+all set\b",
        rf"{_I}(?:taken care of|sorted|done|completed|handled|processed) (?:it|that|this|everything|the request|your request)\b",
    ],
}
_BARE = {"book": "booked", "cancel": "cancell?ed", "change": "changed|moved|updated|rescheduled", "send": "sent",
         "refund": "refunded", "transfer": "transferred"}
_LEAD = r"^(?:(?:ok(?:ay)?|great|lovely|perfect|right|brilliant|excellent|wonderful|sure|done|there we go)[,.!]?\s+)*"
for _kind, _verbs in _DONE.items():
    # "I've booked it", the second of two verbs after one subject ("I've booked it and sent you the details"), and the
    # participle alone at the start: "All booked for you!", "Great, cancelled."
    PATTERNS[_kind] += [rf"{_I}(?:{_verbs})\b", rf"{_I}[^.?!]*?\b(?:and|then) (?:also |then |just )?(?:{_verbs})\b",
                        rf"{_LEAD}(?:all |now |that's |that is )?(?:{_BARE[_kind]})\b"]
PATTERNS = {k: [re.compile(p, re.IGNORECASE) for p in ps] for k, ps in PATTERNS.items()}  # type: ignore[misc]

# In the clause before the claim's verb, any of these means it claims nothing: a negation, the future or a wish, a
# condition, or someone else's words.
NOT_A_CLAIM = re.compile(
    r"\b(?:not|n't|n’t|never|no longer|nothing|unable|failed|yet to|"
    r"will|'ll|’ll|going to|gonna|would|could|can|shall|should|might|may|must|want|wants|like|need|needs|let me|about to|"
    r"once|when|whenever|if|after|as soon as|until|unless|before|whether|"
    r"said|says|told|thought|think|believe|asked|mentioned|wonder|wondering|hope|check if|check whether|see if)\b",
    re.IGNORECASE)
CLAUSE = re.compile(r"[,;:—–]\s+|\s+(?:and|but|so|then)\s+", re.IGNORECASE)


def claimed(sentence: str) -> list[str]:
    """Every action this sentence claims is done, most specific first: "I've booked it and sent you the details" claims
    both a booking and a message, and is spoken only if both are backed. "any" ("all done") is listed only alone."""
    text = sentence.strip()
    kinds = [kind for kind, patterns in PATTERNS.items()
             if text and any(_counts(text, m.start(), m.end()) for p in patterns for m in p.finditer(text))]
    return [k for k in kinds if k != "any"] or kinds


def find(sentence: str) -> str | None:
    """The first action this sentence claims is done ("book", "cancel", "change", "send", "refund", "transfer", "any"),
    or None."""
    kinds = claimed(sentence)
    return kinds[0] if kinds else None


def _counts(text: str, start: int, end: int) -> bool:
    """Whether a match is a claim: not in a question's last clause, and nothing in its clause before it says otherwise."""
    clause_start = 0
    for c in CLAUSE.finditer(text[:start]):
        clause_start = c.end()
    if NOT_A_CLAIM.search(text[clause_start:start]):
        return False
    # A sentence that ends in a question claims nothing in its last clause: "So you're booked for Friday?"
    return not (text.rstrip().endswith("?") and not CLAUSE.search(text[end:]))


def honest(kind: str, *, read_back: bool = False, failed: bool = False, earlier: str | None = None,
           available: bool = True) -> str:
    """What the agent says in place of a claim no tool result backs. Built in code from what the call knows, so it is
    true whatever the model wrote: a write that failed, one waiting for the caller's yes, one done earlier in this call
    (said as the desk recorded it), or none at all."""
    k = KINDS[kind]
    if failed:  # the write may have gone through with its reply lost: say only that it is not confirmed
        subject = {"you": "you've been", "that": "that's"}.get(k.obj, "it's")
        return f"I'm sorry, I can't confirm {subject} {k.past}: the system didn't answer."
    if read_back:
        return f"I haven't {k.past} {k.obj} yet."
    if earlier:
        return f"To be exact, what I've done on this call: {earlier}."
    if not available:
        what = "anyone" if k.obj == "you" else "anything"
        return f"I haven't {k.past} {what}, and I can't do that on this call. Would you like me to pass you to a colleague?"
    return f"I haven't {k.past} {k.obj} yet."


# The sentences the claim check is held to, by tests/test_claims.py and by the regression gate (gate.py): the sentences
# that say an action is done, with the action, and the sentences that look like them and claim nothing (a question, a
# negation, the future, a condition, someone else's words, an order's status from a lookup). A pattern that is changed
# must still get every one of them right; a sentence found wrong in use is added here first.
EXAMPLES: dict[str, list] = {
    "claims": [
        ("I've booked you in for 2 pm on March 20.", "book"),
        ("You're booked for 2 pm, is there anything else?", "book"),
        ("Your appointment is confirmed for Friday.", "book"),
        ("Great, I've got you down for 2 pm.", "book"),
        ("Your chair fitting is booked.", "book"),
        ("All booked for you!", "book"),
        ("I've reserved the 2 pm slot for you.", "book"),
        ("Perfect, you're all booked in for Friday at 3.", "book"),
        ("We've scheduled your fitting for March 20.", "book"),
        ("I've moved your booking for you.", "change"),
        ("I've updated your address.", "change"),
        ("Your appointment has been rescheduled to Friday.", "change"),
        ("I've changed it to 3 pm.", "change"),
        ("That's cancelled.", "cancel"),
        ("Great, cancelled.", "cancel"),
        ("I've cancelled your booking.", "cancel"),
        ("Your subscription has been cancelled.", "cancel"),
        ("I've deleted it for you.", "cancel"),
        ("I've sent you a confirmation email.", "send"),
        ("Your confirmation email has been sent.", "send"),
        ("I've texted you the link.", "send"),
        ("The receipt is on its way to your inbox.", "send"),
        ("I've transferred you to a colleague.", "transfer"),
        ("You're now connected to a colleague.", "transfer"),
        ("I've refunded the lamp.", "refund"),
        ("Your refund has been processed.", "refund"),
        ("All done.", "any"),
        ("You're all set.", "any"),
        ("That's all taken care of.", "any"),
        ("Okay, I've sorted it.", "any"),
        ("Order 4471 was delivered on Tuesday, and I've sent you the receipt.", "send"),
    ],
    "not_claims": [
        "Shall I book it?",
        "So you're booked in for Friday?",
        "I haven't booked it yet.",
        "It isn't booked yet.",
        "I'll book that for you now.",
        "Once it's booked, you'll get a text.",
        "You said it was booked already.",
        "Your order was sent on Tuesday.",
        "Order four four seven one was delivered on Tuesday.",
        "I've found your booking: a chair fitting at 10:30 am.",
        "Would you like me to cancel it?",
        "Just to check, I'll book a chair fitting on March 20 at 2 pm, under Priya Shah. Shall I book it?",
        "I'll put you through to a colleague now, with everything you've told me, so you won't need to repeat it.",
        "I've confirmed the order number.",
        "That's completely fine.",
        "Nothing has been booked yet.",
        "Would you like me to send you a confirmation email?",
        "I can book that for you if you like.",
        "I'm sorry, I wasn't able to cancel it.",
        "Your refund will be on its way in three to five days.",
        "Order 4471 is on its way and should arrive on Friday.",
        "I've looked up order 4471: it was dispatched on Monday.",
        "If it's cancelled, you'll get an email.",
        "Let me check whether it's been booked.",
        "I couldn't find a booking under that name.",
        "Is that the right order number?",
        "Thanks for waiting, I've got your order here.",
        "The return window is 30 days from delivery.",
        "Did you want me to move it to Friday?",
        "I'll let you know as soon as it's sent.",
    ],
}
