"""Cut a streaming answer into sentences, so each one can be spoken as soon as it is complete.

A sentence ends at . ! or ? followed by a space (or the end of the answer), except
after a common abbreviation, inside a number ("4.5"), or after a single initial.
A very long first clause is cut at a comma, so the first audio is not held back by
one long sentence.
"""

from __future__ import annotations

import re

ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st", "no", "vs", "etc", "e.g", "i.e", "approx", "dept", "jan", "feb", "mar", "apr", "jun",
                 "jul", "aug", "sep", "sept", "oct", "nov", "dec", "mon", "tue", "wed", "thu", "fri", "sat", "sun", "inc", "ltd"}
END = re.compile(r"([.!?]+)([\"')\]]*)(\s+)")


class SentenceSplitter:
    def __init__(self, first_clause_chars: int = 90):
        self.buffer = ""
        self.first_clause_chars = first_clause_chars
        self.emitted = 0

    def feed(self, text: str) -> list[str]:
        """Add text; return any sentences that are now complete."""
        return [r.strip() for r in self.feed_raw(text) if r.strip()]

    def flush(self) -> list[str]:
        """The end of the answer: whatever is left is the last sentence."""
        return [r.strip() for r in self.flush_raw() if r.strip()]

    def feed_raw(self, text: str) -> list[str]:
        """As feed, but each sentence exactly as it came, with the space after it: joined, they are the text fed so far
        up to the last sentence's end. The claim check (agent.py) passes the model's words on unchanged this way."""
        self.buffer += text
        out = []
        while True:
            cut = self._find_end()
            if cut is None and self.emitted == 0 and len(self.buffer) > self.first_clause_chars:
                comma = self.buffer.find(", ", 20)
                cut = comma + 2 if comma >= 0 else None
            if cut is None:
                return out
            raw, self.buffer = self.buffer[:cut], self.buffer[cut:]
            out.append(raw)
            if raw.strip():
                self.emitted += 1

    def flush_raw(self) -> list[str]:
        rest, self.buffer = self.buffer, ""
        if rest.strip():
            self.emitted += 1
        return [rest] if rest else []

    def _find_end(self) -> int | None:
        for m in END.finditer(self.buffer):
            before = self.buffer[: m.start()]
            word = re.split(r"\s", before)[-1].lower().rstrip(".")
            if m.group(1) == "." and (word in ABBREVIATIONS or (len(word) == 1 and word.isalpha())):
                continue
            return m.end()
        return None


def split_all(text: str) -> list[str]:
    s = SentenceSplitter(first_clause_chars=10**9)
    return s.feed(text) + s.flush()
