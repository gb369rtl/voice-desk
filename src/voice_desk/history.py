"""A stored call, read back as a transcript: who said what, when, what was heard, and how long each stage took.

The console's call log shows this. Each row is one thing said on the line:

- a caller row: the final transcript, how confident the recogniser was, whether it was
  typed, and what it did to a pending read-back (confirmed, corrected, rejected);
- an agent row: the answer, the part the caller actually heard when they cut in, the
  tools it ran, the value it read back, every barge-in (paused, then stopped or resumed),
  and the turn's stage timings.

Calls stored before the database had an event turn column, per-turn read-back lists or
spoken-line events are still read: their events are placed in turns by counting caller
turns, a read-back repeated from the turn before is not shown twice, and the greeting is
taken to be the fixed one of that time.
"""

from __future__ import annotations

import json
import re
import statistics
from typing import Any

from .store import Store

# The greeting of calls stored before each spoken line was logged. Newer calls store the greeting they had, which since
# 2026-11-27 says the caller is talking to an AI; this older one did not, and is shown as it was said.
OLD_GREETING = "Hi, you're through to the support desk. How can I help?"
STAGES = ("endpoint_wait", "asr_final", "llm_first_text", "tts_first_audio", "end_of_speech_to_first_audio_sent",
          "end_of_speech_to_first_audio_heard")
TEST_CALL_ID = re.compile(r"^[a-z][a-z0-9-]*-[0-9a-f]{6}$")


def _load(text: str | None) -> Any:
    if text is None or text == "":
        return None
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


def source_of(call: dict[str, Any]) -> str:
    """'console' for a call from the browser, 'test call' for one of the scripted calls."""
    if call.get("source"):
        return call["source"]
    return "test call" if TEST_CALL_ID.match(call["id"]) else "console"


def agent_label(spec: str | None, source: str | None = None) -> str:
    if spec == "scripted:desk-policy" or (not spec and source == "test call"):  # `measure` has only ever run the rule-based agent
        return "rule-based stand-in"
    return spec or "not recorded"


STAGE_NAMES = {"vad": "Voice detection", "asr": "Speech to text", "tts": "Voice", "turn": "End of turn", "denoise": "Noise suppression"}


def engine_label(kind: str, name: str) -> str:
    """A stored engine name as a person would read it: 'faster-whisper:base.en' is 'faster-whisper base.en'."""
    fixed = {"energy": "loudness over a noise floor (stand-in)", "silero": "Silero VAD",
             "scripted": "typed text (stand-in)", "tone": "a tone, not speech (stand-in)", "dtln": "DTLN noise suppression (adds 24 ms)"}
    if name in fixed:
        return fixed[name]
    if m := re.fullmatch(r"silence\+text-(\d+)/(\d+)ms", name):
        return f"silence plus text: {int(m[1]):,} ms, or {int(m[2]):,} ms when the words trail off"
    if m := re.fullmatch(r"silence-(\d+)ms", name):
        return f"silence: {int(m[1]):,} ms"
    if m := re.fullmatch(r"smart-turn-v3\+(\d+)ms", name):
        return f"Smart Turn v3, with a {int(m[1]):,} ms silence fallback"
    engine, _, model = name.partition(":")
    pretty = {"faster-whisper": "faster-whisper", "piper": "Piper", "kokoro": "Kokoro"}.get(engine)
    return f"{pretty} {model}" if pretty and model else name


def engine_labels(engines: dict[str, str]) -> list[dict[str, str]]:
    return [{"kind": k, "stage": STAGE_NAMES.get(k, k), "name": v, "label": engine_label(k, v)} for k, v in engines.items()]


def readback_value(value: str) -> str:
    """'5180' stays as it is; a booking's 'priya shah|march 12' reads 'Priya Shah, March 12'."""
    return ", ".join(part.strip().title() for part in value.split("|")) if "|" in value else value


def _event_turns(events: list[dict[str, Any]]) -> list[int]:
    """The turn each event belongs to. Newer rows carry it; older ones are placed by counting caller turns."""
    turn, out = 0, []
    for e in events:
        if e.get("turn") is not None:
            turn = e["turn"]
            out.append(turn)
            continue
        if e["kind"] == "caller_turn":
            turn += 1
        out.append(turn)
        if e["kind"] == "caller_continued":
            turn -= 1  # that turn was undone and reopened
    return out


def summary_row(call: dict[str, Any]) -> dict[str, Any]:
    """One row of the call list."""
    engines = _load(call.get("engines")) or {}
    return {
        "id": call["id"], "started": call["started"], "ended": call["ended"], "how_it_ended": call["how_it_ended"],
        "duration_s": round(call["ended"] - call["started"], 1) if call.get("ended") else None,
        "source": source_of(call), "agent": agent_label(call.get("agent"), source_of(call)), "engines": engines,
        "engine_labels": engine_labels(engines), "standin": is_standin(engines),
        "turns": call.get("turns", 0), "barge_ins": call.get("paused", 0), "stopped": call.get("stopped", 0),
        "read_back": call.get("read_back", 0), "first_audio_median_ms": call.get("first_audio_median_ms"),
        "claims_blocked": call.get("claims_blocked", 0),
    }


STANDIN_NAMES = {"vad": ("energy",), "asr": ("scripted",), "tts": ("tone",)}


def is_standin(engines: dict[str, str]) -> bool:
    return any(engines.get(k) in names for k, names in STANDIN_NAMES.items())


def handoff_record(events: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The hand-off record (handoff.py) stored with the call. A call handed off before records were kept has only the
    one-sentence summary the agent wrote, which comes back marked as such."""
    stored = next((_load(e["detail"]) for e in events if e["kind"] == "handoff"), None)
    if isinstance(stored, dict):
        return stored
    summary = next((t["arguments"].get("summary") for r in rows for t in r.get("tools", []) if t["tool"] == "transfer" and t["status"] == "ok"),
                   None)
    return {"agent_note": summary, "legacy": True} if summary is not None else None


def transcript(store: Store, call_id: str) -> dict[str, Any]:
    """The call as rows to read, in the order they happened. Raises KeyError for an unknown call."""
    raw = store.call(call_id)
    call = raw["call"]
    events = raw["events"]
    turn_of = _event_turns(events)
    per_turn: dict[int, dict[str, list]] = {}

    def bucket(turn: int) -> dict[str, list]:
        return per_turn.setdefault(turn, {"events": [], "tools": [], "timings": []})

    for e, turn in zip(events, turn_of):
        bucket(turn)["events"].append({**e, "detail": _load(e["detail"])})
    for t in raw["tool_calls"]:
        bucket(t["turn"])["tools"].append(t)
    timings: dict[int, dict[str, float]] = {}
    for t in raw["timings"]:
        timings.setdefault(t["turn"], {})[t["stage"]] = t["ms"]
    turns = {t["turn"]: t for t in raw["turns"]}
    numbers = sorted(set(turns) | set(per_turn) | {0})

    rows: list[dict[str, Any]] = []
    previous_readback: list[dict] = []
    for n in numbers:
        stored = turns.get(n, {})
        b = per_turn.get(n, {"events": [], "tools": [], "timings": []})
        evs = b["events"]
        caller_event = next((e for e in evs if e["kind"] == "caller_turn"), None)
        readback = _load(stored.get("readback"))
        if isinstance(readback, dict):  # stored before per-turn lists: the last entry so far, maybe the previous turn's
            readback = [] if [readback] == previous_readback else [readback]
            previous_readback = [_load(stored.get("readback"))]
        else:
            readback = readback or []
            previous_readback = readback[-1:]
        readback = [{**r, "shown": r.get("shown") or readback_value(str(r.get("value", ""))),
                     **({"to_shown": readback_value(str(r["to"]))} if r.get("to") else {})} for r in readback]
        if n > 0:
            detail = (caller_event or {}).get("detail") or {}
            text = stored.get("caller_text")
            if text is None:
                text = detail.get("text", "") if isinstance(detail, dict) else ""
            rows.append({
                "who": "caller", "turn": n, "at_ms": (caller_event or {}).get("t_ms"), "text": text or "",
                "confidence": detail.get("confidence") if isinstance(detail, dict) else None,
                "typed": bool(isinstance(detail, dict) and detail.get("typed")),
                "keyed": bool(isinstance(detail, dict) and detail.get("keyed")),
                "no_words": not (text or "").strip(),
                "threshold_raised": any(e["kind"] == "threshold_raised" for e in evs),
                "readback": [r for r in readback if r.get("outcome") != "read back"],
            })
        lines = [e for e in evs if e["kind"] == "line"]
        said = stored.get("agent_text")
        if not said and lines:
            said = lines.pop(0)["detail"].get("text", "")
        elif not said and n == 0:
            said = OLD_GREETING
        pauses = [e for e in evs if e["kind"] in ("barge_in_pause", "barge_in_resumed", "barge_in_stopped")]
        barge_ins: list[dict[str, Any]] = []
        for e in pauses:
            if e["kind"] == "barge_in_pause":
                barge_ins.append({"at_ms": e["t_ms"], "pause_ms": round((e["detail"] or {}).get("ms", 0), 1), "outcome": "paused"})
                continue
            if not barge_ins or barge_ins[-1]["outcome"] != "paused":  # stopped with no pause first: a typed turn over the answer
                barge_ins.append({"at_ms": e["t_ms"], "pause_ms": None, "outcome": "paused"})
            last = barge_ins[-1]
            if e["kind"] == "barge_in_resumed":
                last.update(outcome="resumed", words=e["detail"] or "")
            else:
                d = e["detail"] or {}
                last.update(outcome="stopped", words=d.get("why", ""), heard=d.get("heard", ""))
        errors = [str(e["detail"]) for e in evs if e["kind"] == "agent_error"]
        blocked = [e["detail"] for e in evs if e["kind"] == "claim_blocked" and isinstance(e["detail"], dict)]
        stages = timings.get(n, {}) if n > 0 else {}
        if n == 0:
            at = next((e["t_ms"] for e in evs if e["kind"] in ("line", "barge_in_pause")), 0.0)
        else:  # about when its first audio went out: the transcript was ready at the caller's row, then the model and the voice
            at = (caller_event or {}).get("t_ms")
            if at is not None:
                at += stages.get("llm_first_text", 0.0) + stages.get("tts_first_audio", 0.0)
        rows.append({
            "who": "agent", "turn": n, "at_ms": at,
            "text": said or "", "interrupted": bool(stored.get("interrupted")), "heard": stored.get("heard_text"),
            "tools": [{"tool": t["tool"], "arguments": _load(t["arguments"]) or {}, "status": t["status"], "ms": t["ms"],
                       "result": _load(t["result"])} for t in b["tools"]],
            "readback": [r for r in readback if r.get("outcome") == "read back"],
            "barge_ins": barge_ins, "errors": errors, "timings": dict(stages), "blocked": blocked,
            "disclosed_again": any(e["kind"] == "disclosure_again" for e in evs),
            "offered_keypad": any(e["kind"] == "keypad_offered" for e in evs),
        })
        for e in lines:  # further fixed lines in this turn: "Are you still there?", the goodbye
            rows.append({"who": "agent", "turn": n, "at_ms": e["t_ms"], "text": (e["detail"] or {}).get("text", ""), "line": True,
                         "interrupted": False, "heard": None, "tools": [], "readback": [], "barge_ins": [], "errors": [],
                         "timings": {}})
    rows = [r for r in rows if not (r["who"] == "agent" and r["turn"] > 0 and not r["text"] and not r["tools"]
                                    and not r["barge_ins"] and not r["errors"] and not r["timings"])]

    desk = next((d for e in events if e["kind"] == "desk" and isinstance(d := _load(e["detail"]), dict)), {})
    heard = [r["timings"]["end_of_speech_to_first_audio_heard"] for r in rows if "end_of_speech_to_first_audio_heard" in r.get("timings", {})]
    all_barge = [b for r in rows for b in r.get("barge_ins", [])]
    pause_ms = [b["pause_ms"] for b in all_barge if b["pause_ms"] is not None]
    all_readback = [x for r in rows for x in r["readback"]]
    summary = {
        "caller_turns": sum(1 for r in rows if r["who"] == "caller" and not r["no_words"]),
        "first_audio_ms": {"n": len(heard), "median": round(statistics.median(heard), 1) if heard else None,
                           "max": max(heard) if heard else None},
        "barge_ins": {"paused": len(all_barge), "stopped": sum(1 for b in all_barge if b["outcome"] == "stopped"),
                      "resumed": sum(1 for b in all_barge if b["outcome"] == "resumed"),
                      "pause_median_ms": round(statistics.median(pause_ms), 1) if pause_ms else None},
        "read_backs": {k: sum(1 for x in all_readback if x.get("outcome") == k) for k in ("read back", "confirmed", "corrected", "rejected", "keyed")},
        "handoff": handoff_record(events, rows),
        "claims_blocked": sum(len(r.get("blocked") or []) for r in rows),
        # Calls made before 2026-12-01 had no claim check: their log says nothing about claims, rather than "0 blocked".
        "claims_checked": bool(desk.get("claims_checked")),
        "masked": bool(desk.get("masked")),  # names and numbers in this log are masked (privacy.py)
    }
    head = summary_row({**call, "turns": summary["caller_turns"], "paused": summary["barge_ins"]["paused"],
                        "stopped": summary["barge_ins"]["stopped"], "read_back": summary["read_backs"]["read back"],
                        "claims_blocked": summary["claims_blocked"],
                        "first_audio_median_ms": summary["first_audio_ms"]["median"]})
    return {"call": head, "summary": summary, "rows": rows, "stages": list(STAGES)}
