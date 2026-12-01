"""Privacy in the call log: names, phone numbers, emails, card-like and ID numbers masked in what is kept; calls deleted
after a set number of days (or when they end); and an optional line at the start of a call saying so.

Retell ships PII redaction "when possible"; Vapi users build their own redaction middleware; a Dograh user asked for
private traces (docs/market-gaps.md). The call itself still hears everything: only what is written down is masked.
"""

from __future__ import annotations

import json
import sqlite3
import time

from fastapi.testclient import TestClient

from voice_desk import cli
from voice_desk.call import Settings
from voice_desk.privacy import Masker, consent_line
from voice_desk.server import app, default_agent, standin_engines
from voice_desk.store import Store


def test_the_masker_masks_what_identifies_a_caller_and_keeps_what_a_log_is_read_for():
    m = Masker(known=lambda: {"4471"})
    m.learn_text("Hi, my name is Priya Shah and I'm calling about a booking.")
    m.learn_args({"name": "Tom Okafor", "date": "March 14"})
    cases = {
        "Where is my order? It's 4471.": "Where is my order? It's [number ending 71].",
        "Just to check, that's order four four seven one. Is that right?": "Just to check, that's order [number ending 71]. Is that right?",
        "Mail priya.shah@example.com or p dot shah at example dot co dot uk": "Mail [email] or [email]",
        "Card 4111 1111 1111 1111 please": "Card [card ending 1111] please",
        "Call me on +44 7700 900123 or 07700 900456": "Call me on [phone ending 23] or [phone ending 56]",
        "My account number is 12345678": "My account number is [number ending 78]",
        "zero seven seven zero zero nine zero zero one two three": "[number ending 23]",
        "Your reference is CC4954EA": "Your reference is [reference ending 4EA]",
        "Booked under Priya Shah. Priya said thanks, and so did Tom.": "Booked under [name]. [name] said thanks, and so did [name].",
        # Dates, times, prices and years stay: they are what a log is read for, not who called.
        "A fitting on March 20 at 10:30 am costs 180 pounds in 2026.": "A fitting on March 20 at 10:30 am costs 180 pounds in 2026.",
    }
    for said, kept in cases.items():
        assert m.text(said) == kept, said


def test_json_is_masked_value_by_value():
    m = Masker()
    m.learn_args({"name": "Priya Shah", "order_id": "4471"})
    assert m.mask({"name": "Priya Shah", "order_id": "4471", "found": True, "items": ["for Priya"]}) == \
        {"name": "[name]", "order_id": "[number ending 71]", "found": True, "items": ["for [name]"]}


def typed_call(c: TestClient, lines: list[str], until: str = "listening") -> list[dict]:
    seen: list[dict] = []
    with c.websocket_connect("/ws") as ws:
        for line in lines:
            ws.send_text(json.dumps({"type": "typed", "text": line}))
            n = sum(1 for m in seen if m["type"] == until)
            for _ in range(3000):
                msg = ws.receive()
                if msg.get("bytes"):
                    cid = int.from_bytes(msg["bytes"][:4], "little")
                    ws.send_text(json.dumps({"type": "playing", "chunk": cid}))
                    ws.send_text(json.dumps({"type": "played", "chunk": cid, "samples": (len(msg["bytes"]) - 8) // 2}))
                    continue
                m = json.loads(msg["text"])
                seen.append(m)
                if m["type"] == until and sum(1 for x in seen if x["type"] == until) > n:
                    break
        ws.send_text(json.dumps({"type": "hangup"}))
    return seen


def test_the_stored_call_is_masked_and_the_call_itself_heard_everything(tmp_path):
    db = tmp_path / "calls.db"
    c = TestClient(app(standin_engines, default_agent(None), Store(db), Settings(mask=True)))
    seen = typed_call(c, ["Hello, where is my order? It's 4471.", "Yes, that's right.",
                          "Can I book a showroom visit on March 15 at 10:30 am under Ann Lee?", "Yes."])
    spoken = " ".join(m["text"] for m in seen if m["type"] == "sentence")
    assert "under Ann Lee" in spoken and "four four seven one" in spoken  # the live call: nothing masked
    raw = sqlite3.connect(db).execute(
        "select group_concat(caller_text || agent_text || coalesce(readback, ''), ' ') from turns").fetchone()[0]
    raw += " ".join(r[0] or "" for r in sqlite3.connect(db).execute("select arguments || result from tool_calls"))
    raw += " ".join(r[0] or "" for r in sqlite3.connect(db).execute("select detail from events"))
    for secret in ("4471", "four four seven one", "Ann Lee", "ann lee"):
        assert secret not in raw, secret
    assert "[name]" in raw and "[number ending 71]" in raw and "March 15" in raw  # what the log is read for stays
    call_id = c.get("/api/calls").json()[0]["id"]
    t = c.get(f"/api/calls/{call_id}/transcript").json()
    assert t["summary"]["masked"] is True
    assert t["rows"][1]["text"] == "Hello, where is my order? It's [number ending 71]."


def test_a_name_learned_late_is_masked_in_the_early_turns_too(tmp_path):
    db = tmp_path / "calls.db"
    c = TestClient(app(standin_engines, default_agent(None), Store(db), Settings(mask=True)))
    typed_call(c, ["Hello, Ann here.", "Can I book a showroom visit on March 15 at 10:30 am under Ann Lee?", "No."])
    first = sqlite3.connect(db).execute("select caller_text from turns where turn = 1").fetchone()[0]
    assert first == "Hello, [name] here."


def test_masking_can_be_turned_off_for_a_desk_on_ones_own_machine(tmp_path):
    db = tmp_path / "calls.db"
    c = TestClient(app(standin_engines, default_agent(None), Store(db), Settings(mask=False)))
    typed_call(c, ["Where is my order? It's 4471."])
    assert sqlite3.connect(db).execute("select caller_text from turns where turn = 1").fetchone()[0] == "Where is my order? It's 4471."


def test_serve_masks_by_default_and_says_so(tmp_path, monkeypatch):
    monkeypatch.delenv("VOICE_DESK_MASK", raising=False)
    args = cli.parser().parse_args(["serve", "--engines", "standin", "--db", str(tmp_path / "c.db")])
    api, config = cli.build(args)
    assert config["privacy"] == {"masked": True, "retention_days": None, "consent_line": None}
    off = cli.parser().parse_args(["serve", "--engines", "standin", "--db", str(tmp_path / "c.db"), "--no-mask",
                                   "--retention-days", "30", "--consent"])
    _, config = cli.build(off)
    assert config["privacy"]["masked"] is False and config["privacy"]["retention_days"] == 30
    assert config["privacy"]["consent_line"] == "This call is transcribed and kept for 30 days."


# ---- how long a call is kept ----------------------------------------------------------------------------------------
def test_calls_older_than_the_retention_are_deleted(tmp_path):
    store = Store(tmp_path / "calls.db")
    for call_id, age_days in (("old", 40), ("new", 1)):
        store.start_call(call_id, {"vad": "energy"})
        store.turn(call_id, 1, caller_text="hello")
        store.event(call_id, 0, "line", {"text": "hi"})
        store.tool_call(call_id, 1, "lookup_order", {"order_id": "1"}, {}, 1.0, "ok")
        store.timing(call_id, 1, "asr_final", 10)
        store._run("update calls set started = ? where id = ?", (time.time() - age_days * 86400, call_id))
    assert store.purge(older_than_days=30) == 1
    assert [c["id"] for c in store.calls()] == ["new"]
    for table in ("turns", "events", "tool_calls", "timings"):
        assert {r[0] for r in store.db.execute(f"select call_id from {table}")} == {"new"}, table


def test_with_retention_zero_nothing_of_a_call_is_kept_once_it_ends(tmp_path):
    db = tmp_path / "calls.db"
    c = TestClient(app(standin_engines, default_agent(None), Store(db), Settings(mask=True, retention_days=0)))
    typed_call(c, ["Where is my order? It's 4471."])
    deadline = time.time() + 5
    while time.time() < deadline and c.get("/api/calls").json():
        time.sleep(0.05)
    assert c.get("/api/calls").json() == []
    for table in ("calls", "turns", "events", "tool_calls", "timings"):
        assert sqlite3.connect(db).execute(f"select count(*) from {table}").fetchone()[0] == 0, table


def test_serve_deletes_old_calls_when_it_starts_and_as_calls_come_in(tmp_path):
    db = tmp_path / "calls.db"
    store = Store(db)
    store.start_call("old", {"vad": "energy"})
    store._run("update calls set started = ? where id = ?", (time.time() - 10 * 86400, "old"))
    store.db.close()
    args = cli.parser().parse_args(["serve", "--engines", "standin", "--db", str(db), "--retention-days", "7"])
    api, _ = cli.build(args)
    assert TestClient(api).get("/api/calls").json() == []


# ---- the line at the start of the call ------------------------------------------------------------------------------
def test_the_consent_line_follows_the_ai_disclosure_and_says_what_is_kept(tmp_path):
    line = consent_line(masked=True, retention_days=30)
    assert line == "This call is transcribed and kept for 30 days, with names and numbers masked."
    c = TestClient(app(standin_engines, default_agent(None), Store(tmp_path / "c.db"), Settings(consent_line=line)))
    with c.websocket_connect("/ws") as ws:
        said = []
        for _ in range(200):
            msg = ws.receive()
            if msg.get("bytes"):
                continue
            m = json.loads(msg["text"])
            if m["type"] == "sentence":
                said.append(m["text"])
                if m["text"] == "How can I help?":
                    break
        ws.send_text(json.dumps({"type": "hangup"}))
    assert said.index("I'm an AI assistant, and you can ask for a person at any time.") < said.index(line)


def test_a_caller_who_cuts_in_before_the_consent_line_hears_it_next(tmp_path):
    line = consent_line(masked=True, retention_days=None)
    c = TestClient(app(standin_engines, default_agent(None), Store(tmp_path / "c.db"), Settings(consent_line=line)))
    seen = typed_call(c, ["Where is my order? It's 4471."])  # typed at once: the greeting is cut short
    turn1 = [m["text"] for m in seen if m["type"] == "sentence" and m.get("turn") == 1]
    assert turn1[:2] == ["So you know, I'm an AI assistant, not a person.", line]


def test_consent_lines_say_what_the_desk_does():
    assert consent_line(True, None) == "This call is transcribed and kept, with names and numbers masked."
    assert consent_line(False, 1) == "This call is transcribed and kept for 1 day."
    assert consent_line(True, 0) == "This call is transcribed, and the transcript is deleted when the call ends."
    assert consent_line(True, None, public=True) == "This call is transcribed for your page only, and nothing is kept once it ends."
