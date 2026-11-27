"""The call log: stored calls listed, and one call read back as a transcript with timings, barge-ins and read-backs."""

from __future__ import annotations

import asyncio
import json
import sqlite3

from fastapi.testclient import TestClient

from voice_desk.harness import Step, TestCall, policy_agent, run_call, scripted_engines
from voice_desk.history import transcript
from voice_desk.server import app, default_agent, standin_engines
from voice_desk.store import Store


def test_a_call_with_a_correction_a_backchannel_and_a_cut_in_reads_back_as_it_happened(tmp_path):
    store = Store(tmp_path / "calls.db")
    call = TestCall("history", [Step("say", "Where is order 4471?"), Step("backchannel", "uh-huh", after_ms=600),
                                Step("interrupt", "Thanks, that's all.", after_ms=2500)], order="4472")
    r = asyncio.run(run_call(call, policy_agent(), scripted_engines(), store=store))
    assert r["completed"]

    c = TestClient(app(standin_engines, default_agent(None), store))
    listed = c.get("/api/calls")
    assert listed.headers["X-Total-Count"] == "1"
    row = listed.json()[0]
    assert row["source"] == "test call" and row["agent"] == "rule-based stand-in" and row["standin"]
    assert row["turns"] >= 4 and row["barge_ins"] == 2 and row["stopped"] == 1 and row["read_back"] == 2

    t = c.get(f"/api/calls/{row['id']}/transcript").json()
    rows = t["rows"]
    assert rows[0]["who"] == "agent" and rows[0]["text"].startswith("Hi, you're through")
    said = [(x["who"], x["text"]) for x in rows]
    assert ("caller", "Where is order 4471?") in said
    outcomes = [(x["who"], rb["outcome"], rb["shown"]) for x in rows for rb in x["readback"]]
    assert ("agent", "read back", "4471") in outcomes and ("caller", "corrected", "4471") in outcomes
    assert ("agent", "read back", "4472") in outcomes and ("caller", "confirmed", "4472") in outcomes
    answer = next(x for x in rows if x["who"] == "agent" and any(tool["status"] == "ok" for tool in x["tools"]))
    assert [b["outcome"] for b in answer["barge_ins"]] == ["resumed", "stopped"]
    assert answer["barge_ins"][0]["words"] == "uh-huh" and answer["barge_ins"][1]["pause_ms"] > 0
    assert answer["interrupted"] and answer["text"].startswith(answer["heard"]) and len(answer["heard"]) < len(answer["text"])
    assert answer["timings"]["end_of_speech_to_first_audio_heard"] > 0 and answer["timings"]["llm_first_text"] >= 0
    s = t["summary"]
    assert s["barge_ins"] == {"paused": 2, "stopped": 1, "resumed": 1, "pause_median_ms": s["barge_ins"]["pause_median_ms"]}
    assert s["read_backs"]["read back"] == 2 and s["read_backs"]["confirmed"] == 1 and s["read_backs"]["corrected"] == 1
    assert t["call"]["how_it_ended"] == "caller hung up" and t["call"]["duration_s"] > 0
    assert c.get("/api/calls/nope/transcript").status_code == 404


def test_the_call_list_pages_and_counts(tmp_path):
    store = Store(tmp_path / "calls.db")
    for i in range(3):
        store.start_call(f"c{i}", {"vad": "silero", "asr": "faster-whisper:base.en", "tts": "piper:x", "turn": "t"}, "anthropic:claude-haiku-5-5")
    c = TestClient(app(standin_engines, default_agent(None), store))
    first = c.get("/api/calls?limit=2")
    assert first.headers["X-Total-Count"] == "3" and [x["id"] for x in first.json()] == ["c2", "c1"]
    rest = c.get("/api/calls?limit=2&offset=2").json()
    assert [x["id"] for x in rest] == ["c0"] and rest[0]["source"] == "console" and not rest[0]["standin"]
    assert rest[0]["agent"] == "anthropic:claude-haiku-5-5" and rest[0]["how_it_ended"] is None
    assert c.get("/api/calls?limit=0").status_code == 422


OLD_SCHEMA = """
create table calls (id text primary key, started real not null, ended real, how_it_ended text, engines text);
create table turns (call_id text not null, turn integer not null, caller_text text, agent_text text, heard_text text,
  interrupted integer not null default 0, readback text, primary key (call_id, turn));
create table timings (call_id text not null, turn integer not null, stage text not null, ms real not null);
create table tool_calls (call_id text not null, turn integer not null, tool text not null, arguments text, result text, ms real, status text);
create table events (call_id text not null, t_ms real not null, kind text not null, detail text);
"""


def test_a_database_from_before_the_call_log_is_upgraded_and_read(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.executescript(OLD_SCHEMA)
    cid = "order-status-abc123"
    db.execute("insert into calls values (?, 1000.0, 1030.0, 'caller hung up', ?)", (cid, json.dumps({"vad": "silero", "asr": "faster-whisper:base.en"})))
    read_back = {"value": "4471", "outcome": "read back", "line": "Just to check, that's order four four seven one. Is that right?"}
    confirmed = {"value": "4471", "outcome": "confirmed"}
    for turn, caller, agent, rb in [(1, "Where is my order? It's 4471.", read_back["line"], read_back),
                                    (2, "Yes, that's right.", "Let me check that order. It was delivered.", confirmed),
                                    (3, "Thanks, bye.", "Thanks for calling. Goodbye.", confirmed)]:  # the old code repeated the last entry
        db.execute("insert into turns (call_id, turn, caller_text, agent_text, readback) values (?, ?, ?, ?, ?)", (cid, turn, caller, agent, json.dumps(rb)))
    db.execute("update turns set interrupted = 1, heard_text = 'Let me check that order.' where turn = 2")
    events = [(5000, "caller_turn", {"text": "Where is my order? It's 4471.", "confidence": 0.9}),
              (9000, "caller_turn", {"text": "Yes, that's right.", "confidence": 0.9}), (10000, "barge_in_pause", {"ms": 190.0}),
              (10300, "barge_in_stopped", {"why": "Thanks", "heard": "Let me check that order."}),
              (12000, "caller_turn", {"text": "Thanks, bye.", "confidence": 0.9})]
    db.executemany("insert into events values (?, ?, ?, ?)", [(cid, t, k, json.dumps(d)) for t, k, d in events])
    db.execute("insert into timings values (?, 2, 'end_of_speech_to_first_audio_heard', 1200.0)", (cid,))
    db.commit()
    db.close()

    store = Store(path)
    assert {r[1] for r in store.db.execute("pragma table_info(events)")} >= {"turn"}
    t = transcript(store, cid)
    assert t["call"]["source"] == "test call" and not t["call"]["standin"]
    assert t["call"]["agent"] == "rule-based stand-in"  # not stored then, but the test calls have only ever used it
    assert [x["label"] for x in t["call"]["engine_labels"]] == ["Silero VAD", "faster-whisper base.en"]
    by_turn = {(r["who"], r["turn"]): r for r in t["rows"]}
    assert [rb["outcome"] for rb in by_turn["agent", 1]["readback"]] == ["read back"]
    assert [rb["outcome"] for rb in by_turn["caller", 2]["readback"]] == ["confirmed"]
    assert by_turn["caller", 3]["readback"] == []  # the repeated entry is not shown twice
    assert [b["outcome"] for b in by_turn["agent", 2]["barge_ins"]] == ["stopped"] and by_turn["agent", 1]["barge_ins"] == []
    assert by_turn["agent", 2]["heard"] == "Let me check that order." and by_turn["agent", 0]["text"].startswith("Hi,")
    assert t["summary"]["first_audio_ms"]["median"] == 1200.0
    store.start_call("new-call", {"vad": "energy"}, "scripted:desk-policy", "console")  # the upgraded database takes new rows
    assert store.calls()[0]["id"] == "new-call"
