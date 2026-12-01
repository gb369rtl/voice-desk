"""What a call leaves behind: calls, turns, timings, tool calls and events, in SQLite.

Older databases are brought up to date when they are opened: columns added since are
created empty, and history.py fills in what it can for the calls stored before them.
"""

from __future__ import annotations

import json
import sqlite3
import statistics
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = """
create table if not exists calls (
  id text primary key, started real not null, ended real, how_it_ended text, engines text, agent text, source text
);
create table if not exists turns (
  call_id text not null, turn integer not null, caller_text text, agent_text text, heard_text text,
  interrupted integer not null default 0, readback text,
  primary key (call_id, turn)
);
create table if not exists timings (
  call_id text not null, turn integer not null, stage text not null, ms real not null
);
create table if not exists tool_calls (
  call_id text not null, turn integer not null, tool text not null, arguments text, result text, ms real, status text
);
create table if not exists events (
  call_id text not null, t_ms real not null, kind text not null, detail text, turn integer
);
create index if not exists timings_call on timings (call_id);
create index if not exists events_call on events (call_id);
"""

# The columns a call's text is in, and whether each holds JSON: masking (privacy.py) rewrites them when a call ends.
TEXT = {"turns": {"caller_text": False, "agent_text": False, "heard_text": False, "readback": True},
        "tool_calls": {"arguments": True, "result": True}, "events": {"detail": True}}
CHILDREN = ("turns", "timings", "tool_calls", "events")

# Columns added after the first release; a database made before them gets them, empty.
ADDED = {"calls": {"agent": "text", "source": "text"}, "events": {"turn": "integer"}}


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        for table, columns in ADDED.items():  # before the schema script, whose indexes may name the new columns
            have = {r[1] for r in self.db.execute(f"pragma table_info({table})")}
            for name, kind in columns.items():
                if have and name not in have:
                    self.db.execute(f"alter table {table} add column {name} {kind}")
        self.db.executescript(SCHEMA)
        self.db.commit()
        self.lock = threading.Lock()

    def _run(self, sql: str, args: tuple = ()) -> None:
        with self.lock:
            self.db.execute(sql, args)
            self.db.commit()

    def start_call(self, call_id: str, engines: dict[str, str], agent: str | None = None, source: str | None = None) -> None:
        self._run("insert into calls (id, started, engines, agent, source) values (?, ?, ?, ?, ?)",
                  (call_id, time.time(), json.dumps(engines), agent, source))

    def end_call(self, call_id: str, how: str) -> None:
        self._run("update calls set ended = ?, how_it_ended = ? where id = ?", (time.time(), how, call_id))

    def turn(self, call_id: str, turn: int, **fields: Any) -> None:
        self._run("insert or ignore into turns (call_id, turn) values (?, ?)", (call_id, turn))
        for key, value in fields.items():
            self._run(f"update turns set {key} = ? where call_id = ? and turn = ?",  # keys come from code, never from input
                      (json.dumps(value) if isinstance(value, (dict, list)) else value, call_id, turn))

    def timing(self, call_id: str, turn: int, stage: str, ms: float) -> None:
        self._run("insert into timings (call_id, turn, stage, ms) values (?, ?, ?, ?)", (call_id, turn, stage, round(ms, 1)))

    def tool_call(self, call_id: str, turn: int, tool: str, arguments: dict, result: Any, ms: float, status: str) -> None:
        self._run("insert into tool_calls (call_id, turn, tool, arguments, result, ms, status) values (?, ?, ?, ?, ?, ?, ?)",
                  (call_id, turn, tool, json.dumps(arguments), json.dumps(result, default=str), round(ms, 1), status))

    def event(self, call_id: str, t_ms: float, kind: str, detail: Any = None, turn: int | None = None) -> None:
        self._run("insert into events (call_id, t_ms, kind, detail, turn) values (?, ?, ?, ?, ?)",
                  (call_id, round(t_ms, 1), kind, json.dumps(detail, default=str), turn))

    def rewrite(self, call_id: str, fn) -> None:
        """Pass every piece of a call's text through fn (a string, or the value a JSON column holds) and store the result."""
        with self.lock:
            for table, columns in TEXT.items():
                names = list(columns)
                for row in self.db.execute(f"select rowid, {', '.join(names)} from {table} where call_id = ?", (call_id,)).fetchall():
                    values = []
                    for name in names:
                        v = row[name]
                        if v is None:
                            values.append(None)
                        elif columns[name]:
                            try:
                                values.append(json.dumps(fn(json.loads(v)), default=str))
                            except ValueError:
                                values.append(fn(v))
                        else:
                            values.append(fn(v))
                    self.db.execute(f"update {table} set {', '.join(f'{n} = ?' for n in names)} where rowid = ?",
                                    (*values, row["rowid"]))
            self.db.commit()

    def delete(self, call_id: str) -> None:
        """Every row of one call, in every table."""
        with self.lock:
            for table in CHILDREN:
                self.db.execute(f"delete from {table} where call_id = ?", (call_id,))
            self.db.execute("delete from calls where id = ?", (call_id,))
            self.db.commit()

    def purge(self, older_than_days: float) -> int:
        """Delete every call that started more than this many days ago; returns how many."""
        cutoff = time.time() - older_than_days * 86400
        with self.lock:
            ids = [r[0] for r in self.db.execute("select id from calls where started < ?", (cutoff,))]
            for call_id in ids:
                for table in CHILDREN:
                    self.db.execute(f"delete from {table} where call_id = ?", (call_id,))
                self.db.execute("delete from calls where id = ?", (call_id,))
            self.db.commit()
        return len(ids)

    # ---- reading ----
    def count(self) -> int:
        with self.lock:
            return int(self.db.execute("select count(*) from calls").fetchone()[0])

    def calls(self, limit: int | None = None, offset: int = 0) -> list[dict[str, Any]]:
        """The stored calls, newest first, each with a few counts for the call list."""
        sql = """
            select c.*,
              (select count(*) from turns t where t.call_id = c.id and t.turn > 0) as turns,
              (select count(*) from turns t where t.call_id = c.id and t.interrupted = 1) as stopped,
              (select count(*) from events e where e.call_id = c.id and e.kind = 'barge_in_pause') as paused,
              (select count(*) from tool_calls k where k.call_id = c.id and k.status = 'read back') as read_back,
              (select count(*) from events e where e.call_id = c.id and e.kind = 'claim_blocked') as claims_blocked
            from calls c order by c.started desc"""
        with self.lock:
            if limit is None:
                rows = [dict(r) for r in self.db.execute(sql)]
            else:
                rows = [dict(r) for r in self.db.execute(sql + " limit ? offset ?", (limit, offset))]
            heard: dict[str, list[float]] = {}
            if rows:
                marks = ",".join("?" * len(rows))
                for r in self.db.execute(f"select call_id, ms from timings where stage = 'end_of_speech_to_first_audio_heard' "
                                         f"and call_id in ({marks})", [r["id"] for r in rows]):
                    heard.setdefault(r["call_id"], []).append(r["ms"])
        for r in rows:
            xs = heard.get(r["id"], [])
            r["first_audio_median_ms"] = round(statistics.median(xs), 1) if xs else None
        return rows

    def call(self, call_id: str) -> dict[str, Any]:
        """Everything stored for one call, as rows."""
        with self.lock:
            head = self.db.execute("select * from calls where id = ?", (call_id,)).fetchone()
            if head is None:
                raise KeyError(call_id)
            q = lambda sql: [dict(r) for r in self.db.execute(sql, (call_id,))]  # noqa: E731
            return {"call": dict(head), "turns": q("select * from turns where call_id = ? order by turn"),
                    "timings": q("select * from timings where call_id = ? order by turn, rowid"),
                    "tool_calls": q("select * from tool_calls where call_id = ? order by turn, rowid"),
                    "events": q("select * from events where call_id = ? order by t_ms, rowid")}
