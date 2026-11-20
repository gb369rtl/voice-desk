"""What a call leaves behind: calls, turns, timings and tool calls, in SQLite."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = """
create table if not exists calls (
  id text primary key, started real not null, ended real, how_it_ended text, engines text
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
  call_id text not null, t_ms real not null, kind text not null, detail text
);
"""


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    def _run(self, sql: str, args: tuple = ()) -> None:
        with self.lock:
            self.db.execute(sql, args)
            self.db.commit()

    def start_call(self, call_id: str, engines: dict[str, str]) -> None:
        self._run("insert into calls (id, started, engines) values (?, ?, ?)", (call_id, time.time(), json.dumps(engines)))

    def end_call(self, call_id: str, how: str) -> None:
        self._run("update calls set ended = ?, how_it_ended = ? where id = ?", (time.time(), how, call_id))

    def turn(self, call_id: str, turn: int, **fields: Any) -> None:
        self._run("insert or ignore into turns (call_id, turn) values (?, ?)", (call_id, turn))
        for key, value in fields.items():
            self._run(f"update turns set {key} = ? where call_id = ? and turn = ?",  # keys come from code, never from input
                      (json.dumps(value) if isinstance(value, (dict, list)) else value, call_id, turn))

    def timing(self, call_id: str, turn: int, stage: str, ms: float) -> None:
        self._run("insert into timings values (?, ?, ?, ?)", (call_id, turn, stage, round(ms, 1)))

    def tool_call(self, call_id: str, turn: int, tool: str, arguments: dict, result: Any, ms: float, status: str) -> None:
        self._run("insert into tool_calls values (?, ?, ?, ?, ?, ?, ?)",
                  (call_id, turn, tool, json.dumps(arguments), json.dumps(result, default=str), round(ms, 1), status))

    def event(self, call_id: str, t_ms: float, kind: str, detail: Any = None) -> None:
        self._run("insert into events values (?, ?, ?, ?)", (call_id, round(t_ms, 1), kind, json.dumps(detail, default=str)))

    # ---- reading ----
    def calls(self) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(r) for r in self.db.execute("select * from calls order by started desc")]

    def call(self, call_id: str) -> dict[str, Any]:
        with self.lock:
            head = self.db.execute("select * from calls where id = ?", (call_id,)).fetchone()
            if head is None:
                raise KeyError(call_id)
            q = lambda sql: [dict(r) for r in self.db.execute(sql, (call_id,))]  # noqa: E731
            return {"call": dict(head), "turns": q("select * from turns where call_id = ? order by turn"),
                    "timings": q("select * from timings where call_id = ? order by turn"),
                    "tool_calls": q("select * from tool_calls where call_id = ? order by turn"),
                    "events": q("select * from events where call_id = ? order by t_ms")}
