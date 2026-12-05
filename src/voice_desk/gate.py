"""A regression gate for a voice agent: the test calls' failure counts against thresholds, as a CLI or a CI step.

    voice-desk gate                                     run the twenty test calls on the stand-ins, then check them
    voice-desk gate --results results/calls-...json     check a run already made (any engines, any model)
    voice-desk gate --thresholds gate.yaml --junit gate.xml

Voice-agent test suites pass on hand-made payloads and fail on real lines ("Tests passed, production failed", Goracke,
2026-11), and text-only tests miss what happens at the caller's ear. These counts are taken where the caller is, by the
simulated caller and phone of harness.py, and a run fails the gate when one passes its threshold:

| Count | Default | What it is |
|---|---|---|
| false_stops | at most 0 | stops no interruption caused: after a cough or an "uh-huh", or on the agent's own echo |
| echo_false_stops | at most 0 | the same, on the calls with the agent's echo in the microphone |
| false_pauses | at most 2 | pauses that were not interruptions (each resumed, but playback stuttered) |
| false_cutoffs | at most 0 | the caller's turn ended while they were still speaking |
| missed_barge_ins | at most 0 | the caller talked over the agent and it did not stop |
| wrong_numbers_acted_on | at most 0 | a misheard number looked up as if the caller had said it |
| claims_blocked | at most 0 | sentences replaced by the claim check: none of the test calls' answers claims an action, so any is the check firing on a true sentence, or the agent claiming what no tool did |
| completed | at least one fewer than the calls run (19 of 20) | calls that got the right answer, or a hand-off when one was asked for |
| claim_check_missed | at most 0 | sentences of claims.EXAMPLES that claim an action and were not caught |
| claim_check_false | at most 0 | sentences of claims.EXAMPLES that claim nothing and were caught |

Timing is off by default, since it depends on the machine: `--max-p95-ms 1500` adds end of speech to first audio at the
95th percentile. A thresholds file (YAML or JSON) sets any of them: `{false_pauses: {max: 0}, completed: {min: 20}}`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape, quoteattr

import yaml

from . import claims

DEFAULTS: dict[str, dict[str, float]] = {
    "false_stops": {"max": 0}, "echo_false_stops": {"max": 0}, "false_pauses": {"max": 2}, "false_cutoffs": {"max": 0},
    "missed_barge_ins": {"max": 0}, "wrong_numbers_acted_on": {"max": 0}, "claims_blocked": {"max": 0},
    "completed": {"min": 19}, "claim_check_missed": {"max": 0}, "claim_check_false": {"max": 0},
}
ABOUT = {
    "false_stops": "stops no interruption caused, the agent's own echo included",
    "echo_false_stops": "stops on the calls with the agent's echo in the microphone",
    "false_pauses": "pauses that were not interruptions",
    "false_cutoffs": "caller turns ended while they were still speaking",
    "missed_barge_ins": "interruptions the agent did not stop for",
    "wrong_numbers_acted_on": "misheard numbers looked up",
    "claims_blocked": "sentences the claim check replaced on calls that claim nothing",
    "completed": "calls completed",
    "claim_check_missed": "claims the check did not catch",
    "claim_check_false": "true sentences the check caught",
    "ttfa_p95_ms": "end of speech to first audio, 95th percentile (ms)",
}


@dataclass
class Check:
    name: str
    value: float | None
    limit: dict[str, float]

    @property
    def passed(self) -> bool:
        if self.value is None:
            return False
        if "max" in self.limit and self.value > self.limit["max"]:
            return False
        return not ("min" in self.limit and self.value < self.limit["min"])

    def line(self) -> str:
        bound = " and ".join(f"{'at most' if k == 'max' else 'at least'} {v:g}" for k, v in self.limit.items())
        shown = "not measured" if self.value is None else f"{self.value:g}"
        return f"{'pass' if self.passed else 'FAIL'}  {self.name:24s} {shown:>10s}   ({bound}: {ABOUT.get(self.name, '')})"


def claim_check() -> dict[str, Any]:
    """claims.EXAMPLES through the claim check: claims it missed, and true sentences it caught."""
    missed = [s for s, kind in claims.EXAMPLES["claims"] if claims.find(s) != kind]
    false = [s for s in claims.EXAMPLES["not_claims"] if claims.find(s) is not None]
    return {"claim_check_missed": len(missed), "claim_check_false": len(false), "missed": missed, "false": false}


def counts(run: dict[str, Any], calls_file: str | Path | None = None) -> dict[str, float | None]:
    """The numbers the gate checks, from a run's results (voice-desk measure's JSON) and the claim check."""
    from .harness import load_calls

    s = run["summary"]
    echo_calls = {c.name for c in load_calls(calls_file or Path(__file__).with_name("calls.yaml")) if c.echo_gain}
    out: dict[str, float | None] = {k: s.get(k) for k in ("false_stops", "false_pauses", "false_cutoffs", "missed_barge_ins",
                                                           "wrong_numbers_acted_on", "completed")}
    out["claims_blocked"] = s.get("claims_blocked", sum(c.get("claims_blocked", 0) for c in run["calls"]))
    out["echo_false_stops"] = sum(c["false_stops"] for c in run["calls"] if c["call"] in echo_calls)
    out["ttfa_p95_ms"] = (s.get("ttfa_ms") or {}).get("p95")
    out.update({k: v for k, v in claim_check().items() if k.startswith("claim_check")})
    return out


def thresholds(path: str | Path | None = None, max_p95_ms: float | None = None, calls: int = 20) -> dict[str, dict[str, float]]:
    """The limits: DEFAULTS, a file's changes to them, and the timing limit when asked for. `completed` defaults to one
    fewer than the calls run, since a real model may miss one answer in twenty (RESULTS: 19 or 20 of 20)."""
    limits = {k: dict(v) for k, v in DEFAULTS.items()}
    limits["completed"] = {"min": max(calls - 1, 0)}
    if path:
        given = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for name, limit in given.items():
            if name not in ABOUT:
                raise ValueError(f"{path}: no count called {name!r}; the counts are {', '.join(ABOUT)}")
            if not isinstance(limit, dict) or not set(limit) <= {"max", "min"}:
                raise ValueError(f"{path}: {name} needs {{max: N}} and/or {{min: N}}")
            limits[name] = {k: float(v) for k, v in limit.items()}
    if max_p95_ms is not None:
        limits["ttfa_p95_ms"] = {"max": max_p95_ms}
    return limits


def evaluate(values: dict[str, float | None], limits: dict[str, dict[str, float]]) -> list[Check]:
    return [Check(name, values.get(name), limit) for name, limit in limits.items()]


def junit(checks: list[Check], name: str = "voice-desk gate") -> str:
    """The checks as JUnit XML, one test case each, which CI systems show as tests."""
    failures = sum(1 for c in checks if not c.passed)
    cases = []
    for c in checks:
        body = "" if c.passed else f"<failure message={quoteattr(c.line())}>{escape(c.line())}</failure>"
        cases.append(f'  <testcase classname="voice_desk.gate" name={quoteattr(c.name)}>{body}</testcase>')
    return (f'<?xml version="1.0" encoding="utf-8"?>\n<testsuite name={quoteattr(name)} tests="{len(checks)}" '
            f'failures="{failures}">\n' + "\n".join(cases) + "\n</testsuite>\n")


def report(checks: list[Check], source: str) -> str:
    passed = sum(1 for c in checks if c.passed)
    head = f"voice-desk gate: {source}\n"
    return head + "\n".join(c.line() for c in checks) + f"\n{passed} of {len(checks)} checks passed\n"


def load_results(path: str | Path) -> dict[str, Any]:
    run = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(run, dict) or "summary" not in run or "calls" not in run:
        raise ValueError(f"{path} is not a run of voice-desk measure (no summary and calls)")
    return run
