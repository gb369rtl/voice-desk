"""The regression gate: the test calls' failure counts against thresholds, as a CLI step that fails CI.

Builders report tests that pass on hand-made payloads and fail on real lines, and ask for testing a coding agent can
run itself (docs/market-gaps.md). The gate checks what the simulated caller measured at its ear, and the claim check.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voice_desk import cli, gate

ROOT = Path(__file__).resolve().parents[1]
RECORDED = ROOT / "results" / "2026-11-27-server" / "calls-standin-silence-text-400ms.json"


def run(**summary) -> dict:
    base = {"calls": 20, "false_stops": 0, "false_pauses": 0, "false_cutoffs": 0, "missed_barge_ins": 0, "wrong_numbers_acted_on": 0,
            "completed": 20, "claims_blocked": 0, "ttfa_ms": {"p95": 1000.0}}
    calls = [{"call": "echo-on-the-line", "false_stops": summary.pop("echo_stops", 0)}, {"call": "order-status", "false_stops": 0}]
    return {"summary": {**base, **summary}, "calls": calls}


def test_a_clean_run_passes_every_check():
    checks = gate.evaluate(gate.counts(run()), gate.thresholds())
    assert all(c.passed for c in checks), [c.line() for c in checks if not c.passed]
    assert {c.name for c in checks} >= {"false_stops", "echo_false_stops", "false_cutoffs", "claims_blocked", "claim_check_missed"}


@pytest.mark.parametrize("summary, failing", [
    ({"false_stops": 1, "echo_stops": 1}, {"false_stops", "echo_false_stops"}),
    ({"false_cutoffs": 1}, {"false_cutoffs"}),
    ({"claims_blocked": 2}, {"claims_blocked"}),
    ({"wrong_numbers_acted_on": 1}, {"wrong_numbers_acted_on"}),
    ({"completed": 17}, {"completed"}),
    ({"false_pauses": 3}, {"false_pauses"}),
])
def test_a_regression_fails_the_check_it_breaks_and_no_other(summary, failing):
    checks = gate.evaluate(gate.counts(run(**summary)), gate.thresholds())
    assert {c.name for c in checks if not c.passed} == failing


def test_timing_is_checked_only_when_asked(tmp_path):
    assert "ttfa_p95_ms" not in gate.thresholds()
    slow = gate.evaluate(gate.counts(run(ttfa_ms={"p95": 2400.0})), gate.thresholds(max_p95_ms=1500))
    assert [c.name for c in slow if not c.passed] == ["ttfa_p95_ms"]
    limits = tmp_path / "gate.yaml"
    limits.write_text("false_pauses: {max: 0}\ncompleted: {min: 20}\n")
    assert gate.thresholds(limits)["false_pauses"] == {"max": 0.0}
    limits.write_text("false_starts: {max: 0}\n")
    with pytest.raises(ValueError, match="no count called"):
        gate.thresholds(limits)


def test_the_claim_check_catches_every_example_and_nothing_true():
    c = gate.claim_check()
    assert c["claim_check_missed"] == 0 and c["claim_check_false"] == 0, (c["missed"], c["false"])


def test_junit_output_has_a_case_per_check_and_says_why_one_failed():
    xml = gate.junit(gate.evaluate(gate.counts(run(false_cutoffs=1)), gate.thresholds()))
    assert xml.count("<testcase ") == len(gate.DEFAULTS) and xml.count("<failure ") == 1 and 'name="false_cutoffs"' in xml


def test_the_cli_checks_a_recorded_run_and_exits_non_zero_on_a_failure(tmp_path, capsys):
    assert cli.main(["gate", "--results", str(RECORDED), "--junit", str(tmp_path / "gate.xml")]) == 0
    assert "checks passed" in capsys.readouterr().out and (tmp_path / "gate.xml").exists()
    bad = json.loads(RECORDED.read_text())
    bad["summary"]["false_stops"] = 2
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    assert cli.main(["gate", "--results", str(tmp_path / "bad.json")]) == 1
    assert "FAIL  false_stops" in capsys.readouterr().out


def test_the_cli_runs_the_calls_itself(tmp_path, capsys):
    code = cli.main(["gate", "--only", "order-status,echo-on-the-line", "--out", str(tmp_path), "--db", str(tmp_path / "c.db"),
                     "--thresholds", str(_two_calls(tmp_path))])
    out = capsys.readouterr().out
    assert code == 0, out
    assert list(tmp_path.glob("calls-standin-*.json"))


def _two_calls(tmp_path: Path) -> Path:
    path = tmp_path / "two.yaml"
    path.write_text("completed: {min: 2}\n")
    return path
