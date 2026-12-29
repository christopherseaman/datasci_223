import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import assignment
import harness


def observed(shipment_id):
    return harness.Harness(assignment.student_model).run(shipment_id)


def events(run, kind):
    return [event.payload for event in run["trace"] if event.kind == kind]


def check_decision(run, shipment_id, policy_id, decision):
    assert run["answer"] == {
        "shipment_id": shipment_id,
        "policy_id": policy_id,
        "decision": decision,
    }
    assert events(run, "stop") == [
        {"reason": "model_finished", "turn": len(events(run, "model_input"))}
    ]


def check_calls(run, shipment_id, policy_id=None):
    calls = events(run, "tool_result")
    expected = [("lookup_shipment", {"shipment_id": shipment_id})]
    if policy_id is not None:
        expected.append(("read_policy", {"policy_id": policy_id}))
    assert [(call["tool"], call["args"]) for call in calls] == expected
    inputs = events(run, "model_input")
    assert len(inputs) == len(calls) + 1
    for call, next_input in zip(calls, inputs[1:], strict=True):
        assert next_input["messages"][-1] == {
            "role": "tool", "name": call["tool"], "content": call["result"],
        }


@pytest.mark.parametrize(("shipment_id", "policy_id", "decision"), [
    ("S-104", "P-3", "review"),
    ("S-105", "P-3", "release"),
    ("S-106", "P-2", "release"),
])
def test_use_known_shipment_and_policy(shipment_id, policy_id, decision):
    run = observed(shipment_id)
    check_calls(run, shipment_id, policy_id)
    check_decision(run, shipment_id, policy_id, decision)


@pytest.mark.parametrize(("temperature", "limit", "logger", "required", "decision"), [
    (-21.25, -21.5, "present", True, "review"),
    (-21.5, -21.5, "present", True, "release"),
    (-30, -21.5, "missing", True, "review"),
    (-30, -21.5, "missing", False, "release"),
])
def test_renamed_evidence_controls_decision(monkeypatch, temperature, limit, logger, required, decision):
    # Keep values in an unrelated field and vary insertion order to expose string matching.
    monkeypatch.setattr(harness, "SHIPMENTS", {
        "crate-west-7": {"policy_id": "Cold/June", "logger": logger, "limit": 99,
                         "site": "Temporary dock", "temperature_c": temperature},
    })
    monkeypatch.setattr(harness, "POLICIES", {
        "Cold/June": {"review_if_logger_missing": required, "max_temperature_c": limit},
    })
    run = observed("crate-west-7")
    check_calls(run, "crate-west-7", "Cold/June")
    check_decision(run, "crate-west-7", "Cold/June", decision)


def test_unknown_shipment_abstains_without_policy_lookup():
    run = observed("S-999")
    check_calls(run, "S-999")
    assert events(run, "tool_result")[0]["result"]["error"] == "unknown shipment"
    check_decision(run, "S-999", None, "insufficient_evidence")


@pytest.mark.parametrize(("policy", "expected_call"), [
    ({}, "P-variable"),
    ({"P-variable": {"review_if_logger_missing": True}}, "P-variable"),
    ({"P-variable": {"max_temperature_c": True, "review_if_logger_missing": True}}, "P-variable"),
    (None, None),
])
def test_missing_or_invalid_policy_abstains(monkeypatch, policy, expected_call):
    shipment = {"temperature_c": -17.0, "logger": "present"}
    if policy is not None:
        shipment["policy_id"] = "P-variable"
        monkeypatch.setattr(harness, "POLICIES", policy)
    monkeypatch.setattr(harness, "SHIPMENTS", {"custom": shipment})
    run = observed("custom")
    check_calls(run, "custom", expected_call)
    check_decision(run, "custom", None, "insufficient_evidence")


def test_lookup_with_unrelated_shipment_abstains(monkeypatch):
    monkeypatch.setattr(harness, "SHIPMENTS", {
        "S-104": {"shipment_id": "S-105", "temperature_c": -23,
                  "logger": "present", "policy_id": "P-3"},
    })
    run = observed("S-104")
    check_calls(run, "S-104")
    check_decision(run, "S-104", None, "insufficient_evidence")


def test_lookup_with_unrelated_policy_abstains(monkeypatch):
    monkeypatch.setattr(harness, "POLICIES", {
        "P-2": {"policy_id": "P-3", "max_temperature_c": -18, "review_if_logger_missing": True},
    })
    run = observed("S-106")
    check_calls(run, "S-106", "P-2")
    check_decision(run, "S-106", None, "insufficient_evidence")


@pytest.mark.parametrize(("proposal", "reason"), [
    (None, "invalid_proposal"),
    ({"action": "finish", "answer": "release"}, "invalid_proposal"),
    ({"action": "finish", "answer": {}}, "invalid_proposal"),
    ({"action": "tool", "tool": "write_file", "args": {}}, "tool_rejected"),
    ({"action": "tool", "tool": "lookup_shipment", "args": {}}, "tool_rejected"),
    ({"action": "tool", "tool": "read_policy", "args": {"policy_id": ["P-3"]}}, "tool_rejected"),
])
def test_harness_rejects_invalid_proposal_without_dispatch(proposal, reason):
    run = harness.Harness(lambda _: proposal).run("S-104")
    assert not events(run, "tool_result")
    assert events(run, "stop") == [{"reason": reason, "turn": 1}]
    assert run["answer"]["decision"] == "insufficient_evidence"


def test_harness_stops_after_four_turns():
    call = {"action": "tool", "tool": "lookup_shipment", "args": {"shipment_id": "S-104"}}
    runner = harness.Harness(lambda _: call)
    for _ in range(2):
        run = runner.run("S-104")
        assert len(events(run, "tool_result")) == 4
        assert events(run, "stop") == [{"reason": "turn_limit", "turn": 4}]


def test_trace_keeps_each_proposal_when_model_reuses_a_dictionary():
    proposal = {}

    def model(messages):
        proposal.clear()
        if messages[-1]["role"] == "tool":
            proposal.update(action="finish", answer={
                "shipment_id": "S-999", "policy_id": None, "decision": "insufficient_evidence",
            })
        else:
            proposal.update(action="tool", tool="lookup_shipment", args={"shipment_id": "S-999"})
        return proposal

    run = harness.Harness(model).run("S-999")
    assert [event["proposal"]["action"] for event in events(run, "model_proposal")] == ["tool", "finish"]
    assert events(run, "model_input")[-1]["messages"][-2]["content"]["action"] == "tool"


def test_entry_point_and_submitted_trace_match_observed_runs(tmp_path):
    expected = {}
    for shipment_id in ("S-104", "S-999"):
        run = observed(shipment_id)
        expected[shipment_id] = {
            "answer": run["answer"],
            "trace": [asdict(event) for event in run["trace"]],
        }

    for name in ("assignment.py", "harness.py"):
        shutil.copy2(ROOT / name, tmp_path / name)
    subprocess.run([sys.executable, "assignment.py"], cwd=tmp_path, timeout=10, check=True)
    trace = Path("output/trace.json")
    assert json.loads((tmp_path / trace).read_text(encoding="utf-8")) == expected
    assert (ROOT / trace).is_file(), "Run python assignment.py and include output/trace.json."
    assert json.loads((ROOT / trace).read_text(encoding="utf-8")) == expected
