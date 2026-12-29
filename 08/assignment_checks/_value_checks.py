"""Check saved shipment evidence and decisions without importing a submission."""

from __future__ import annotations

import json
from pathlib import Path


TRACE_PATH = "output/trace.json"
CASES = {
    "S-104": (
        [
            ("lookup_shipment", {"shipment_id": "S-104"}, {
                "shipment_id": "S-104", "temperature_c": -16, "logger": "missing", "policy_id": "P-3",
            }),
            ("read_policy", {"policy_id": "P-3"}, {
                "policy_id": "P-3", "max_temperature_c": -20, "review_if_logger_missing": True,
            }),
        ],
        {"shipment_id": "S-104", "policy_id": "P-3", "decision": "review"},
    ),
    "S-999": (
        [("lookup_shipment", {"shipment_id": "S-999"}, {
            "shipment_id": "S-999", "error": "unknown shipment",
        })],
        {"shipment_id": "S-999", "policy_id": None, "decision": "insufficient_evidence"},
    ),
}
CHECK_NAMES = ("tool evidence", "visible model inputs", "decision and stop")


def evidence_problem(events, lookups):
    dispatch = [(kind, payload) for kind, payload in events
                if kind in ("model_proposal", "tool_result", "tool_rejected")]
    if [kind for kind, _ in dispatch] != ["model_proposal", "tool_result"] * len(lookups) + ["model_proposal"]:
        return "Record one proposal and result per required lookup, followed by the final proposal."
    for index, (tool, args, expected) in enumerate(lookups):
        proposal = dispatch[2 * index][1].get("proposal")
        result = dispatch[2 * index + 1][1]
        if proposal != {"action": "tool", "tool": tool, "args": args}:
            return f"The model should request {tool} with {args} on turn {index + 1}."
        if result.get("tool") != tool or result.get("args") != args:
            return f"The saved result for {tool} must name the same request and ID as its proposal."
        record = result.get("result")
        if not isinstance(record, dict) or any(record.get(key) != value for key, value in expected.items()):
            return f"The {tool} result must match the visible record for {next(iter(args.values()))}."
        if "error" not in expected and "error" in record:
            return f"The {tool} result for {next(iter(args.values()))} should be a successful lookup."
    return None


def context_problem(events, shipment_id, turns):
    history = []
    turn = 0
    for kind, payload in events:
        if kind == "model_input":
            turn += 1
            messages = payload.get("messages")
            if (payload.get("turn") != turn or not isinstance(messages, list)
                    or len(messages) != 3 + len(history)
                    or any(not isinstance(message, dict) for message in messages)):
                return f"Save the full message list for turn {turn}, including the earlier tool calls and results."
            system, request, tools = messages[:3]
            if (system.get("role") != "system"
                    or request != {"role": "user", "content": {"shipment_id": shipment_id}}
                    or tools.get("role") != "system" or messages[3:] != history):
                return f"Turn {turn} must keep the original request and the prior tool evidence in order."
        elif kind == "model_proposal" and payload["proposal"].get("action") == "tool":
            history.append({"role": "assistant", "content": payload["proposal"]})
        elif kind == "tool_result":
            history.append({"role": "tool", "name": payload.get("tool"), "content": payload.get("result")})
    if turn != turns:
        return f"Expected {turns} model inputs, including the input for the final decision."
    return None


def decision_problem(run, events, answer, turns):
    expected = ("model_proposal", {"turn": turns, "proposal": {"action": "finish", "answer": answer}})
    stopped = ("stop", {"reason": "model_finished", "turn": turns})
    if run.get("answer") != answer or events[-2:] != [expected, stopped]:
        return f"Finish on turn {turns} with {answer['decision']} and the evidence IDs required by the task."
    return None


def run_checks(submission_dir: Path) -> list[tuple[str, str | None]]:
    try:
        runs = json.loads((submission_dir / TRACE_PATH).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        runs = None
        problem = f"{TRACE_PATH} is missing. Run python3 assignment.py to save the trace."
    except (OSError, ValueError, RecursionError):
        runs = None
        problem = f"{TRACE_PATH} must be readable JSON. Run python3 assignment.py to save the trace."
    else:
        problem = None if isinstance(runs, dict) else f"{TRACE_PATH} must hold the two shipment runs."

    results = []
    for shipment_id, (lookups, answer) in CASES.items():
        run = runs.get(shipment_id) if isinstance(runs, dict) else None
        trace = run.get("trace") if isinstance(run, dict) else None
        if not isinstance(trace, list) or not all(
            isinstance(event, dict) and isinstance(event.get("kind"), str)
            and isinstance(event.get("payload"), dict)
            and (event["kind"] != "model_proposal" or isinstance(event["payload"].get("proposal"), dict))
            for event in trace
        ):
            details = [problem or f"Save the full {shipment_id} run with its trace events."] * len(CHECK_NAMES)
        else:
            events = [(event["kind"], event["payload"]) for event in trace]
            turns = len(lookups) + 1
            details = (
                evidence_problem(events, lookups),
                context_problem(events, shipment_id, turns),
                decision_problem(run, events, answer, turns),
            )
        results.extend((f"{shipment_id}: {name}", detail) for name, detail in zip(CHECK_NAMES, details))
    return results
