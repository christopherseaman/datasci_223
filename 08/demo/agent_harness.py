"""Authoritative offline harness for week 08 demos.

The release is deterministic, versioned, and large enough to expose clinic and
policy differences. The model proposes; the harness assembles context,
validates permissions, dispatches tools, records traces, and stops.
"""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
import re
from typing import Any, Callable


POLICIES = {
    "P-2": {"text": "South Clinic review threshold is warmer than -18 C or a missing logger.", "max_temperature": -18, "logger_required": True},
    "P-3": {"text": "North Lab review threshold is warmer than -20 C or a missing logger.", "max_temperature": -20, "logger_required": True},
    "P-4": {"text": "West Clinic release requires a present logger and temperature at or below -21 C.", "max_temperature": -21, "logger_required": True},
}


def _make_release() -> dict[str, dict[str, Any]]:
    records = {}
    for number in range(1, 121):
        shipment_id = f"S-{number:03d}"
        clinic = ("North Lab", "South Clinic", "West Clinic")[(number - 1) % 3]
        policy = {"North Lab": "P-3", "South Clinic": "P-2", "West Clinic": "P-4"}[clinic]
        temperature = -23.5 + ((number * 5) % 9)
        logger = "missing" if number % 17 == 0 else "present"
        records[shipment_id] = {
            "site": clinic,
            "temperature": temperature,
            "logger": logger,
            "policy": policy,
            "ticket": f"T-{number:04d}",
        }
    records["S-104"].update(site="North Lab", temperature=-16, logger="missing", policy="P-3")
    records["S-105"].update(site="North Lab", temperature=-23, logger="present", policy="P-3")
    records["S-106"].update(site="South Clinic", temperature=-19, logger="present", policy="P-2")
    return records


SHIPMENTS = _make_release()


@dataclass
class Event:
    kind: str
    payload: dict[str, Any]


class Harness:
    """Run a proposal model with read-only tools and an observable boundary."""

    def __init__(self, model: Callable[[list[dict[str, Any]]], dict[str, Any]], max_turns: int = 4):
        self.model, self.max_turns = model, max_turns
        self.events: list[Event] = []
        self.tools = {"lookup_shipment": self.lookup_shipment, "read_policy": self.read_policy}

    def context(self, question: str, history: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": "Review laboratory shipments. Cite shipment and policy IDs. Abstain when evidence is missing."},
            {"role": "user", "content": question},
            {"role": "system", "content": f"Tools: lookup_shipment(shipment_id), read_policy(policy_id). Permissions: read-only. Max turns: {self.max_turns}."},
            *(history or []),
        ]

    def lookup_shipment(self, shipment_id: str) -> dict[str, Any]:
        return shipment_result(shipment_id)

    def read_policy(self, policy_id: str) -> dict[str, Any]:
        return policy_result(policy_id)

    def run(self, question: str) -> dict[str, Any]:
        self.events = []
        history: list[dict[str, Any]] = []
        for turn in range(self.max_turns):
            messages = self.context(question, history)
            self.events.append(Event("model_input", {"turn": turn + 1, "messages": messages}))
            proposal = deepcopy(self.model(deepcopy(messages)))
            if not isinstance(proposal, dict):
                self.events.append(Event("tool_rejected", {"reason": "malformed proposal", "proposal": proposal}))
                self.events.append(Event("stop", {"reason": "malformed_proposal", "turn": turn + 1}))
                return {"answer": "review required", "trace": self.events}
            self.events.append(Event("model_proposal", {"turn": turn + 1, "proposal": proposal}))
            action = proposal.get("action")
            if action == "finish":
                answer = proposal.get("answer")
                if not isinstance(answer, str) or not answer.strip():
                    self.events.append(Event("stop", {"reason": "malformed_answer", "turn": turn + 1}))
                    return {"answer": "review required", "trace": self.events}
                self.events.append(Event("stop", {"reason": "model_finished", "turn": turn + 1}))
                return {"answer": answer, "trace": self.events}
            if action != "tool":
                self.events.append(Event("tool_rejected", {"reason": "unknown action", "action": action}))
                self.events.append(Event("stop", {"reason": "unknown_action", "turn": turn + 1}))
                return {"answer": "review required", "trace": self.events}
            tool = proposal.get("tool")
            if not isinstance(tool, str) or tool not in self.tools:
                self.events.append(Event("tool_rejected", {"reason": "permission denied", "tool": tool}))
                self.events.append(Event("stop", {"reason": "permission_denied", "turn": turn + 1}))
                return {"answer": "review required", "trace": self.events}
            args = proposal.get("args", {})
            id_field = "shipment_id" if tool == "lookup_shipment" else "policy_id"
            if (not isinstance(args, dict) or set(args) != {id_field}
                    or not isinstance(args[id_field], str) or not args[id_field].strip()):
                self.events.append(Event("tool_rejected", {"reason": "invalid arguments", "tool": tool, "args": args}))
                self.events.append(Event("stop", {"reason": "invalid_arguments", "turn": turn + 1}))
                return {"answer": "review required", "trace": self.events}
            result = self.tools[tool](**args)
            if tool == "read_policy":
                shipment_results = [item["content"] for item in history
                                    if item["role"] == "tool" and item["name"] == "lookup_shipment"]
                if (shipment_results and isinstance(shipment_results[-1], dict)
                        and isinstance(result, dict) and "error" not in result
                        and result.get("policy_id") != shipment_results[-1].get("policy")):
                    self.events.append(Event("tool_rejected", {"reason": "policy mismatch", "expected": shipment_results[-1].get("policy"), "received": result.get("policy_id")}))
                    self.events.append(Event("stop", {"reason": "policy_mismatch", "turn": turn + 1}))
                    return {"answer": "review required", "trace": self.events}
            self.events.append(Event("tool_result", {"tool": tool, "args": args, "result": result}))
            history += [{"role": "assistant", "content": proposal},
                        {"role": "tool", "name": tool, "content": result}]
        self.events.append(Event("stop", {"reason": "turn_limit", "turn": self.max_turns}))
        return {"answer": "review required", "trace": self.events}


def review_flag(row: dict, policy: dict) -> bool | None:
    """Apply the rule only when both sources contain usable evidence."""
    temperature, limit = row.get("temperature"), policy.get("max_temperature")
    if any(type(value) not in (int, float) or not isfinite(value) for value in (temperature, limit)):
        return None
    logger = row.get("logger")
    required = policy.get("logger_required")
    if logger not in ("present", "missing") or not isinstance(required, bool):
        return None
    return temperature > limit or (required and logger == "missing")


def evaluate_shipment(shipment_id: str, policies: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    row = shipment_result(shipment_id)
    if "error" in row:
        return {"shipment_id": shipment_id, "policy_id": None, "needs_review": None, "reason": f"{row['error']}; review required"}
    policy = policy_result(row.get("policy"), policies)
    if "error" in policy:
        return {"shipment_id": shipment_id, "policy_id": row.get("policy"), "needs_review": None, "reason": f"{policy['error']}; review required"}
    needs_review = review_flag(row, policy)
    if needs_review is None:
        return {"shipment_id": shipment_id, "policy_id": row.get("policy"), "needs_review": None, "reason": "malformed evidence; review required"}
    return {"shipment_id": shipment_id, "policy_id": row["policy"], "needs_review": needs_review, "reason": policy["text"]}


def fixed_review(shipment_id: str) -> dict[str, Any]:
    return evaluate_shipment(shipment_id)


def shipment_result(shipment_id: str) -> dict[str, Any]:
    if shipment_id not in SHIPMENTS:
        return {"error": "unknown shipment", "shipment_id": shipment_id}
    row = SHIPMENTS[shipment_id]
    if not isinstance(row, dict) or row.get("shipment_id", shipment_id) != shipment_id:
        return {"error": "malformed shipment", "shipment_id": shipment_id}
    return {"shipment_id": shipment_id, **row}


def policy_result(policy_id: Any, policies: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    policies = POLICIES if policies is None else policies
    if not isinstance(policy_id, str) or not policy_id.strip():
        return {"error": "invalid policy ID", "policy_id": policy_id}
    if policy_id not in policies:
        return {"error": "unknown policy", "policy_id": policy_id}
    policy = policies[policy_id]
    if (not isinstance(policy, dict) or not isinstance(policy.get("text"), str)
            or not policy["text"].strip()):
        return {"error": "malformed policy", "policy_id": policy_id}
    if policy.get("policy_id", policy_id) != policy_id:
        return {"error": "policy mismatch", "policy_id": policy_id}
    return {"policy_id": policy_id, **policy}


def adaptive_model(messages: list[dict[str, Any]]) -> dict[str, Any]:
    user_turns = [message.get("content", "") for message in messages if message.get("role") == "user" and isinstance(message.get("content"), str)]
    match = re.search(r"\bS-\d{3}\b", " ".join(user_turns))
    if not match:
        return {"action": "finish", "answer": "review required: no shipment ID supplied."}
    shipment_id = match.group(0)
    evidence = {m["name"]: m["content"] for m in messages if m["role"] == "tool"}
    if "lookup_shipment" not in evidence:
        return {"action": "tool", "tool": "lookup_shipment", "args": {"shipment_id": shipment_id}}
    row = evidence["lookup_shipment"]
    if not isinstance(row, dict) or "error" in row or row.get("shipment_id") != shipment_id:
        return {"action": "finish", "answer": f"{shipment_id} review required: missing evidence."}
    policy_id = row.get("policy")
    if not isinstance(policy_id, str) or not policy_id.strip():
        return {"action": "finish", "answer": f"{shipment_id} review required: missing policy ID."}
    if "read_policy" not in evidence:
        return {"action": "tool", "tool": "read_policy", "args": {"policy_id": policy_id}}
    policy = evidence["read_policy"]
    if not isinstance(policy, dict) or "error" in policy or policy.get("policy_id") != policy_id:
        return {"action": "finish", "answer": f"{shipment_id} review required: missing evidence."}
    flag = review_flag(row, policy)
    if flag is None:
        return {"action": "finish", "answer": f"{shipment_id} review required: malformed evidence."}
    status = "needs review" if flag else "release"
    return {"action": "finish", "answer": f"{shipment_id}: {status}; evidence cites policy {policy_id}."}


def clinic_summary() -> list[dict[str, Any]]:
    output = []
    for site in sorted({row["site"] for row in SHIPMENTS.values()}):
        rows = [row for row in SHIPMENTS.values() if row["site"] == site]
        ids = [shipment_id for shipment_id, row in SHIPMENTS.items() if row["site"] == site]
        output.append({"site": site, "tickets": len(rows), "missing_loggers": sum(row["logger"] == "missing" for row in rows), "review": sum(fixed_review(shipment_id)["needs_review"] for shipment_id in ids)})
    return output


if __name__ == "__main__":
    print(len(SHIPMENTS), clinic_summary())
