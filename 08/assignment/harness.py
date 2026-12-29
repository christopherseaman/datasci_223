"""Offline shipment records, evidence tools, and the bounded runner."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

SHIPMENTS = {
    "S-104": {"site": "North Lab", "temperature_c": -16, "logger": "missing", "policy_id": "P-3"},
    "S-105": {"site": "North Lab", "temperature_c": -23, "logger": "present", "policy_id": "P-3"},
    "S-106": {"site": "South Clinic", "temperature_c": -19, "logger": "present", "policy_id": "P-2"},
}
POLICIES = {
    "P-2": {"max_temperature_c": -18, "review_if_logger_missing": True},
    "P-3": {"max_temperature_c": -20, "review_if_logger_missing": True},
}

TOOLS = {"lookup_shipment": "shipment_id", "read_policy": "policy_id"}


@dataclass
class Event:
    kind: str
    payload: dict[str, Any]


class Harness:
    def __init__(self, model: Callable, max_turns: int = 4):
        self.model = model
        self.max_turns = max_turns

    def context(self, shipment_id, history):
        return [
            {"role": "system", "content": "Review a shipment using returned evidence. Abstain if required evidence is missing."},
            {"role": "user", "content": {"shipment_id": shipment_id}},
            {"role": "system", "content": {"tools": TOOLS.copy(), "max_turns": self.max_turns}},
            *history,
        ]

    def lookup_shipment(self, shipment_id):
        if shipment_id not in SHIPMENTS:
            return {"shipment_id": shipment_id, "error": "unknown shipment"}
        return {"shipment_id": shipment_id, **SHIPMENTS[shipment_id]}

    def read_policy(self, policy_id):
        if policy_id not in POLICIES:
            return {"policy_id": policy_id, "error": "unknown policy"}
        return {"policy_id": policy_id, **POLICIES[policy_id]}

    def run(self, shipment_id):
        events = []
        history = []

        def stop(reason, turn, answer=None):
            events.append(Event("stop", {"reason": reason, "turn": turn}))
            if answer is None:
                answer = {"shipment_id": shipment_id, "policy_id": None, "decision": "insufficient_evidence"}
            return {"answer": answer, "trace": events}

        for turn in range(1, self.max_turns + 1):
            messages = self.context(shipment_id, history)
            events.append(Event("model_input", {"turn": turn, "messages": messages}))
            proposal = deepcopy(self.model(deepcopy(messages)))
            events.append(Event("model_proposal", {"turn": turn, "proposal": proposal}))
            if not isinstance(proposal, dict):
                return stop("invalid_proposal", turn)
            action = proposal.get("action")
            if action == "finish":
                answer = proposal.get("answer")
                if (not isinstance(answer, dict)
                        or set(answer) != {"shipment_id", "policy_id", "decision"}
                        or answer["shipment_id"] != shipment_id):
                    return stop("invalid_proposal", turn)
                decision = answer["decision"]
                policy_id = answer["policy_id"]
                if decision == "insufficient_evidence" and policy_id is None:
                    return stop("model_finished", turn, answer)
                if decision not in ("review", "release") or not isinstance(policy_id, str) or not policy_id.strip():
                    return stop("invalid_proposal", turn)
                return stop("model_finished", turn, answer)
            if action != "tool":
                return stop("invalid_proposal", turn)

            tool = proposal.get("tool")
            args = proposal.get("args")
            if not isinstance(tool, str) or tool not in TOOLS:
                events.append(Event("tool_rejected", {"tool": tool, "reason": "permission denied"}))
                return stop("tool_rejected", turn)
            arg = TOOLS[tool]
            if not isinstance(args, dict) or set(args) != {arg} or not isinstance(args[arg], str) or not args[arg].strip():
                events.append(Event("tool_rejected", {"tool": tool, "reason": "invalid arguments"}))
                return stop("tool_rejected", turn)

            result = getattr(self, tool)(**args)
            events.append(Event("tool_result", {"tool": tool, "args": args, "result": result}))
            history.extend([
                {"role": "assistant", "content": proposal},
                {"role": "tool", "name": tool, "content": result},
            ])
        return stop("turn_limit", self.max_turns)
