"""Reference model for the Week 08 shipment review assignment."""

import math


def student_model(messages):
    """Advance the investigation by one evidence lookup or a final decision."""
    shipment_id = next(message["content"]["shipment_id"] for message in messages if message["role"] == "user")
    evidence = {
        message["name"]: message["content"]
        for message in messages if message["role"] == "tool"
    }

    def finish(decision, policy_id=None):
        result = {"shipment_id": shipment_id, "policy_id": policy_id, "decision": decision}
        return {"action": "finish", "answer": result}

    def request(tool, **args):
        return {"action": "tool", "tool": tool, "args": args}

    def number(value):
        return type(value) in (float, int) and math.isfinite(value)

    shipment = evidence.get("lookup_shipment")
    if shipment is None:
        return request("lookup_shipment", shipment_id=shipment_id)
    if shipment.get("error") or shipment.get("shipment_id") != shipment_id:
        return finish("insufficient_evidence")
    policy_id = shipment.get("policy_id")
    if not isinstance(policy_id, str) or not policy_id.strip():
        return finish("insufficient_evidence")

    policy = evidence.get("read_policy")
    if policy is None:
        return request("read_policy", policy_id=policy_id)
    if policy.get("error") or policy.get("policy_id") != policy_id:
        return finish("insufficient_evidence")
    temperature = shipment.get("temperature_c")
    logger = shipment.get("logger")
    limit = policy.get("max_temperature_c")
    logger_required = policy.get("review_if_logger_missing")
    if not number(temperature) or logger not in ("missing", "present") or not number(limit) or type(logger_required) is not bool:
        return finish("insufficient_evidence")

    needs_review = temperature > limit or (logger == "missing" and logger_required)
    return finish("review" if needs_review else "release", policy_id)
