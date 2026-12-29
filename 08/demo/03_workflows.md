---
jupyter:
  kernelspec:
    name: python3
    display_name: Python 3
    language: python
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
---

# Demo 3: Fixed versus adaptive review

Imani wants to know whether delegating the lookup sequence changes a shipment decision. Use the same records and policy in both workflows. Python runs the fixed sequence. The adaptive runner gets four turns to request records and finish.

```python
%pip install -q matplotlib
```

```python
from agent_harness import Harness, adaptive_model, fixed_review

shipment_id = "S-106"
fixed = fixed_review(shipment_id)
adaptive = Harness(adaptive_model).run(f"Inspect shipment {shipment_id} and report whether it needs review.")
print("same case:", shipment_id)
print("fixed:", fixed)
print("adaptive:", adaptive["answer"])
print("events:", [event.kind for event in adaptive["trace"]])
```

```python
import matplotlib.pyplot as plt

cases = ["S-104", "S-105", "S-106", "S-017", "S-118"]
fixed_flags, adaptive_flags = [], []
for case in cases:
    reference = fixed_review(case)
    result = Harness(adaptive_model).run(f"Inspect {case}")
    supported = reference["policy_id"] in result["answer"]
    status = result["answer"].split(": ", 1)[1].split(";", 1)[0]
    assert supported and status in {"release", "needs review"}
    fixed_flags.append(int(reference["needs_review"]))
    adaptive_flags.append(int(status == "needs review"))
    print(case, result["answer"], result["trace"][-1].payload["reason"])

fig, ax = plt.subplots(figsize=(7, 2.8))
ax.imshow([fixed_flags, adaptive_flags], cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set(xticks=range(len(cases)), xticklabels=cases, yticks=[0, 1],
       yticklabels=["Fixed", "Adaptive"], title="Which shipments were flagged for review?")
for row, flags in enumerate([fixed_flags, adaptive_flags]):
    for column, flag in enumerate(flags):
        ax.text(column, row, "Review" if flag else "Release", ha="center", va="center",
                color="white" if flag else "black")
plt.show()
```

| Workflow | Who chooses the next step? | Evidence path | Stop rule |
| --- | --- | --- | --- |
| Fixed | Python | Shipment, policy, threshold check | After validation |
| Adaptive | Scripted model proposal | Allowed lookup tools and returned results | Four-turn budget or finish |

Read down each column to compare the two decisions on one shipment. The trace sequence is `harness input → model proposal → validated tool → source-bearing result → rebuilt input → answer or stop`.

## Failure probes

```python
def bad_model(messages):
    return {"action": "tool", "tool": "write_file", "args": {"path": "answer.txt"}}

blocked = Harness(bad_model).run("Inspect S-104")
print(blocked["answer"])
print(blocked["trace"][-1])
```

```python
def malformed_model(messages):
    return {"action": "tool", "tool": "lookup_shipment", "args": {}}

invalid = Harness(malformed_model).run("Inspect S-104")
print(invalid["trace"][-1])
```

The malformed argument is rejected as a trace event instead of raising out of the harness.

```python
def mismatched_policy_model(messages):
    tool_results = [m for m in messages if m.get("role") == "tool"]
    if not tool_results:
        return {"action": "tool", "tool": "lookup_shipment", "args": {"shipment_id": "S-106"}}
    return {"action": "tool", "tool": "read_policy", "args": {"policy_id": "P-3"}}

mismatch = Harness(mismatched_policy_model).run("Inspect shipment S-106")
print(mismatch["answer"], mismatch["trace"][-1])
```

The harness rejects a policy result whose ID does not match the shipment’s authoritative policy.

The scripted model compares the returned shipment ID with the request. A missing or mismatched shipment stops the investigation before a policy lookup.

## Would the decision change if the evidence changed?

```python
from unittest.mock import patch
from agent_harness import POLICIES

# Change only the applicable threshold for the same S-106 measurement of −19 °C.
for limit in (-18.9, -19.1):
    rule_text = f"Review above {limit} °C or when the logger is missing."
    with patch.dict(POLICIES["P-2"], max_temperature=limit, text=rule_text):
        reference = fixed_review("S-106")
        result = Harness(adaptive_model).run("Inspect S-106")
        print("Maximum °C:", limit, "fixed review:", reference["needs_review"], result["answer"])

def repeat_lookup(messages):
    return {"action": "tool", "tool": "lookup_shipment", "args": {"shipment_id": "S-106"}}

loop = Harness(repeat_lookup).run("Inspect S-106")
print("Stopped on", loop["trace"][-1].payload)
assert loop["trace"][-1].payload == {"reason": "turn_limit", "turn": 4}
```

Changing the policy changes both decisions. The repeated lookup consumes all four turns without obtaining the policy. Imani can distinguish a turn limit from a model that ended with missing evidence.

## Optional provider-backed comparison

The default run above uses scripted proposals. To try a real model, install `openai-agents` in this kernel and configure `OPENAI_API_KEY` in the environment or Colab Secrets. Set `LIVE` to True to send the synthetic case to the provider. The runner uses a model configured for the SDK, wraps the same two read-only functions as tools and permits four model turns. The final output and tool activity will depend on the model. [Agents SDK quickstart](https://openai.github.io/openai-agents-python/quickstart/) · [Reading run results](https://openai.github.io/openai-agents-python/results/)

```python
LIVE = False

if LIVE:
    import os
    if not os.getenv("OPENAI_API_KEY"):
        try:
            from google.colab import userdata
            os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
        except ImportError:
            raise RuntimeError("Set OPENAI_API_KEY in the environment for a live run.") from None

    from agents import Agent, Runner, RunConfig, function_tool

    lookup = Harness(adaptive_model)

    @function_tool
    def lookup_shipment(shipment_id: str) -> str:
        """Find the requested shipment's measurement, logger and policy ID."""
        import json
        return json.dumps(lookup.lookup_shipment(shipment_id))

    @function_tool
    def read_policy(policy_id: str) -> str:
        """Read the versioned rule for one policy ID."""
        import json
        return json.dumps(lookup.read_policy(policy_id))

    agent = Agent(name="Shipment desk", instructions=(
        "Look up the requested shipment. Read the exact policy assigned to it. "
        "Use the returned rule, cite the shipment and policy IDs, and abstain if either is missing."
    ), tools=[lookup_shipment, read_policy])
    result = await Runner.run(agent, "Inspect S-106.", max_turns=4,
                              run_config=RunConfig(tracing_disabled=True))
    print(result.final_output)
    for item in result.new_items:
        print(item.type, item.raw_item)
```

**Checkpoint.** Use a trace to identify the first point where the decision would have changed had the policy been absent. For a live result, verify the returned source, threshold and stop against the fixed workflow before evaluating the wording.
