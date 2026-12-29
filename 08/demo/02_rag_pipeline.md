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

# Demo 2: Retrieval as evidence

Imani now asks about a shipment policy version. Retrieval supplies evidence, but it does not make an unsupported answer true. This demo uses the same local records and no network service.

```python
%pip install -q matplotlib
```

```python
from agent_harness import SHIPMENTS, POLICIES, shipment_result, policy_result

for policy_id, text in POLICIES.items():
    print(policy_id, text)
```

The shipment record supplies the exact policy ID. Attach that version's text and ID when the lookup succeeds. The coverage chart shows how often each version occurs in the release.

```python
def retrieve_policy(shipment_id, policy_book):
    row = shipment_result(shipment_id)
    if "error" in row:
        return {"status": "not_found", "sources": [], "reason": row["error"]}
    policy = policy_result(row.get("policy"), policy_book)
    if "error" in policy:
        return {"status": "not_found", "sources": [], "reason": policy["error"]}
    return {"status": "found", "sources": [policy["policy_id"]], "text": policy["text"]}

for shipment_id in ["S-104", "S-999"]:
    print(shipment_id, retrieve_policy(shipment_id, POLICIES))
missing_policy = dict(POLICIES)
missing_policy.pop("P-2")
print("S-106 with missing P-2:", retrieve_policy("S-106", missing_policy))
```

```python
from collections import Counter
import matplotlib.pyplot as plt

counts = Counter(row["policy"] for row in SHIPMENTS.values())
print("records:", len(SHIPMENTS), "policy counts:", dict(counts))
plt.bar(counts.keys(), counts.values())
plt.xlabel("policy version")
plt.ylabel("shipment records")
plt.title("Versioned policy coverage across the release")
plt.show()
```

S-104 returns P-3 and its policy text. S-999 has no shipment record. S-106 has a shipment record, but the changed policy book lacks P-2. Both missing-source cases require review.

## Context and citations

```python
from unittest.mock import patch
from agent_harness import Harness, adaptive_model

run = Harness(adaptive_model).run("Inspect shipment S-104 and cite the policy.")
inputs = [event.payload for event in run["trace"] if event.kind == "model_input"]
for message in inputs[-1]["messages"]:
    print(message["role"], message.get("name", ""), message["content"])
print("Answer:", run["answer"])

unknown = Harness(adaptive_model).run("Inspect shipment S-999 and cite the policy.")
with patch("agent_harness.POLICIES", missing_policy):
    missing = Harness(adaptive_model).run("Inspect shipment S-106 and cite the policy.")
for run in [unknown, missing]:
    last_input = [event.payload for event in run["trace"] if event.kind == "model_input"][-1]
    print("Last tool message:", last_input["messages"][-1])
    print("Answer:", run["answer"])
```

The final request contains two tool messages. Each carries the tool name and its result, including the source ID. In the missing-policy run the second tool message carries an error. The scripted model routes the case for review.

## Checkpoint

Check which message gives the model P-3's rule. Then compare the S-106 error with the S-999 lookup. Which lookups ran in each case?
