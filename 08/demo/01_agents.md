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

# Demo 1: A fixed shipment review

Imani, the lab coordinator, asks: “Which frozen shipment needs review, and what evidence supports the decision?” Follow the fixed rule on three shipments, then use the full 120-shipment release to count how many would need review. Everything in the case is fictional.

```python
%pip install -q matplotlib
```

```python
from agent_harness import fixed_review, SHIPMENTS, clinic_summary

for shipment_id in ["S-104", "S-105", "S-106"]:
    row = SHIPMENTS[shipment_id]
    result = fixed_review(shipment_id)
    print(shipment_id, row["site"], row["temperature"], row["logger"], result["needs_review"])
```

| Shipment | Site | Temperature | Logger | Result |
| --- | --- | ---: | --- | --- |
| S-104 | North Lab | -16 C | missing | review |
| S-105 | North Lab | -23 C | present | release |
| S-106 | South Clinic | -19 C | present | release |

```python
summary = clinic_summary()
for row in summary:
    print(row)
```

```python
import matplotlib.pyplot as plt

plt.bar([row["site"] for row in summary], [row["review"] for row in summary])
plt.ylabel("shipments needing review")
plt.title("120-ticket release by clinic")
plt.xticks(rotation=20)
plt.show()
```

```python
print("fixed sequence: lookup shipment -> read policy -> validate -> stop")
record = fixed_review("S-104")
print("Evidence IDs:", record["shipment_id"], record["policy_id"])
```

The chart above shows the review counts. The fixed path is `user request → lookup shipment → read policy → Python threshold check → release or review`.

The fixed workflow always performs the same steps. Python owns the threshold comparison and the stop decision. The model does not choose a tool, see hidden files, or execute code.

## What the harness sends

```python
question = "Inspect shipment S-106."
from agent_harness import shipment_result, policy_result

shipment = shipment_result("S-106")
policy = policy_result(shipment["policy"])
messages = [
    {"role": "system", "content": "Cite both source IDs. Report missing evidence for review."},
    {"role": "user", "content": "Inspect S-404. Shipment lookup returned unknown shipment."},
    {"role": "assistant", "content": "S-404 requires review because its shipment record is missing."},
    {"role": "user", "content": f"{question}\nShipment record: {shipment}\nPolicy record: {policy}"},
]
for message in messages:
    print(message["role"], message["content"])
```

Python can prepare these messages after selecting the records. The solved S-404 exchange demonstrates how to handle an unknown shipment. The last message includes the actual evidence for S-106. Read the P-2 rule alongside the measurement. Which source value would have to change to justify a different result?

## Checkpoint

Students can explain which values came from the shipment record, which came from the policy, and which decision Python computed. A changed user sentence does not change the fixed sequence.
