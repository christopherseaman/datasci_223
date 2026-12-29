# Assignment 8: Shipment review detective

A fictional lab needs a release or review decision for each shipment. Build
a small offline investigator. Your model proposes one action at a time.
The harness rebuilds the model input and runs read-only tools for up to
four turns. Edit only `student_model` in `assignment.py`.

## Read the request and evidence

Each message has a `role` and `content`. The user message contains a
dictionary such as `{"shipment_id": "S-104"}`. Shipment and policy IDs
are strings. Their spelling can vary.

1. Ask `lookup_shipment` for the requested shipment. Its result contains
   `shipment_id`, `temperature_c`, `logger` (present or missing), and
   `policy_id` when available.
2. Ask `read_policy` for the policy ID returned by the shipment tool.
   Its result contains `policy_id`, `max_temperature_c`, and a boolean
   `review_if_logger_missing`. Tool messages carry the tool name in
   `message["name"]`; their content is already a dictionary.
3. Return `review` if the temperature is **greater than** the policy
   maximum, or if the logger is missing and the policy requires review
   for that condition. Otherwise return `release`.
4. Return `insufficient_evidence` and a null policy ID if a lookup
   returns an error or a required field is missing or invalid. Stop
   without a policy lookup when the shipment or its policy ID is missing.
   Check that each returned ID matches the one you requested. Stop when a
   lookup returns a different record. Cite both IDs for release or review.

Use the following action shapes:

```python
{"action": "tool", "tool": "lookup_shipment", "args": {"shipment_id": "S-104"}}
{"action": "tool", "tool": "read_policy", "args": {"policy_id": "P-3"}}
{"action": "finish", "answer": {"shipment_id": "S-104", "policy_id": "P-3", "decision": "review"}}
```

## Run and submit

From this directory, use Python 3.12.

```bash
python -m pip install -r requirements.txt
python assignment.py
python3 check_assignment.py
```

The script generates `output/trace.json` for the known shipment S-104 and
the unknown shipment S-999. Inspect the lookup results, the next model
inputs, and each stop reason. The optional notebook also runs the
[artifact checks](CHECKS.md) in its final cell.

Commit `assignment.py` and `output/trace.json`. See [hints](hints.md) if a
decision surprises you.
