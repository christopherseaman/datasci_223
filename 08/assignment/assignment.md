---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
---

# Inspect a shipment trace

Complete the Python assignment described in [README.md](README.md) first.
Open this optional notebook from the assignment folder to inspect the
harness's known and unknown shipments after your model runs.

```python
from assignment import investigate

for shipment_id in ("S-104", "S-999"):
    result = investigate(shipment_id)
    print(result["answer"])
    for event in result["trace"]:
        if event.kind in ("tool_result", "stop"):
            print(event.kind, event.payload)
```

Use `python assignment.py` to generate the submitted trace.

```python
from check_assignment import run_checks

result = run_checks()
```
