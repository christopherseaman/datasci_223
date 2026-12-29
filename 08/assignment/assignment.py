"""Complete student_model, then run this file to generate your audit trace."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from harness import Harness


TRACE_CASES = ("S-104", "S-999")


def student_model(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Propose one allowed tool call or a final decision using visible evidence."""
    raise NotImplementedError("TODO: implement the shipment investigator")


def investigate(shipment_id: str) -> dict[str, Any]:
    return Harness(student_model).run(shipment_id)


def main():
    runs = {}
    for shipment_id in TRACE_CASES:
        result = investigate(shipment_id)
        runs[shipment_id] = {
            "answer": result["answer"],
            "trace": [asdict(event) for event in result["trace"]],
        }
    trace_path = Path("output/trace.json")
    trace_path.parent.mkdir(exist_ok=True)
    trace_path.write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")
    for run in runs.values():
        print(json.dumps(run["answer"]))
    print(f"Saved {trace_path}")


if __name__ == "__main__":
    main()
