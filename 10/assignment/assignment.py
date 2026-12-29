"""Build the reminder trial report. Run with --help for input and release options."""
import argparse
from pathlib import Path

import pandas as pd


def run(input_dir, cutoff, output):
    roster = pd.read_csv(input_dir / "roster.csv", dtype={"person_id": "string"})
    events = pd.read_csv(input_dir / "events.csv", dtype={"person_id": "string"})
    roster["assigned_at"] = pd.to_datetime(roster["assigned_at"], format="ISO8601", utc=True)
    events["event_at"] = pd.to_datetime(events["event_at"], format="ISO8601", utc=True)
    timings = pd.read_csv(input_dir / "timings.csv", dtype={"scheduler_id": "string"})
    output.mkdir(parents=True, exist_ok=True)
    # The three demos show the paired comparison, follow-up audit and arm report.
    raise NotImplementedError("Build participants.csv and report.json, then draw the mature interval.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("inputs"))
    parser.add_argument("--cutoff", required=True, help="ISO timestamp with timezone")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, pd.Timestamp(args.cutoff), args.output)
