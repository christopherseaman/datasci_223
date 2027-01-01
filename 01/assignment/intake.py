"""Audit synthetic intake files and summarize BMI in the released batch."""

import logging
from pathlib import Path

import pandas as pd
import yaml


def load_config(path):
    """Read the YAML file and return its settings."""
    raise NotImplementedError("TODO: Load the settings with yaml.safe_load.")


def require_column(frame, field):
    """Raise ValueError naming the field if the column is absent."""
    raise NotImplementedError("TODO: Check for one required column.")


def count_invalid(values, limits):
    """Count missing, nonnumeric and out of range values. Allow both endpoints."""
    raise NotImplementedError("TODO: Count invalid values in one column.")


def audit_batch(frame, path, required, bounds):
    """Return one audit row, stopping at the first failed check."""
    hold = dict(source=path.name, decision="hold", held_rows=len(frame))
    reason = "missing_column"
    invalid_rows = None

    # TODO: Wrap the two checks in try/except ValueError.
    for field in required:
        require_column(frame, field)

    reason = "out_of_bounds"
    for field, limits in bounds.items():
        invalid_rows = count_invalid(frame[field], limits)
        # TODO: Raise ValueError naming the field if any values are invalid.

    # TODO: In the handler, log a warning with the filename and error.
    # Return a hold row using hold, field, reason and invalid_rows.
    return dict(hold, decision="release", field="", reason="ok", invalid_rows=0, held_rows=0)


def summarize_bmi(frame, cutoffs):
    """Count rounded BMI values strictly above each reporting cutoff."""
    height_m = frame["height_m"] / 100
    bmi = (frame["weight_kg"] / height_m**2).round(1)
    rows = []
    for cutoff in cutoffs:
        count = int((bmi >= cutoff).sum())
        rows.append({"cutoff": cutoff, "count_above": count})
        return pd.DataFrame(rows)


def main():
    # TODO: Configure file logging for this script before loading any batches.
    config = load_config(Path("config.yaml"))
    # TODO: Read the proposed input path and list of cutoffs from config.
    source = Path("data/patient_intake.csv")
    cutoffs = [30]
    paths = [source] + [Path(name) for name in config["data"]["other_batches"]]

    decisions = []
    released = None
    for path in paths:
        frame = pd.read_csv(path)
        # TODO: Log the filename and number of rows at INFO level.
        decision = audit_batch(frame, path, config["required_columns"], config["bounds"])
        decisions.append(decision)
        if path == source and decision["decision"] == "release":
            released = frame

    audit = pd.DataFrame(decisions)
    print(audit.to_string(index=False))
    audit.to_csv("batch_audit.csv", index=False)
    if released is None:
        raise ValueError(f"{source.name} is on hold. Check batch_audit.csv.")

    summary = summarize_bmi(released, cutoffs)
    print(summary.to_string(index=False))
    summary.to_csv("cutoff_summary.csv", index=False)


if __name__ == "__main__":
    main()
