"""Write a new, deterministic fictional reminder trial for the weekly assignment."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random


def save(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def make_release(folder):
    rng = Random(10481)
    folder.mkdir(parents=True)
    start = datetime(2026, 5, 1, tzinfo=timezone.utc)
    assignments, events, timings = [], [], []
    for i in range(1480):
        person = f"R{i:04}"
        clinic = rng.choice(["Elm", "Iris", "Aster", "Cedar", "Laurel", "Bay"])
        arm = rng.choice(["plain", "illustrated"])
        assigned = start + timedelta(minutes=rng.randrange(14 * 24 * 60))
        assignments.append((person, clinic, arm, assigned.isoformat()))
        if rng.random() < 0.34 + 0.065 * (arm == "illustrated"):
            when = assigned + timedelta(hours=rng.randrange(0, 67))
            events.append((person, "confirmed", when.isoformat()))
            if rng.random() < 0.12:
                events.append((person, "confirmed", (when + timedelta(minutes=1)).isoformat()))
        if rng.random() < 0.025:
            events.append((person, "opt_out", (assigned + timedelta(hours=13)).isoformat()))
        if rng.random() < 0.04:
            events.append((person, "other_version_delivered", (assigned + timedelta(hours=1)).isoformat()))
    for i in range(48):
        pace = rng.gauss(8, 1.8)
        for version, delta in [("plain", 0), ("illustrated", -0.6)]:
            if i < 3 and version == "plain":
                continue
            timings.append((f"S{i:02}", version, round(pace + delta + rng.gauss(0, .7), 2)))
    rng.shuffle(events)
    rng.shuffle(timings)
    save(folder / "roster.csv", ["person_id", "clinic", "arm", "assigned_at"], assignments)
    save(folder / "events.csv", ["person_id", "event", "event_at"], events)
    save(folder / "timings.csv", ["scheduler_id", "interface", "minutes"], timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New directory for the three CSVs")
    make_release(parser.parse_args().folder)
