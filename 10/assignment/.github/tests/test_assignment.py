"""Run the student entry point and independently reconstruct the specified releases."""
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys

from PIL import Image, ImageStat
import pytest
from scipy.stats import binomtest, t

ROOT = Path(__file__).resolve().parents[2]


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def expected(inputs, cutoff):
    history = defaultdict(list)
    for row in read_rows(inputs / "events.csv"):
        history[row["person_id"]].append((row["event"], timestamp(row["event_at"])))
    people = {}
    for row in read_rows(inputs / "roster.csv"):
        start = timestamp(row["assigned_at"])
        if start > cutoff:
            continue
        end = start + timedelta(hours=48)
        flags = {name for name, when in history[row["person_id"]] if start <= when <= end}
        outcomes = tuple(int(event in flags) for event in ["confirmed", "opt_out"])
        people[row["person_id"]] = (row["arm"], *(outcomes if end <= cutoff else (None, None)))
    return people


def run_student(inputs, cutoff, out):
    call = subprocess.run([sys.executable, str(ROOT/"assignment.py"), "--input", str(inputs),
                           "--cutoff", cutoff, "--output", str(out)], cwd=ROOT,
                          capture_output=True, text=True, timeout=90)
    assert call.returncode == 0, call.stderr[-4000:]
    return json.loads((out / "report.json").read_text())


def boundary_release(inputs):
    # The supplied release has no event before assignment or enrollment exactly at a cutoff.
    inputs.mkdir()
    for filename, rows in {
        "roster.csv": [
            ("person_id", "clinic", "arm", "assigned_at"),
            ("0001", "Elm", "plain", "2026-05-15T00:00:00Z"),
            ("1", "Elm", "illustrated", "2026-05-15T00:00:00Z"),
            ("2", "Elm", "illustrated", "2026-05-17T00:00:00Z"),
            ("3", "Elm", "plain", "2026-05-17T00:00:01Z"),
        ],
        "events.csv": [
            ("person_id", "event", "event_at"),
            ("0001", "confirmed", "2026-05-14T23:59:59Z"),
            ("0001", "opt_out", "2026-05-15T00:00:00Z"),
            ("1", "confirmed", "2026-05-16T20:00:00-04:00"),
            ("1", "opt_out", "2026-05-17T00:00:01Z"),
            ("2", "confirmed", "2026-05-17T00:00:00Z"),
        ],
    }.items():
        with (inputs / filename).open("w", newline="") as stream:
            csv.writer(stream).writerows(rows)
    shutil.copyfile(ROOT / "inputs" / "timings.csv", inputs / "timings.csv")


@pytest.fixture(scope="module", params=["early", "mature", "zero_control", "zero_illustrated", "boundary"])
def release(request, tmp_path_factory):
    case = request.param
    work = tmp_path_factory.mktemp(case)
    inputs = ROOT / "inputs"
    cutoff = "2026-05-15T00:00Z" if case == "early" else "2026-05-17T00:00Z"
    if case == "boundary":
        inputs = work / "inputs"
        boundary_release(inputs)
    if case in {"zero_control", "zero_illustrated"}:
        shutil.copytree(inputs, work/"inputs")
        inputs = work/"inputs"
        group = {r["person_id"]: r["arm"] for r in read_rows(inputs/"roster.csv")}
        events = read_rows(inputs / "events.csv")
        arm_without_confirmations = "plain" if case == "zero_control" else "illustrated"
        with (inputs/"events.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=events[0].keys())
            writer.writeheader()
            writer.writerows(row for row in events if row["event"] != "confirmed"
                             or group[row["person_id"]] != arm_without_confirmations)
    if case == "zero_control":
        # Distinct paired pilot with a different mean and missing partner.
        with (inputs/"timings.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["scheduler_id", "interface", "minutes"])
            for i in range(20):
                writer.writerow([f"{i:02}", "illustrated", 9 + i % 4])
            for i in reversed(range(19)):
                writer.writerow([f"{i:02}", "plain", 5 + i % 3])
            writer.writerow(["1", "plain", 7])
    out = work / "submission"
    return inputs, expected(inputs, timestamp(cutoff)), run_student(inputs, cutoff, out), out


def test_paired_pilot(release):
    inputs, _, report, _ = release
    records = defaultdict(dict)
    for row in read_rows(inputs/"timings.csv"):
        records[row["scheduler_id"]][row["interface"]] = float(row["minutes"])
    changes = [r["illustrated"]-r["plain"] for r in records.values() if len(r)==2]
    half_width = t.ppf(.975,len(changes)-1) * stdev(changes) / math.sqrt(len(changes))
    pilot = report["pilot"]
    assert type(pilot["pairs"]) is int and pilot["pairs"] == len(changes)
    assert [pilot[k] for k in ["difference","low","high"]] == pytest.approx(
        [mean(changes),mean(changes)-half_width,mean(changes)+half_width], abs=1e-5)


def test_participant_roster(release):
    _, people, _, out = release
    rows = read_rows(out / "participants.csv")
    assert len(rows) == len(people), "Each eligible randomized person needs one row."
    def flag(value):
        return None if not value.strip() else float(value)
    observed = {r["person_id"]: (r["arm"], flag(r["confirmed"]), flag(r["opt_out"])) for r in rows}
    assert observed == people, "Check original arms, event boundaries, and pending windows."


def test_release_decision(release):
    _, people, report, out = release
    expected_arms = {}
    for arm in ["plain","illustrated"]:
        rows = [r for r in people.values() if r[0] == arm]
        complete = [r for r in rows if r[1] is not None]
        expected_arms[arm] = dict(assigned=len(rows), complete=len(complete),
                                  confirmed=sum(r[1] for r in complete), opt_out=sum(r[2] for r in complete))
        for key, value in expected_arms[arm].items():
            actual = report["arms"][arm][key]
            assert type(actual) is int and actual == value, f"Report {arm} {key} as a JSON integer count."
    if any(row[1] is None for row in people.values()):
        assert report["status"] == "hold" and report["effect"] is None
        return
    assert report["status"] == "ready"
    n0,n1 = (a["assigned"] for a in expected_arms.values())
    p0,p1 = (a["confirmed"]/a["assigned"] for a in expected_arms.values())
    d = p1-p0
    # Independently combine Wilson score limits in the direction of each endpoint.
    plain = binomtest(expected_arms["plain"]["confirmed"], n0).proportion_ci(method="wilson")
    illustrated = binomtest(expected_arms["illustrated"]["confirmed"], n1).proportion_ci(method="wilson")
    low = d - math.hypot(p1-illustrated.low, plain.high-p0)
    high = d + math.hypot(illustrated.high-p1, p0-plain.low)
    effect = report["effect"]
    assert [effect[k] for k in ["difference","low","high"]] == pytest.approx([d,low,high], abs=1e-5)
    if p0:
        assert effect["relative_lift"] == pytest.approx(p1/p0-1, abs=1e-5)
    else:
        assert effect["relative_lift"] is None
    assert effect["target"] == ("above" if low>.03 else "below" if high<.03 else "overlaps")
    with Image.open(out/"effect.png") as img:
        assert img.format=="PNG" and max(ImageStat.Stat(img.convert("RGB")).stddev)>0
