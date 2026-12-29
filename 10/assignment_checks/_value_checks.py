"""Check the saved reminder reports against the course release."""

import csv
from collections import defaultdict
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
from statistics import mean, stdev


TRUSTED = Path(__file__).resolve().parent / "trusted_inputs"
RELEASES = {"early": "2026-05-15T00:00Z", "final": "2026-05-17T00:00Z"}
ARMS = ("plain", "illustrated")
OUTCOMES = ("confirmed", "opt_out")
COUNT_KEYS = ("assigned", "complete", *OUTCOMES)


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def expected_participants(release):
    cutoff = timestamp(RELEASES[release])
    history = defaultdict(list)
    with (TRUSTED / "events.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            history[row["person_id"]].append((row["event"], timestamp(row["event_at"])))
    people = {}
    with (TRUSTED / "roster.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            start = timestamp(row["assigned_at"])
            if start > cutoff:
                continue
            end = start + timedelta(hours=48)
            hits = {event for event, when in history[row["person_id"]] if start <= when <= end}
            flags = tuple(int(event in hits) if end <= cutoff else None for event in OUTCOMES)
            people[row["person_id"]] = (row["arm"], *flags)
    return people


def read_participants(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not {"person_id", "arm", *OUTCOMES}.issubset(reader.fieldnames or []):
            raise ValueError("Include person_id, arm, confirmed and opt_out columns.")
        return list(reader)


def flag(value):
    if value is None:
        raise ValueError("Each participant row needs both outcome fields.")
    if not value.strip():
        return None
    number = float(value)
    if number in (0, 1):
        return int(number)
    raise ValueError("Write 0 or 1 for a closed window and leave an open window blank.")


def read_report(path):
    try:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeError) as error:
        raise ValueError(f"{path.parent.name} report.json contains invalid JSON. {error}") from error
    if not isinstance(report, dict):
        raise ValueError("Write a JSON object.")
    return report


def near(value, expected):
    return type(value) in (int, float) and math.isclose(value, expected, abs_tol=1e-5)


def check_pilot(root):
    from scipy.stats import t

    timings = defaultdict(dict)
    with (TRUSTED / "timings.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            timings[row["scheduler_id"]][row["interface"]] = float(row["minutes"])
    changes = [row["illustrated"] - row["plain"] for row in timings.values() if len(row) == 2]
    difference = mean(changes)
    half_width = t.ppf(0.975, len(changes) - 1) * stdev(changes) / math.sqrt(len(changes))
    expected = {"difference": difference, "low": difference - half_width, "high": difference + half_width}
    for release in RELEASES:
        path = root / release / "report.json"
        pilot = read_report(path).get("pilot")
        if not isinstance(pilot, dict):
            raise ValueError(f"{release} report.json needs a pilot object.")
        pairs = pilot.get("pairs")
        if type(pairs) is not int or pairs != len(changes):
            raise ValueError(f"{release} pilot.pairs should be {len(changes)} complete scheduler pairs.")
        for field, value in expected.items():
            if not near(pilot.get(field), value):
                raise ValueError(f"{release} pilot.{field} should be {value:.6f} minutes. Use paired differences.")


def check_roster(path, expected):
    arms = {}
    for row in read_participants(path):
        person = row["person_id"]
        if person in arms:
            raise ValueError(f"Person {person!r} appears more than once.")
        arms[person] = row["arm"]
    missing = expected.keys() - arms.keys()
    extra = arms.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"Keep everyone assigned by the cutoff. Found {len(missing)} missing and {len(extra)} extra IDs.")
    for person, arm in arms.items():
        if arm != expected[person][0]:
            raise ValueError(f"Person {person!r} belongs in their original {expected[person][0]} arm.")


def check_outcomes(path, expected):
    checked = 0
    for row in read_participants(path):
        person = row["person_id"]
        if person not in expected:
            continue
        for outcome, want in zip(OUTCOMES, expected[person][1:]):
            if flag(row[outcome]) != want:
                value = "blank while follow-up is open" if want is None else str(want)
                raise ValueError(f"Person {person!r} needs {outcome} recorded as {value}.")
        checked += 1
    if not checked:
        raise ValueError("Write outcomes for participants in this release.")


def summarize(people):
    summary = {arm: dict.fromkeys(COUNT_KEYS, 0) for arm in ARMS}
    for arm, confirmed, opt_out in people:
        counts = summary[arm]
        counts["assigned"] += 1
        if confirmed is not None:
            counts["complete"] += 1
            counts["confirmed"] += confirmed
            counts["opt_out"] += opt_out
    return summary


def submitted_summary(path):
    try:
        records = {}
        for row in read_participants(path):
            person, arm = row["person_id"], row["arm"]
            confirmed, opt_out = (flag(row[name]) for name in OUTCOMES)
            if not person or person in records or arm not in ARMS or (confirmed is None) != (opt_out is None):
                return None
            records[person] = (arm, confirmed, opt_out)
    except (OSError, ValueError, csv.Error):
        return None
    summary = summarize(records.values())
    return summary if all(counts["assigned"] for counts in summary.values()) else None


def report_counts(report):
    arms = report.get("arms")
    if not isinstance(arms, dict):
        raise ValueError("Write an arms object with plain and illustrated summaries.")
    counts = {}
    for arm in ARMS:
        arm_report = arms.get(arm)
        if not isinstance(arm_report, dict):
            raise ValueError(f"Write counts for the {arm} arm.")
        counts[arm] = {}
        for name in COUNT_KEYS:
            value = arm_report.get(name)
            if type(value) is not int or value < 0:
                raise ValueError(f"Write arms.{arm}.{name} as a nonnegative JSON integer.")
            counts[arm][name] = value
    return counts


def check_summary(path, participants_path, expected):
    report = read_report(path)
    counts = report_counts(report)
    canonical = summarize(expected.values())
    if counts != canonical and counts != submitted_summary(participants_path):
        for arm in ARMS:
            for name, value in canonical[arm].items():
                if counts[arm][name] != value:
                    raise ValueError(f"arms.{arm}.{name} should be {value} for this release. Reconcile the participant CSV.")
    pending = any(arm["assigned"] != arm["complete"] for arm in counts.values())
    status = "hold" if pending else "ready"
    if report.get("status") != status:
        raise ValueError(f"Report status {status!r} from the count of complete windows.")
    if pending and ("effect" not in report or report["effect"] is not None):
        raise ValueError("For a hold, write effect as JSON null.")


def expected_effect(summary):
    from scipy.stats import binomtest

    plain, illustrated = (summary[arm] for arm in ARMS)
    rates = [row["confirmed"] / row["assigned"] for row in (plain, illustrated)]
    intervals = [binomtest(row["confirmed"], row["assigned"]).proportion_ci(method="wilson")
                 for row in (plain, illustrated)]
    p0, p1 = rates
    delta = p1 - p0
    low = delta - math.hypot(p1 - intervals[1].low, intervals[0].high - p0)
    high = delta + math.hypot(intervals[1].high - p1, p0 - intervals[0].low)
    return {"difference": delta, "low": low, "high": high,
            "relative_lift": p1 / p0 - 1 if p0 else None,
            "target": "above" if low > .03 else "below" if high < .03 else "overlaps"}


def check_effect(path, participants_path, expected):
    report = read_report(path)
    effect = report.get("effect")
    if not isinstance(effect, dict):
        raise ValueError("The final release needs an effect object.")
    canonical = expected_effect(summarize(expected.values()))
    options = [canonical]
    try:
        reported = report_counts(report)
    except ValueError:
        reported = None
    for submitted in (submitted_summary(participants_path), reported):
        if submitted and all(0 < row["assigned"] == row["complete"] and row["confirmed"] <= row["assigned"]
                             for row in submitted.values()):
            options.append(expected_effect(submitted))
    mismatches = [
        [field for field, value in option.items()
         if field not in effect or not (effect[field] == value if value is None or isinstance(value, str)
                                       else near(effect[field], value))]
        for option in options
    ]
    wrong = min(mismatches, key=len)
    if wrong:
        raise ValueError(f"Check effect fields {', '.join(wrong)} against illustrated minus plain and the Newcombe interval.")


def check_image(path):
    from PIL import Image, ImageStat

    try:
        with Image.open(path) as image:
            if image.format == "PNG":
                visible = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image.convert("RGBA"))
                if max(ImageStat.Stat(visible).stddev) > 0:
                    return
    except Image.DecompressionBombError as error:
        raise ValueError("Save the interval chart at a smaller image size.") from error
    raise ValueError("Save a readable PNG containing the interval chart.")


def run_checks(submission_dir: Path) -> list[tuple[str, str | None]]:
    """Return one diagnostic per check in handout order."""
    submission_dir = Path(submission_dir)
    root = submission_dir / "output"
    results = []

    def check(name, path, action, *args):
        try:
            action(path, *args)
        except FileNotFoundError as error:
            missing = Path(error.filename).relative_to(submission_dir)
            results.append((name, f"Save {missing} before running the checker."))
        except (OSError, ValueError, csv.Error, OverflowError) as error:
            results.append((name, f"{path.relative_to(submission_dir)}: {error}"))
        else:
            results.append((name, None))

    check("timing pilot: paired estimate and interval", root, check_pilot)
    for release in RELEASES:
        expected = expected_participants(release)
        participants = root / release / "participants.csv"
        report = root / release / "report.json"
        check(f"{release} release: original roster and arms", participants, check_roster, expected)
        check(f"{release} release: confirmation and opt-out windows", participants, check_outcomes, expected)
        check(f"{release} release: counts and readiness", report, check_summary, participants, expected)
    check("final effect: difference, interval, lift and target", root / "final" / "report.json", check_effect,
          root / "final" / "participants.csv", expected)
    check("final effect: readable PNG", root / "final" / "effect.png", check_image)
    return results
