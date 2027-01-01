"""Check Assignment 01 artifacts without loading student code or intake files."""

import csv
import math
import re
from collections import Counter
from pathlib import Path

# Course copies of the synthetic measurements (ID:glucose:age) and draft IDs.
INTAKE_ROWS = """
P001:92:46 P002:108:29 P003:134:47 P004:101:71 P005:118:18
P006:87:37 P007:146:29 P008:99:51 P009:126:66 P010:112:64
P011:94:47 P012:110:30 P013:136:64 P014:103:52 P015:120:49
P016:89:46 P017:148:47 P018:101:26 P019:128:58 P020:114:76
P021:96:51 P022:112:46 P023:138:24 P024:105:72 P025:122:77
P026:91:19 P027:150:52 P028:103:76 P029:130:51 P030:116:56
P031:98:85 P032:114:32 P033:140:57 P034:107:28 P035:124:34
P036:93:39 P037:152:45 P038:105:65 P039:132:49 P040:118:47
P041:100:25 P042:116:60 P043:142:80 P044:109:78 P045:126:42
P046:95:72 P047:154:30 P048:107:31 P049:134:35 P050:120:27
"""
INTAKE = {
    patient_id: (int(glucose), int(age))
    for patient_id, glucose, age in (row.split(":") for row in INTAKE_ROWS.split())
}
ELIGIBLE = {patient_id for patient_id, (glucose, age) in INTAKE.items() if glucose >= 100}
DRAFT = {
    "P002", "P003", "P004", "P005", "P007", "P008", "P009", "P010", "P012", "P013",
    "P014", "P015", "P017", "P018", "P019", "P020", "P022", "P023", "P024", "P025",
    "P027", "P028", "P029", "P030", "P032", "P033", "P034", "P035", "P037", "P038",
    "P039", "P040", "P042", "P043", "P044", "P045", "P047", "P048", "P049", "P050",
}
QUEUE_COLUMNS = ("patient_id", "glucose_mg_dl", "age", "review_band", "priority_score")
AUDIT_COLUMNS = ("source", "decision", "field", "reason", "invalid_rows", "held_rows")
BATCHES = {
    "patient_intake.csv": ("release", "", "ok", 0, 0),
    "patient_intake_missing_height.csv": ("hold", "height_cm", "missing_column", "", 8),
    "patient_intake_bad_values.csv": ("hold", "age", "out_of_bounds", 4, 12),
}
CUTOFFS = {30: 14, 28: 20}


def _artifact(root: Path, name: str) -> Path:
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Save {name} as a file in the assignment folder.")
    return path


def _csv_rows(root: Path, name: str, columns: tuple[str, ...]) -> list[dict[str, str]]:
    try:
        with _artifact(root, name).open(encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file, strict=True, skipinitialspace=True)
            return _read_rows(reader, name, columns)
    except (UnicodeError, csv.Error) as error:
        raise ValueError(f"{name}: save as a UTF-8 CSV and check the quoting. {error}") from error


def _read_rows(reader, name, columns):
    header = ["_".join(field.lower().split()) for field in next(reader, [])]
    if len(header) != len(columns) or set(header) != set(columns):
        raise ValueError(f"{name}: use the columns {', '.join(columns)}.")
    rows = []
    for row in reader:
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError(f"{name}: row {reader.line_num} needs {len(header)} fields.")
        record = dict(zip(header, (field.strip() for field in row)))
        if "patient_id" in record:
            record["patient_id"] = record["patient_id"].upper()
        rows.append(record)
    return rows


def _number(value: str) -> float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _check_log(root: Path) -> None:
    loaded, warned = set(), set()
    with _artifact(root, "intake.log").open(encoding="utf-8-sig") as log:
        for line in log:
            if re.search(r"\bp\d{3}\b", line, re.IGNORECASE):
                raise ValueError("intake.log: remove patient IDs from logging calls and regenerate the log.")
            level, _, message = line.lower().partition(":")
            # Match whole names and counts so 150 cannot satisfy a check for 50.
            words = set(re.findall(r"[+-]?\w+(?:[.-]\w+)*", message))
            sources = words.intersection(BATCHES)
            if len(sources) != 1:
                continue
            source = sources.pop()
            _, field, _, _, held = BATCHES[source]
            if level.strip() == "info" and str(held or len(INTAKE)) in words:
                loaded.add(source)
            if level.strip() == "warning" and field in words:
                warned.add(source)

    for source, (_, field, _, _, _) in BATCHES.items():
        if source not in loaded:
            raise ValueError(f"intake.log: include {source} and its row count on one INFO line.")
        if field and source not in warned:
            raise ValueError(f"intake.log: include {source} and its first failing field on one WARNING line.")


def _check_batches(root: Path) -> None:
    rows = _csv_rows(root, "batch_audit.csv", AUDIT_COLUMNS)
    sources = [row["source"].lower() for row in rows]
    if len(sources) != len(BATCHES) or set(sources) != set(BATCHES):
        raise ValueError(f"batch_audit.csv: include one row per file. Use {', '.join(BATCHES)}.")
    for source, row in zip(sources, rows):
        for field, expected in zip(AUDIT_COLUMNS[1:], BATCHES[source]):
            actual = row[field]
            value = _number(actual) if isinstance(expected, int) else actual.lower()
            if value != expected:
                target = "a blank cell" if expected == "" else expected
                raise ValueError(
                    f"batch_audit.csv: {source} has {field}={actual!r}. Expected {target}. "
                    "Check the schema first. Count invalid rows separately from the whole batch on hold."
                )


def _check_cutoffs(root: Path) -> None:
    rows = _csv_rows(root, "cutoff_summary.csv", ("cutoff", "count_above"))
    cutoffs = [_number(row["cutoff"]) for row in rows]
    if len(cutoffs) != len(CUTOFFS) or set(cutoffs) != set(CUTOFFS):
        raise ValueError("cutoff_summary.csv: save one row for each configured cutoff, 28 and 30.")
    for cutoff, row in zip(cutoffs, rows):
        if _number(row["count_above"]) != CUTOFFS[cutoff]:
            raise ValueError(
                f"cutoff_summary.csv: cutoff {cutoff:g} gave {row['count_above']!r}. "
                f"Expected {CUTOFFS[cutoff]}. Round BMI to one decimal before testing strictly above the cutoff."
            )


def _check_membership(rows):
    counts = Counter(row["patient_id"] for row in rows)
    if "" in counts:
        raise ValueError("review_queue.csv: every row needs a patient_id.")
    duplicates = sorted(patient_id for patient_id, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"review_queue.csv: score each patient once. Repeated IDs: {', '.join(duplicates[:3])}.")
    missing = sorted(ELIGIBLE - counts.keys())
    extra = sorted(counts.keys() - ELIGIBLE)
    if missing or extra:
        raise ValueError(
            "review_queue.csv: include every patient with glucose at least 100. "
            f"Missing ({len(missing)}): {', '.join(missing[:3]) or 'none'}. "
            f"Unexpected ({len(extra)}): {', '.join(extra[:3]) or 'none'}."
        )


def _check_measurements(rows):
    for row in rows:
        patient_id = row["patient_id"]
        if patient_id not in INTAKE:
            continue
        for field, expected in zip(("glucose_mg_dl", "age"), INTAKE[patient_id]):
            if _number(row[field]) != expected:
                raise ValueError(
                    f"review_queue.csv: {patient_id} has {field}={row[field]!r}. "
                    f"Expected {expected}. Match measurements by patient_id."
                )


def _check_derived(rows, field):
    for row in rows:
        patient_id = row["patient_id"]
        if patient_id not in INTAKE:
            continue
        # A transcription error costs one check when the student applied the rule correctly.
        glucose, age = INTAKE[patient_id]
        given_glucose = _number(row["glucose_mg_dl"])
        given_age = _number(row["age"])
        inputs = [(glucose, age)]
        if given_glucose is not None:
            inputs.append((given_glucose, age if given_age is None else given_age))
        elif given_age is not None:
            inputs.append((glucose, given_age))
        if field == "review_band":
            expected = {"priority_review" if g >= 126 else "review" for g, _ in inputs}
            actual = row[field].lower()
            hint = "Start priority_review at 126 and use review below it."
        else:
            expected = {round(g - 100 + a / 2, 1) for g, a in inputs}
            actual = _number(row[field])
            hint = "Subtract 100 from glucose, add half the age and round to one decimal."
        if actual not in expected:
            raise ValueError(f"review_queue.csv: {patient_id} has {field}={row[field]!r}. {hint}")


def _check_corrections(root, ids):
    changes = _csv_rows(root, "corrections.csv", ("patient_id", "action"))
    expected = {patient_id: "add" for patient_id in ids - DRAFT}
    expected.update({patient_id: "remove" for patient_id in DRAFT - ids})
    actual = {change["patient_id"]: change["action"].lower() for change in changes}
    if len(actual) != len(changes):
        raise ValueError("corrections.csv: write each changed patient_id exactly once.")
    if actual != expected:
        raise ValueError(
            "corrections.csv: compare draft_queue.csv with your saved review_queue.csv. "
            "Use add for IDs only in your queue and remove for IDs only in the draft."
        )


def _result(action, *args):
    try:
        action(*args)
    except (ValueError, OSError) as error:
        return str(error)
    return None


def run_checks(submission_dir: Path) -> list[tuple[str, str | None]]:
    """Return one (check name, problem or None) pair for every course check."""
    root = Path(submission_dir)
    results = [
        ("intake log: loads and warnings", _result(_check_log, root)),
        ("batch audit: release decisions", _result(_check_batches, root)),
        ("cutoff summary: rounded BMI counts", _result(_check_cutoffs, root)),
    ]
    queue_checks = (
        ("review queue: eligible IDs exactly once", _check_membership, ()),
        ("review queue: measurements", _check_measurements, ()),
        ("review queue: bands", _check_derived, ("review_band",)),
        ("review queue: scores", _check_derived, ("priority_score",)),
    )
    try:
        rows = _csv_rows(root, "review_queue.csv", QUEUE_COLUMNS)
        ids = {row["patient_id"] for row in rows} - {""}
        if ids.isdisjoint(INTAKE):
            raise ValueError("review_queue.csv: save the eligible rows with patient IDs from the supplied intake.")
    except (ValueError, OSError) as error:
        results.extend((name, str(error)) for name, _, _ in queue_checks)
        # Still give feedback on corrections when there's no readable student queue.
        ids = ELIGIBLE
    else:
        results.extend((name, _result(action, rows, *args)) for name, action, args in queue_checks)
    results.append(("corrections: changes to draft", _result(_check_corrections, root, ids)))
    return results
