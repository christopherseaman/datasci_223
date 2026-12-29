"""Check Assignment 01 artifacts without loading student code or intake files."""

import csv
import math
import re
from collections import Counter
from pathlib import Path


# The eligible rows from the supplied synthetic intake, as ID:glucose:age.
ELIGIBLE_ROWS = """
P002:108:29 P003:134:47 P004:101:71 P005:118:18 P007:146:29
P009:126:66 P010:112:64 P012:110:30 P013:136:64 P014:103:52
P015:120:49 P017:148:47 P018:101:26 P019:128:58 P020:114:76
P022:112:46 P023:138:24 P024:105:72 P025:122:77 P027:150:52
P028:103:76 P029:130:51 P030:116:56 P032:114:32 P033:140:57
P034:107:28 P035:124:34 P037:152:45 P038:105:65 P039:132:49
P040:118:47 P041:100:25 P042:116:60 P043:142:80 P044:109:78
P045:126:42 P047:154:30 P048:107:31 P049:134:35 P050:120:27
"""
QUEUE_COLUMNS = ("patient_id", "glucose_mg_dl", "age", "review_band", "priority_score")


def _artifact(root: Path, name: str) -> Path:
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Save {name} as a file in the assignment folder.")
    return path


def _csv_rows(root: Path, name: str, columns: tuple[str, ...]) -> list[dict[str, str]]:
    with _artifact(root, name).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = [field.strip().lower() for field in next(reader, [])]
        if len(header) != len(columns) or set(header) != set(columns):
            raise ValueError(f"{name}: use the columns {', '.join(columns)}.")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{name}: row {reader.line_num} needs {len(header)} fields.")
            rows.append(dict(zip(header, (field.strip() for field in row))))
        return rows


def _evidence(root: Path, heading: str) -> str:
    contents = _artifact(root, "run_evidence.md").read_text(encoding="utf-8-sig")
    sections = re.split(r"(?m)^##[ \t]+(.+)[\r\n]+", contents)
    for title, body in zip(sections[1::2], sections[2::2]):
        if title.strip().lower() == heading.lower():
            return body
    raise ValueError(f"run_evidence.md: add the heading '## {heading}' and its output.")


def _check_email(root: Path) -> None:
    value = _artifact(root, "processed_email.txt").read_text(encoding="utf-8-sig").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("Run 01_process_email.py to create a 64-character hexadecimal value.")


def _check_logging(root: Path) -> None:
    evidence = _evidence(root, "02a logging")
    lines = re.findall(r"(?im)^\s*INFO:[ \t]*(.+)$", evidence)
    if any(re.search(r"\bP\d{3}\b", line, re.I) for line in lines):
        raise ValueError("Remove patient IDs from the INFO messages.")
    stages = (
        (r"(?=.*\b50\b).*\b(?:load|read|import)\w*", "50 rows loaded"),
        (r"(?=.*\bBMI\b).*\b(?:calculat|comput)\w*", "the start of BMI calculation"),
        (r"(?=.*\b14\b).*(?:high[ -]risk|\babove\b|\bover\b|greater than|>)", "14 values above 30"),
    )
    for pattern, label in stages:
        if not any(re.search(pattern, line, re.I) for line in lines):
            raise ValueError(f"Copy the INFO message that shows {label}.")


def _check_validation(root: Path) -> None:
    evidence = _evidence(root, "02b validation")
    errors = re.findall(r"(?im)^\s*ValueError:[ \t]*(.+)$", evidence)
    missing_height = [
        error for error in errors
        if re.search(r"\bheight_cm\b", error, re.I)
        and re.search(r"\b(?:missing|required|absent|no|not found)\b", error, re.I)
    ]
    if not missing_height:
        raise ValueError("Copy the missing-height batch's ValueError naming the absent height_cm field.")
    if not any(
        error not in missing_height and re.search(r"\b(?:weight_kg|height_cm|age)\b", error, re.I)
        for error in errors
    ):
        raise ValueError("Copy the bad-values batch's ValueError naming an out-of-bounds measurement.")


def _check_config(root: Path) -> None:
    evidence = _evidence(root, "02c config")
    counts = re.findall(r"(?im)^\s*High-risk patients[^:\n]*:\s*(\d+)\b", evidence)
    if len(counts) != 2:
        raise ValueError("Copy the High-risk patients summary for cutoff 30, then for 29.2.")
    for text, expected, cutoff in zip(counts, (14, 16), (30, 29.2)):
        if int(text) != expected:
            raise ValueError(f"Cutoff {cutoff} gave {text}. Expected {expected} rounded BMIs strictly above it.")


def _check_bmi(root: Path) -> None:
    evidence = _evidence(root, "03a BMI script")
    values = re.findall(r"\bPatient ([A-D])\b[^\n]*?\bBMI\b\s*[:=]?\s*(\d+(?:\.\d+)?)", evidence, re.I)
    for patient, expected in zip("ABCD", (23.5, 29.3, 20.3, 33.3)):
        results = [value for label, value in values if label.upper() == patient]
        if len(results) != 1:
            raise ValueError(f"Copy one BMI line for Patient {patient}. Found {len(results)}.")
        if not math.isclose(float(results[0]), expected, rel_tol=0, abs_tol=0.05):
            raise ValueError(f"Patient {patient} has BMI {results[0]}. Expected {expected}.")


def _check_queue(root: Path) -> None:
    rows = _csv_rows(root, "review_queue.csv", QUEUE_COLUMNS)
    expected = {
        patient_id: (int(glucose), int(age))
        for patient_id, glucose, age in (row.split(":") for row in ELIGIBLE_ROWS.split())
    }
    counts = Counter(row["patient_id"].upper() for row in rows)
    duplicates = sorted(patient_id for patient_id, count in counts.items() if count > 1)
    if "" in counts:
        raise ValueError("review_queue.csv: every row needs a patient_id.")
    if duplicates:
        raise ValueError(f"review_queue.csv: score each patient once. Repeated IDs: {', '.join(duplicates[:3])}.")
    missing = sorted(expected.keys() - counts.keys())
    extra = sorted(counts.keys() - expected.keys())
    if missing or extra:
        raise ValueError(
            "review_queue.csv: include every patient with glucose at least 100. "
            f"Missing ({len(missing)}): {', '.join(missing[:3]) or 'none'}. "
            f"Unexpected ({len(extra)}): {', '.join(extra[:3]) or 'none'}."
        )
    for row in rows:
        patient_id = row["patient_id"].upper()
        glucose, age = expected[patient_id]
        values = {
            "glucose_mg_dl": glucose,
            "age": age,
            "review_band": "priority_review" if glucose >= 126 else "review",
            "priority_score": round(glucose - 100 + age / 2, 1),
        }
        for field, expected_value in values.items():
            actual = row[field]
            if isinstance(expected_value, str):
                matches = actual.lower() == expected_value
            else:
                try:
                    matches = float(actual) == expected_value
                except ValueError:
                    matches = False
            if not matches:
                raise ValueError(f"review_queue.csv: {patient_id} has {field}={actual!r}. Expected {expected_value}.")


CHECKS = (
    ("setup: processed email", _check_email),
    ("logging: intake stages", _check_logging),
    ("validation: malformed batches", _check_validation),
    ("config: BMI cutoff", _check_config),
    ("debug script: four BMI values", _check_bmi),
    ("review queue: eligible patients and scores", _check_queue),
)


def _result(check, root: Path) -> tuple[str, str | None]:
    name, action = check
    try:
        action(root)
    except (ValueError, OSError, csv.Error) as error:
        return name, str(error)
    return name, None


def run_checks(submission_dir: Path) -> list[tuple[str, str | None]]:
    """Return one (check name, problem or None) pair for every course check."""
    return [_result(check, Path(submission_dir)) for check in CHECKS]
