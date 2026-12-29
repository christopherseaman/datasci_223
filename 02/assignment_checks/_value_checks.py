"""Compare the four saved Assignment 02 tables with the course release."""

import csv
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path

import polars as pl


EVIDENCE = "outputs/site_dx_evidence.csv"
PARQUET = "outputs/site_dx_prevalence.parquet"
CSV = "outputs/site_dx_prevalence.csv"
REVIEW = "outputs/site_dx_review.csv"
MINIMUM = 5
EVIDENCE_COUNTS = ("diagnosis_rows", "patients_seen", "diabetes_rows", "diabetes_patients")
PATIENT_COUNTS = ("patients_seen", "diabetes_patients")
SITE_LABELS = ("site_name", "site_type")
FRACTION = "diabetes_prevalence"
REPORT_VALUES = (*SITE_LABELS, *PATIENT_COUNTS, FRACTION)

# Small release, seed 42, date 2023-01-01, prefix E11. Columns follow EVIDENCE_COUNTS and SITE_LABELS.
REFERENCE = {
    "SITE-001": (37812, 3655, 1224, 1224, "North Shannonbury Regional Hospital", "Regional Hospital"),
    "SITE-002": (60226, 5846, 1821, 1821, "Lake Edwin Regional Hospital", "Regional Hospital"),
    "SITE-003": (29001, 2809, 612, 612, "New Eileenton Community Clinic", "Community Clinic"),
    "SITE-004": (28858, 2818, 489, 489, "East Nicolashaven Community Clinic", "Community Clinic"),
    "SITE-005": (22108, 2161, 815, 815, "New Leonardside Specialty Center", "Specialty Center"),
    "SITE-006": (38474, 3724, 1404, 1404, "South Priscilla Regional Hospital", "Regional Hospital"),
    "SITE-007": (15581, 1514, 548, 548, "Port Jeremychester Community Clinic", "Community Clinic"),
    "SITE-008": (25504, 2473, 302, 302, "Jeffborough Community Clinic", "Community Clinic"),
}
SOURCE = {site: dict(zip((*EVIDENCE_COUNTS, *SITE_LABELS), values)) for site, values in REFERENCE.items()}


@dataclass
class Table:
    columns: list[str]
    rows: dict[str, dict]


def _header(value: str) -> str:
    return "_".join(value.strip().casefold().split())


def _load(root: Path, filename: str) -> Table | str:
    path = root / filename
    try:
        if not path.resolve().is_relative_to(root) or not path.is_file():
            return f"Save {filename} inside the assignment folder and commit it."
        if path.suffix == ".parquet":
            frame = pl.read_parquet(path)
            header, rows = frame.columns, list(frame.iter_rows())
        else:
            with path.open(encoding="utf-8-sig", newline="") as source:
                first = source.readline()
                delimiter = next(
                    (mark for mark in (",", "\t", ";")
                     if "site_id" in map(_header, next(csv.reader([first], delimiter=mark)))),
                    ",",
                )
                source.seek(0)
                records = csv.reader(source, delimiter=delimiter, strict=True)
                header, rows = next(records, []), list(records)
    except (OSError, RuntimeError, ValueError, csv.Error, pl.exceptions.PolarsError):
        return f"Rewrite {filename} as a readable {path.suffix[1:].upper()} table."

    columns = [_header(value) for value in header]
    if "site_id" not in columns or len(set(columns)) != len(columns):
        return f"Give {filename} unique column names and include site_id."
    keyed = {}
    for row in rows:
        if not row:
            continue
        if len(row) != len(columns):
            return f"Give each row in {filename} one cell per column."
        record = dict(zip(columns, row))
        site = str(record["site_id"] or "").strip().upper()
        if not site or site in keyed:
            return f"Give {filename} one row per site_id with no blank site IDs."
        keyed[site] = record
    return Table(columns, keyed)


def _value(column: str, raw):
    if column in SITE_LABELS:
        return " ".join(raw.casefold().split()) if isinstance(raw, str) else None
    try:
        number = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if isinstance(raw, bool) or not isfinite(number) or number < 0:
        return None
    if column == FRACTION:
        return number
    return int(number) if number.is_integer() else None


def _compare_values(table: Table, expected: dict, columns: tuple[str, ...], hint: str) -> str | None:
    missing = [column for column in columns if column not in table.columns]
    if missing:
        return f"Add these columns: {', '.join(missing)}. {hint}"
    differences = []
    for column in columns:
        sites = []
        for site in sorted(table.rows.keys() & expected.keys()):
            if column not in expected[site]:
                continue
            actual = _value(column, table.rows[site][column])
            target = _value(column, expected[site][column])
            if column == FRACTION and actual is not None and target is not None:
                agrees = isclose(actual, target, rel_tol=0, abs_tol=1e-6)
            else:
                agrees = actual is not None and actual == target
            if not agrees:
                sites.append(site)
        if sites:
            differences.append(f"{column} at {', '.join(sites[:8])}")
    return f"Check {' and '.join(differences)}. {hint}" if differences else None


def _compare_sites(table: Table, expected: dict, hint: str) -> str | None:
    differences = []
    missing = sorted(expected.keys() - table.rows.keys())
    extra = sorted(table.rows.keys() - expected.keys())
    if missing:
        differences.append(f"missing {', '.join(missing[:8])}")
    if extra:
        differences.append(f"unexpected {', '.join(extra[:8])}")
    return f"Site IDs are {' and '.join(differences)}. {hint}" if differences else None


def _report_expected(evidence: Table | str) -> dict:
    records = evidence.rows if isinstance(evidence, Table) else SOURCE
    report = {}
    for site, row in records.items():
        reference = SOURCE.get(site, {})
        counts = {column: _value(column, row.get(column)) for column in PATIENT_COUNTS}
        for column, value in counts.items():
            if value is None and column in reference:
                counts[column] = reference[column]
        patients, cases = (counts[column] for column in PATIENT_COUNTS)
        if patients is not None and patients >= MINIMUM:
            values = {column: reference[column] for column in SITE_LABELS if column in reference}
            values.update({column: value for column, value in counts.items() if value is not None})
            if cases is not None:
                values[FRACTION] = cases / patients
            report[site] = values
    return report


def _report_values(table: Table | str, expected: dict) -> dict:
    if isinstance(table, str):
        return expected
    values = {}
    for site, row in table.rows.items():
        parsed = {column: _value(column, row.get(column)) for column in REPORT_VALUES}
        values[site] = expected.get(site, {}) | {
            column: value for column, value in parsed.items() if value is not None
        }
    return values


def _fractions_from_report(table: Table, expected: dict) -> dict:
    fractions = {}
    for site, row in _report_values(table, expected).items():
        patients = row.get("patients_seen")
        cases = row.get("diabetes_patients")
        if patients and cases is not None:
            fractions[site] = {FRACTION: cases / patients}
    return fractions


def run_checks(submission_dir: Path) -> list[tuple[str, str | None]]:
    """Return check names and actionable diagnostics for saved artifacts."""
    root = Path(submission_dir).resolve()
    evidence, parquet, csv_report, review = (_load(root, path) for path in (EVIDENCE, PARQUET, CSV, REVIEW))
    expected = _report_expected(evidence)
    report = _report_values(parquet, expected)
    results = []

    def check(name, table, compare):
        results.append((name, table if isinstance(table, str) else compare(table)))

    check("evidence: sites", evidence, lambda table: _compare_sites(
        table, SOURCE, "Include every site with eligible ICD-10-CM events before the minimum."
    ))
    evidence_checks = (
        ("diagnosis rows", "diagnosis_rows", "Count diagnosis rows after the date and record type filters."),
        ("patients seen", "patients_seen", "Count distinct patients at the site recorded on each event."),
        ("matching rows", "diabetes_rows", "Count eligible diagnosis rows matching the configured prefix."),
        ("matching patients", "diabetes_patients", "Count distinct patients with a matching diagnosis at each site."),
    )
    for label, column, hint in evidence_checks:
        check(f"evidence: {label}", evidence, lambda table: _compare_values(table, SOURCE, (column,), hint))

    check("Parquet report: sites and labels", parquet, lambda table: (
        _compare_sites(table, expected, "Keep sites at or above the minimum, including sites with zero matches.")
        or _compare_values(table, expected, SITE_LABELS, "Join the site lookup by site_id.")
    ))
    check("Parquet report: patient counts", parquet, lambda table: _compare_values(
        table, expected, PATIENT_COUNTS, "Carry both patient counts through from your evidence CSV."
    ))
    check("Parquet report: fractions", parquet, lambda table: _compare_values(
        table, _fractions_from_report(table, expected), (FRACTION,),
        "Divide the matching patient count by patients_seen and save the unrounded fraction."
    ))
    check("CSV report: matches Parquet", csv_report, lambda table: (
        _compare_sites(table, report, "Write the same sites to both report files.")
        or _compare_values(table, report, REPORT_VALUES, "Write the same values to both report files.")
    ))

    candidates = {site: row for site, row in (report or expected).items() if FRACTION in row}
    winner = min(candidates, key=lambda site: (-candidates[site][FRACTION], site), default=None)
    choice = {} if winner is None else {winner: candidates[winner]}
    check("review: selected site and counts", review, lambda table: (
        _compare_sites(table, choice, "Choose the greatest unrounded fraction and use ascending site_id for ties.")
        or _compare_values(table, choice, PATIENT_COUNTS, "Save both patient counts from the chosen report row.")
    ))
    return results
