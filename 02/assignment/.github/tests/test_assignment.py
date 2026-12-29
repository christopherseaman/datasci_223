"""Trace the released report back to the submitted evidence and source events."""

from datetime import datetime, timedelta
from pathlib import Path
import shutil
import subprocess
import sys

import polars as pl
from polars.testing import assert_series_equal
import pytest
import yaml


EVIDENCE_COLUMNS = [
    "site_id", "diagnosis_rows", "patients_seen", "diabetes_rows", "diabetes_patients",
]
REPORT_COLUMNS = [
    "site_id", "site_name", "site_type", "patients_seen",
    "diabetes_patients", "diabetes_prevalence",
]
REVIEW_COLUMNS = ["site_id", "diabetes_patients", "patients_seen"]
COUNT_FIXES = {
    "diagnosis_rows": "Filter ICD-10-CM events using the configured date before counting rows.",
    "patients_seen": "Count distinct patient IDs at the site named on each eligible event.",
    "diabetes_rows": "Count rows with the configured code prefix in the same eligible events.",
    "diabetes_patients": "Count distinct patients with the prefix at each site. Keep zero-case sites.",
    "site_name": "Join the site lookup by site_id.",
    "site_type": "Join the site lookup by site_id.",
    "diabetes_prevalence": "Divide diabetes_patients by patients_seen without rounding.",
}


def prepare_edge_case(source, target, config):
    data = config["data"]
    start = datetime.fromisoformat(data["start_date"]) + timedelta(days=1)
    data["start_date"] = start.date().isoformat()
    data["diabetes_prefix"] = "E13"
    config["processing"]["min_patients_per_site"] = 2
    config["outputs"] = {
        "dx_evidence_csv": "reports/edge_evidence.csv",
        "dx_summary_parquet": "reports/edge_prevalence.parquet",
        "dx_summary_csv": "reports/edge_prevalence.csv",
        "review_site_csv": "reports/edge_review.csv",
    }
    input_keys = ("patients_path", "icd10_path", "sites_path", "events_path")
    input_paths = {name: source / data[name] for name in input_keys}
    data.update({name: f"fixtures/{name}.parquet" for name in input_keys})
    (target / "fixtures").mkdir()

    for name in ("patients_path", "icd10_path"):
        shutil.copyfile(input_paths[name], target / data[name])
    sites = pl.read_parquet(input_paths["sites_path"]).head(4)
    sites.write_parquet(target / data["sites_path"])
    first, second, zero_cases, small = sites["site_id"]
    one, two, three, four, five, six, seven = pl.read_parquet(
        input_paths["patients_path"], columns=["patient_id"]
    )["patient_id"].head(7)

    on_cutoff = start.isoformat(timespec="seconds")
    before_cutoff = (start - timedelta(seconds=1)).isoformat(timespec="seconds")
    visits = [
        (one, first, on_cutoff, "ICD-10-CM", "E139"),
        (one, first, on_cutoff, "ICD-10-CM", "E139"),
        (two, first, on_cutoff, "ICD-10-CM", "I10"),
        (one, second, on_cutoff, "ICD-10-CM", "E139"),
        (three, second, on_cutoff, "ICD-10-CM", "I10"),
        (four, zero_cases, on_cutoff, "ICD-10-CM", "I10"),
        (five, zero_cases, on_cutoff, "ICD-10-CM", "E119"),
        (four, zero_cases, before_cutoff, "ICD-10-CM", "E139"),
        (seven, zero_cases, before_cutoff, "ICD-10-CM", "I10"),
        (six, zero_cases, on_cutoff, "HCPCS", "G0008"),
        (six, small, on_cutoff, "ICD-10-CM", "E139"),
    ]
    events = pl.DataFrame(
        visits, schema=["patient_id", "site_id", "event_ts", "record_type", "code"], orient="row"
    ).with_columns(pl.Series("event_id", [f"EVT-TEST-{i}" for i in range(len(visits))]))
    events.write_parquet(target / data["events_path"])


@pytest.fixture(scope="module", params=["generated", "edge cases"])
def submission(request, tmp_path_factory):
    source = Path.cwd()
    target = tmp_path_factory.mktemp("site_report")
    config = yaml.safe_load((source / "config.yaml").read_text())

    if request.param == "edge cases":
        prepare_edge_case(source, target, config)
    else:
        for name, filename in config["data"].items():
            if not name.endswith("_path"):
                continue
            path = target / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            assert (source / filename).is_file(), "Generate the small dataset before running pytest."
            shutil.copyfile(source / filename, path)

    (target / "config.yaml").write_text(yaml.safe_dump(config))
    shutil.copyfile(source / "assignment.ipynb", target / "assignment.ipynb")
    result = subprocess.run(
        [sys.executable, "-m", "nbconvert", "--execute", "--to", "notebook",
         "--output", "executed.ipynb", "assignment.ipynb"],
        cwd=target, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return target, config


@pytest.fixture(scope="module")
def evidence(submission):
    folder, config = submission
    events = (
        pl.read_parquet(folder / config["data"]["events_path"])
        .with_columns(pl.col("event_ts").str.to_datetime(strict=False))
        .filter(
            (pl.col("event_ts") >= datetime.fromisoformat(config["data"]["start_date"]))
            & (pl.col("record_type") == "ICD-10-CM")
        )
    )
    all_counts = events.group_by("site_id").agg(
        pl.len().alias("diagnosis_rows"),
        pl.col("patient_id").n_unique().alias("patients_seen"),
    )
    case_counts = (
        events.filter(pl.col("code").str.starts_with(config["data"]["diabetes_prefix"]))
        .group_by("site_id")
        .agg(pl.len().alias("diabetes_rows"), pl.col("patient_id").n_unique().alias("diabetes_patients"))
    )
    return all_counts.join(case_counts, on="site_id", how="left").with_columns(
        pl.col("diabetes_rows", "diabetes_patients").fill_null(0)
    ).sort("site_id")


def checked_table(submission, key, columns, reader, **kwargs):
    folder, config = submission
    path = folder / config["outputs"][key]
    assert path.is_file(), f"Missing {path.name}. Write it to the path in config.yaml."
    table = reader(path, **kwargs)
    assert set(table.columns) == set(columns), (
        f"{path.name} has columns {table.columns}; expected {columns}."
    )
    return table.select(columns).sort("site_id")


def check_values(actual, expected, artifact, site_fix):
    assert actual["site_id"].to_list() == expected["site_id"].to_list(), (
        f"{artifact} has site IDs {actual['site_id'].to_list()}; "
        f"expected {expected['site_id'].to_list()}. {site_fix}"
    )
    for name in expected.columns:
        if name == "site_id":
            continue
        try:
            assert_series_equal(actual[name], expected[name], check_dtypes=False, abs_tol=1e-6)
        except AssertionError as error:
            pytest.fail(
                f"{artifact} has different {name} values across these sites. "
                f"{COUNT_FIXES[name]}\n{error}", pytrace=False
            )


@pytest.fixture(scope="module")
def submitted_evidence(submission):
    return checked_table(submission, "dx_evidence_csv", EVIDENCE_COLUMNS, pl.read_csv)


def test_evidence_matches_source(submitted_evidence, evidence):
    check_values(
        submitted_evidence, evidence, "Evidence CSV",
        "Keep all sites with eligible events before the minimum.",
    )


@pytest.fixture(scope="module")
def report(submission):
    return checked_table(submission, "dx_summary_parquet", REPORT_COLUMNS, pl.read_parquet)


def test_parquet_report_follows_evidence(submission, submitted_evidence, report):
    folder, config = submission
    sites = pl.read_parquet(folder / config["data"]["sites_path"]).select(
        "site_id", "site_name", "site_type"
    )
    expected = (
        submitted_evidence.filter(
            pl.col("patients_seen") >= config["processing"]["min_patients_per_site"]
        )
        .join(sites, on="site_id", how="left")
        .with_columns(
            (pl.col("diabetes_patients") / pl.col("patients_seen")).alias("diabetes_prevalence")
        )
        .select(REPORT_COLUMNS)
    )
    check_values(
        report, expected, "Parquet report",
        "Apply the minimum to distinct patients seen and retain sites with zero cases.",
    )


def test_csv_matches_parquet(submission, report):
    table = checked_table(
        submission, "dx_summary_csv", REPORT_COLUMNS, pl.read_csv, schema_overrides=report.schema
    )
    check_values(table, report, "CSV report", "Write the same site rows to both formats.")


def test_review_site_follows_report(submission, report):
    choice = checked_table(submission, "review_site_csv", REVIEW_COLUMNS, pl.read_csv)
    expected = (
        report.sort(["diabetes_prevalence", "site_id"], descending=[True, False])
        .head(1)
        .select(REVIEW_COLUMNS)
    )
    check_values(
        choice, expected, "Review CSV",
        "Choose the highest unrounded fraction and break ties by ascending site_id.",
    )
