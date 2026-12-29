"""Grade the visible results of the Week 01 assignment."""

import re
from pathlib import Path
import shutil
import subprocess
import sys

from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError
import nbformat
import pandas as pd
import pytest
import yaml


BASE_DIR = Path(__file__).resolve().parents[2]
DATA = BASE_DIR / "data"


def run_notebook(filename, working_dir=BASE_DIR):
    notebook = nbformat.read(BASE_DIR / filename, as_version=4)
    return NotebookClient(
        notebook, timeout=30, resources={"metadata": {"path": str(working_dir)}}
    ).execute()


def notebook_streams(notebook):
    return "\n".join(
        output.text
        for cell in notebook.cells
        for output in cell.get("outputs", [])
        if output.output_type == "stream"
    )


def test_email_hash_format():
    path = BASE_DIR / "processed_email.txt"
    assert path.is_file(), "Run: python 01_process_email.py your.email@ucsf.edu"
    assert re.fullmatch(r"[0-9a-fA-F]{64}", path.read_text().strip()), (
        "processed_email.txt should contain a 64-character hexadecimal hash"
    )


def test_email_script_runs_without_replacing_submission(tmp_path):
    result = subprocess.run(
        [sys.executable, str(BASE_DIR / "01_process_email.py"), "test.student@ucsf.edu"],
        cwd=tmp_path, capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 0, result.stderr
    assert re.fullmatch(r"[0-9a-fA-F]{64}", (tmp_path / "processed_email.txt").read_text().strip())


def test_logging_reports_each_stage():
    notebook = run_notebook("02a_logging.ipynb")
    logs = "\n".join(line for line in notebook_streams(notebook).splitlines() if line.startswith("INFO:"))
    rows = pd.read_csv(DATA / "patient_intake.csv")
    bmi = (rows["weight_kg"] / (rows["height_cm"] / 100) ** 2).round(1)
    assert re.search(rf"(?im)^(?=.*\b{len(rows)}\b).*\b(?:load|read|import)\w*", logs), (
        "Log the number of rows loaded at INFO level"
    )
    assert re.search(r"(?im)^INFO:(?=.*\bBMI\b).*(?:calculat|comput)", logs), (
        "Log the start of the BMI calculation at INFO level"
    )
    count = (bmi > 30).sum()
    cutoff = (
        r"high[ -]risk|(?:above|over|greater than)\s+(?:the\s+)?(?:BMI|cutoff|threshold|30)"
        r"|BMI\s*(?:>|above|over)"
    )
    assert re.search(rf"(?im)^INFO:(?=.*\b{count}\b).*(?:{cutoff})", logs), (
        f"Log that {count} patients have rounded BMI values above the cutoff of 30 at INFO level."
    )
    assert not re.search(r"\bP\d{3}\b", logs), "Keep patient IDs out of the INFO messages"


def test_validation_accepts_clean_data():
    run_notebook("02b_validation.ipynb")


@pytest.mark.parametrize(
    ("field", "bad_row"),
    [
        ("height_cm", None),
        ("weight_kg", 0),
        ("height_cm", 1),
        ("age", 2),
    ],
)
def test_validation_identifies_the_failed_check(tmp_path, field, bad_row):
    data = tmp_path / "data"
    data.mkdir()
    target = data / "patient_intake.csv"
    if bad_row is None:
        shutil.copyfile(DATA / "patient_intake_missing_height.csv", target)
    else:
        records = pd.read_csv(DATA / "patient_intake_bad_values.csv")
        records.iloc[[bad_row]].to_csv(target, index=False)
    with pytest.raises(CellExecutionError) as error:
        run_notebook("02b_validation.ipynb", tmp_path)
        pytest.fail(f"02b_validation.ipynb must stop with a ValueError that names {field} when that field is missing or out of range.")
    assert error.value.ename == "ValueError"
    assert field in error.value.evalue, f"Name {field} in the validation error."


@pytest.mark.parametrize("change_config", [False, True], ids=["default", "changed"])
def test_config_controls_input_and_threshold(tmp_path, change_config):
    shutil.copytree(DATA, tmp_path / "data")
    config = yaml.safe_load((BASE_DIR / "config.yaml").read_text())
    if change_config:
        source = pd.read_csv(DATA / "patient_intake.csv").iloc[:12]
        config["data"]["input_file"] = "data/intake_subset.csv"
        source.to_csv(tmp_path / config["data"]["input_file"], index=False)
        first_bmi = source["weight_kg"].iloc[0] / (source["height_cm"].iloc[0] / 100) ** 2
        config["bmi_thresholds"]["overweight"] = round(float(first_bmi), 1)

    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    rows = pd.read_csv(tmp_path / config["data"]["input_file"])
    bmi = (rows["weight_kg"] / (rows["height_cm"] / 100) ** 2).round(1)
    expected = (bmi > config["bmi_thresholds"]["overweight"]).sum()

    output = notebook_streams(run_notebook("02c_config_driven.ipynb", tmp_path))
    count = re.search(r"(?im)^High-risk patients[^:\n]*:\s*(\d+)", output)
    assert count, "Print the high-risk patient count in the summary"
    assert int(count.group(1)) == expected, (
        f"The configured input has {expected} rounded BMI values strictly above "
        f"{config['bmi_thresholds']['overweight']}. The summary reported {count.group(1)}."
    )


def test_config_controls_bounds(tmp_path):
    shutil.copytree(DATA, tmp_path / "data")
    config = yaml.safe_load((BASE_DIR / "config.yaml").read_text())
    field = "weight_kg"
    config["bounds"][field]["max"] = 49
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    with pytest.raises(CellExecutionError) as error:
        run_notebook("02c_config_driven.ipynb", tmp_path)
        pytest.fail(f"02c_config_driven.ipynb must stop with a ValueError that names {field} when config.yaml lowers its max bound to 49.")
    assert error.value.ename == "ValueError"
    assert field in error.value.evalue


def test_debug_script_calculates_bmi_for_all_four_patients():
    result = subprocess.run(
        [sys.executable, str(BASE_DIR / "03a_debug_script.py")],
        cwd=BASE_DIR, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    rows = re.findall(r"(Patient [A-D])[^\n]*?\bBMI\b\s*:?\s*(\d+(?:\.\d+)?)", result.stdout)
    expected = {"Patient A": 23.5, "Patient B": 29.3, "Patient C": 20.3, "Patient D": 33.3}
    assert len(rows) == len(expected), "Print one BMI per patient, including Patient D"
    assert {name: float(value) for name, value in rows} == pytest.approx(expected, abs=0.05)


def assert_review_queue(path, intake, context):
    assert path.is_file(), f"{context}: Run All and save the complete review_queue.csv."
    try:
        actual = pd.read_csv(path, dtype={"patient_id": str})
    except pd.errors.EmptyDataError:
        pytest.fail(f"{context}: review_queue.csv is empty. Save the scored rows and their headers.")
    columns = {"patient_id", "glucose_mg_dl", "age", "review_band", "priority_score"}
    assert columns == set(actual.columns), (
        f"{context}: Expected the five handout columns. Found {list(actual.columns)}."
    )
    assert not actual["patient_id"].isna().any(), f"{context}: Every queue row needs a patient ID."
    duplicates = actual.loc[actual["patient_id"].duplicated(), "patient_id"].tolist()
    assert not duplicates, f"{context}: IDs {duplicates} appear twice. Score each selected row once."

    glucose = intake["fasting_glucose_mg_dl"]
    expected = intake.loc[glucose >= 100, ["patient_id", "age", "fasting_glucose_mg_dl"]].copy()
    expected = expected.rename(columns={"fasting_glucose_mg_dl": "glucose_mg_dl"})
    expected["review_band"] = "review"
    expected.loc[expected["glucose_mg_dl"] >= 126, "review_band"] = "priority_review"
    expected["priority_score"] = (expected["glucose_mg_dl"] - 100 + expected["age"] / 2).round(1)

    missing = sorted(set(expected["patient_id"]) - set(actual["patient_id"]))
    extra = sorted(set(actual["patient_id"]) - set(expected["patient_id"]))
    assert not (missing or extra), (
        f"{context}: Missing IDs {missing}. Unexpected IDs {extra}. "
        "Include every row at or above glucose 100."
    )

    actual = actual.set_index("patient_id")
    for row in expected.itertuples(index=False):
        for field in ("glucose_mg_dl", "age", "review_band", "priority_score"):
            found = actual.at[row.patient_id, field]
            value = getattr(row, field)
            assert found == value, f"{context}: {row.patient_id} has {field}={found}. Expected {value}."


def test_debug_notebook_recreates_the_review_queue(tmp_path):
    source = DATA / "patient_intake.csv"
    intake = pd.read_csv(source)
    report = "review_queue.csv"
    assert_review_queue(BASE_DIR / report, intake, "Submitted queue")

    alternate = intake.iloc[:5].assign(
        patient_id=["A014", "A013", "A011", "A012", "A015"],
        fasting_glucose_mg_dl=[126, 99, 125, 100, 127],
        age=[44, 65, 35, 50, 37],
    )
    for case, rows in [("Supplied intake", intake), ("Alternate intake", alternate)]:
        workspace = tmp_path / case
        data = workspace / "data"
        data.mkdir(parents=True)
        if case == "Supplied intake":
            shutil.copyfile(source, data / source.name)
        else:
            rows.to_csv(data / source.name, index=False)

        run_notebook("03b_debug_notebook.ipynb", workspace)
        assert_review_queue(workspace / report, rows, case)
