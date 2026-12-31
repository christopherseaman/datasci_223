"""Export one student assignment into a new local directory."""

import json
import shutil
import sqlite3
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_FILES = {
    "05": ("_reference_labels.npz",),
    "10": ("trusted_inputs/events.csv", "trusted_inputs/roster.csv", "trusted_inputs/timings.csv"),
    "11": ("trusted_holds.csv",),
}
STUDENT_FILES = {
    "01": (
        ".gitignore",
        ".python-version",
        "pyproject.toml",
        "uv.lock",
        "01_process_email.py",
        "03a_debug_script.py",
        "MYSTERY.ipynb",
        "MYSTERY.md",
        "draft_queue.csv",
        "config.yaml",
        "data/patient_intake.csv",
        "data/patient_intake_bad_values.csv",
        "data/patient_intake_missing_height.csv",
    ),
    "02": (
        ".gitignore",
        "TIPS.md",
        "assignment.ipynb",
        "assignment.md",
        "config.yaml",
        "generate_test_data.py",
        "refs/2026_DHS_Code_List_Addendum_12_01_2025.txt",
        "refs/icd10cm-order-2026.txt",
    ),
    "03": (
        ".gitignore",
        "CREDITS.md",
        "MYSTERY.ipynb",
        "schema.png",
        "sql-murder-mystery.db",
    ),
    "04": ("BOOK_REPORT.ipynb", "BOOK_REPORT.md", "red_headed_league.txt"),
    "05": (
        "assignment.ipynb",
        "assignment.md",
        "fashion_data/LICENSE",
        "fashion_data/README.md",
        "fashion_data/test.npz",
        "fashion_data/train.npz",
        "fashion_data/validation.npz",
        "helpers.py",
        "hints.md",
    ),
    "06": (
        ".gitignore",
        "assignment.ipynb",
        "assignment.md",
        "helpers.py",
        "hints.md",
    ),
    "07": (".gitignore", "assignment.ipynb", "assignment.md", "hints.md", "tickets.json"),
    "08": (".gitignore", "__init__.py", "assignment.py", "assignment.ipynb", "assignment.md", "harness.py", "hints.md"),
    "09": (".gitignore", "assignment.py"),
    "10": ("assignment.py", "inputs/events.csv", "inputs/roster.csv", "inputs/timings.csv"),
    "11": ("assignment.py", "data/holds.csv"),
}


def cleared_notebook(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    notebook["metadata"].pop("widgets", None)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            cell["metadata"].pop("execution", None)
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


def export_assignment(week, destination):
    entries = json.loads((ROOT / "assignments.json").read_text())["assignments"]
    entry = {item["number"]: item for item in entries}[week]
    assignment = ROOT / entry["source"]
    sources = [assignment / name for name in ("README.md", *STUDENT_FILES[week])]
    if "uv.lock" not in STUDENT_FILES[week]:
        sources.append(assignment / "requirements.txt")
    checks = assignment.with_name("assignment_checks")
    files = ("_value_checks.py", *REFERENCE_FILES.get(week, ()))
    # Preserve the original SQL mystery. Supply its grading instructions only in the export.
    grading = {
        "CHECKS.md": (checks if week == "03" else assignment) / "CHECKS.md",
        "check_assignment.py": ROOT / "scripts/check_assignment.py",
        ".github/workflows/tests.yml": ROOT / "scripts/assignment-tests.yml",
        **{name: checks / name for name in files},
    }
    requirements = checks / "requirements.txt"
    notebooks = {}
    for source in [*sources, *grading.values()]:
        if source.resolve() != source or not source.is_file():
            raise ValueError(f"Expected a regular student file: {source}")
        if source.suffix == ".ipynb":
            notebooks[source] = cleared_notebook(source)

    if week == "03":
        database = assignment / "sql-murder-mystery.db"
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
            if connection.execute("SELECT 1 FROM solution LIMIT 1").fetchone():
                raise ValueError(f"The starter database already contains a solution submission: {database}")

    manifest = {"week": week, "files": files, "ref": entry.get("checks_ref", "main")}
    destination.mkdir()
    for source in sources:
        target = destination / source.relative_to(assignment)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source in notebooks:
            target.write_text(notebooks[source], encoding="utf-8")
        else:
            shutil.copy2(source, target)
    for name, source in grading.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (destination / "checks.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (destination / "checks-requirements.txt").write_text(
        requirements.read_text(encoding="utf-8") if requirements.exists() else "", encoding="utf-8"
    )
    return len(sources) + len(grading) + 2


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("week", choices=STUDENT_FILES)
    parser.add_argument("destination", type=Path, help="new directory under an existing parent")
    args = parser.parse_args()

    try:
        count = export_assignment(args.week, args.destination)
    except (OSError, ValueError, KeyError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Exported {count} student files to {args.destination}")


if __name__ == "__main__":
    main()
