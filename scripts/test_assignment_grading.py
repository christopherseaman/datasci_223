"""Exercise the handout and instructor entry points without GitHub or student data."""

import csv
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import export_assignment
else:
    import export_assignment


ROOT = Path(__file__).resolve().parents[1]


class AssignmentGradingTest(unittest.TestCase):
    def test_exports_include_only_current_grading_files(self):
        entries = json.loads((ROOT / "assignments.json").read_text())["assignments"]
        self.assertEqual([entry["number"] for entry in entries], list(export_assignment.STUDENT_FILES))
        with tempfile.TemporaryDirectory() as tmp:
            for entry in entries:
                week = entry["number"]
                export = Path(tmp) / week
                export_assignment.export_assignment(week, export)
                course = ROOT / (entry["source"] + "_checks")
                config = json.loads((export / "checks.json").read_text())
                self.assertEqual(config["week"], week)
                self.assertEqual(config["ref"], entry.get("checks_ref", "main"))
                if week == "01":
                    for name in (".python-version", "pyproject.toml", "uv.lock", "draft_queue.csv", "config.yaml"):
                        self.assertTrue((export / name).is_file(), name)
                    self.assertEqual([p.name for p in export.glob("*.ipynb")], ["follow_up.ipynb"])
                    notebook = json.loads((export / "follow_up.ipynb").read_text())
                    for cell in notebook["cells"]:
                        if cell["cell_type"] == "code":
                            self.assertEqual(cell["outputs"], [])
                            self.assertIsNone(cell["execution_count"])
                    for name in ("intake.py", "follow_up.md"):
                        self.assertEqual((export / name).read_bytes(), (ROOT / entry["source"] / name).read_bytes())
                    for name in ("01_process_email.py", "03a_debug_script.py", "MYSTERY.md", "run_evidence.md",
                                 "intake.log", "batch_audit.csv", "cutoff_summary.csv", "review_queue.csv",
                                 "corrections.csv"):
                        self.assertFalse((export / name).exists(), name)
                else:
                    self.assertTrue((export / "requirements.txt").is_file())
                for name in ("check_assignment.py", *config["files"]):
                    self.assertFalse((export / name).is_symlink())
                    self.assertEqual((export / name).read_bytes(), (course / name).read_bytes())
                self.assertEqual([p.name for p in (export / ".github/workflows").iterdir()], ["tests.yml"])
                self.assertFalse((export / ".github/tests").exists())
                self.assertTrue((export / "CHECKS.md").is_file())
                self.assertFalse((export / "processed_email.txt").exists())

    def test_missing_update_and_untrusted_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "student"
            export_assignment.export_assignment("03", folder)
            env = dict(os.environ, DS223_CHECKS_URL=Path(tmp).as_uri(), DS223_LOCAL_CHECKS="")
            cmd = [sys.executable, "-I", "check_assignment.py", "--json"]
            blank = subprocess.run(cmd, cwd=folder, capture_output=True, env=env, check=False)
            self.assertEqual(blank.returncode, 1)
            self.assertEqual(json.loads(blank.stdout)["score"], 0)
            with sqlite3.connect(folder / "sql-murder-mystery.db") as db:
                db.execute("INSERT INTO solution VALUES (0, 'Congrats, you found the murderer!')")
            local = subprocess.check_output([*cmd, "--local-checks"], cwd=folder)
            self.assertEqual(json.loads(local)["score"], 1)
            for name in ("check_assignment.py", "_value_checks.py"):
                (folder / name).write_text('raise RuntimeError("Read course files only")')
            dest = Path(tmp) / "grades"
            subprocess.run([sys.executable, ROOT / "scripts/grade_submissions.py", "03",
                            "--local", ".", "--dest", dest], cwd=folder, capture_output=True, check=True)
            with (dest / "grades.csv").open() as handle:
                row, = csv.DictReader(handle)
            self.assertEqual((row["github_user"], row["status"], row["score"]), ("student", "graded", "1"))


if __name__ == "__main__":
    unittest.main()
