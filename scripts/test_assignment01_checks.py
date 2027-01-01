"""Exercise the course's Week 01 rules against temporary CSV artifacts."""

import csv
import runpy
import tempfile
import unittest
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1] / "01"
RULES = runpy.run_path(str(WEEK / "assignment_checks" / "_value_checks.py"))


def read(name):
    with (WEEK / "assignment" / name).open(newline="") as source:
        return list(csv.DictReader(source))


class IntakeChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def save(self, name, headers, rows):
        with (self.root / name).open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(headers.split())
            writer.writerows(rows)

    def failures(self):
        results = RULES["run_checks"](self.root)
        self.assertEqual(len(results), 8)
        return {label: detail for label, detail in results if detail}

    def save_queue(self, queue):
        self.save("review_queue.csv", "age patient_id glucose_mg_dl priority_score review_band", queue)

    def complete(self):
        self.log = (
            "INFO: Loaded 50 rows from data/patient_intake.csv\n"
            "INFO:patient_intake_missing_height.csv, rows=8\n"
            "WARNING:patient_intake_missing_height.csv missing height_cm\n"
            " info : Read PATIENT_INTAKE_BAD_VALUES.CSV (12 rows)\n"
            "WARNING: Invalid age in patient_intake_bad_values.csv\n"
        )
        (self.root / "intake.log").write_text(self.log)
        self.audit = [
            ["patient_intake_bad_values.csv", "hold", "age", "out_of_bounds", "4.0", 12],
            ["patient_intake.csv", " RELEASE ", "", "OK", 0, 0],
            ["patient_intake_missing_height.csv", "hold", "height_cm", "missing_column", "", 8],
        ]
        self.audit_fields = "source decision field reason invalid_rows held_rows"
        self.save("batch_audit.csv", self.audit_fields, self.audit)
        intake = read("data/patient_intake.csv")
        bmis = [round(float(r["weight_kg"]) / (float(r["height_cm"]) / 100) ** 2, 1) for r in intake]
        self.save("cutoff_summary.csv", "count_above CUTOFF",
                  [(sum(bmi > limit for bmi in bmis), limit) for limit in (28.0, 30.0)])
        self.queue = []
        for row in reversed(intake):
            glucose, age = int(row["fasting_glucose_mg_dl"]), int(row["age"])
            if glucose >= 100:
                band = "PRIORITY_REVIEW" if glucose >= 126 else "review"
                self.queue.append([age, row["patient_id"].lower(), float(glucose), glucose - 100 + age / 2, band])
        self.save_queue(self.queue)
        self.save("corrections.csv", "action patient_id", [(" REMOVE ", "P008"), ("add", "p041")])

    def test_reference_matches_handout_and_equivalent_results_pass(self):
        self.assertEqual(RULES["DRAFT"], {r["patient_id"] for r in read("draft_queue.csv")})
        self.assertEqual(RULES["INTAKE"], {
            r["patient_id"]: (int(r["fasting_glucose_mg_dl"]), int(r["age"]))
            for r in read("data/patient_intake.csv")
        })
        self.complete()
        self.assertEqual(self.failures(), {})

    def test_age_checks_exercise_missing_text_and_inclusive_bounds(self):
        filename = "patient_intake_bad_values.csv"
        ages = [row["age"] for row in read("data/" + filename)]
        self.assertTrue({"", "unknown", "-1", "0", "110", "111"}.issubset(ages))
        invalid = sum(not age.isdecimal() or int(age) > 110 for age in ages)
        self.assertEqual(RULES["BATCHES"][filename][-2:], (invalid, len(ages)))

    def test_old_evidence_blank_queue_and_malformed_csv(self):
        (self.root / "processed_email.txt").write_text("a" * 64)
        (self.root / "run_evidence.md").write_text("INFO: 14 over 99\nValueError: age\n")
        self.assertEqual(len(self.failures()), 8)
        self.complete()
        self.save_queue([])
        self.assertIn("review queue: eligible IDs exactly once", self.failures())
        (self.root / "review_queue.csv").write_text('"unterminated')
        failures = self.failures()
        self.assertEqual(len(failures), 4)
        self.assertIn("review_queue.csv", failures["review queue: measurements"])

    def test_log_requires_whole_counts_fields_and_filenames_on_the_right_lines(self):
        self.complete()
        for old, new, hint in (
            ("50", "150", "INFO"),
            ("rows=8", "rows=18", "INFO"),
            ("patient_intake.csv", "patient_intake.csv.bak", "INFO"),
            ("age in", "stage in", "WARNING"),
            ("missing height_cm", "missing\nWARNING:height_cm", "WARNING"),
            ("WARNING:", "INFO:", "WARNING"),
        ):
            with self.subTest(new=new):
                (self.root / "intake.log").write_text(self.log.replace(old, new))
                failures = self.failures()
                self.assertEqual(list(failures), ["intake log: loads and warnings"])
                self.assertIn(hint, failures["intake log: loads and warnings"])

    def test_appended_logs_accept_retries_and_reject_patient_ids(self):
        self.complete()
        path = self.root / "intake.log"
        path.write_text(self.log.replace("50", "40") + self.log)
        self.assertEqual(self.failures(), {})
        path.write_text("DEBUG:Patient p061\n" + self.log)
        detail = self.failures()["intake log: loads and warnings"]
        self.assertIn("patient IDs", detail)
        self.assertNotIn("p061", detail)

    def test_unassessable_rows_stay_blank_and_corrections_are_unique(self):
        self.complete()
        self.audit[2][-2] = 0
        self.save("batch_audit.csv", self.audit_fields, self.audit)
        self.save("corrections.csv", "patient_id action",
                  [("P041", "add"), ("P041", "add"), ("P008", "remove")])
        failures = self.failures()
        self.assertIn("blank", failures["batch audit: release decisions"])
        self.assertIn("exactly once", failures["corrections: changes to draft"])

    def test_rejects_false_audit_and_relabelled_cutoffs(self):
        self.complete()
        self.audit[0][-2] = 12
        self.save("batch_audit.csv", self.audit_fields, self.audit)
        self.save("cutoff_summary.csv", "cutoff count_above", [(999, 14), (999, 20)])
        failures = self.failures()
        self.assertEqual(len(failures), 2)
        self.assertIn("invalid_rows", failures["batch audit: release decisions"])
        self.assertIn("28", failures["cutoff summary: rounded BMI counts"])

    def test_wrong_membership_with_consistent_corrections(self):
        self.complete()
        queue = [row for row in self.queue if row[1] != "p041"]
        queue.append([51, "p008", 99, 24.5, "review"])
        self.save_queue(queue)
        self.save("corrections.csv", "patient_id action", [])
        self.assertEqual(list(self.failures()), ["review queue: eligible IDs exactly once"])
        self.save_queue(queue + [queue[0]])
        self.assertIn("Repeated", self.failures()["review queue: eligible IDs exactly once"])

    def test_score_and_band_follow_a_transcribed_measurement(self):
        self.complete()
        self.queue[0] = [27, "P050", 126, 39.5, "priority_review"]
        self.save_queue(self.queue)
        self.assertEqual(list(self.failures()), ["review queue: measurements"])

    def test_separate_band_score_and_correction_failures(self):
        self.complete()
        self.queue[0][3:] = ["NaN", "priority_review"]
        self.save_queue(self.queue)
        self.save("corrections.csv", "patient_id action", [("P041", "remove"), ("P008", "add")])
        self.assertEqual(set(self.failures()), {
            "review queue: bands", "review queue: scores", "corrections: changes to draft"
        })


if __name__ == "__main__":
    unittest.main()
