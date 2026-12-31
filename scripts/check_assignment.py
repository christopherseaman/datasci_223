"""Check saved DataSci 223 artifacts from a notebook, terminal, or course grader."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import tempfile
import urllib.request
from pathlib import Path

# In the course tree this launcher is shared by all weeks. Exported handouts
# carry a regular copy beside the corresponding rules and trusted fixtures.
HERE = Path(__file__).absolute().parent
COURSE = "https://raw.githubusercontent.com/christopherseaman/datasci_223"


def load_rules(folder):
    return runpy.run_path(str(folder / "_value_checks.py"))["run_checks"]


def grade_submission(submission_dir, checks):
    """Match DataSci 217's report fields. Each homework check is one pass/fail result."""
    tests = []
    for name, detail in checks(Path(submission_dir)):
        passed = detail is None
        tests.append({"test-name": name, "passed": passed, "score": int(passed),
                      "max-score": 1, "detail": detail or ""})
    if not tests or len({test["test-name"] for test in tests}) != len(tests):
        raise ValueError("Expected a nonempty set of distinct assignment checks.")
    return {"schema": "datasci223/grading-result/v1", "score": sum(t["score"] for t in tests),
            "max-score": len(tests), "tests": tests}


def report(submission_dir, local=False):
    manifest = HERE / "checks.json"
    if not manifest.exists():
        folder = HERE if (HERE / "_value_checks.py").is_file() else HERE.with_name("assignment_checks")
        return grade_submission(submission_dir, load_rules(folder)), "Local checks."
    if not local and not os.getenv("DS223_LOCAL_CHECKS"):
        config = json.loads(manifest.read_text(encoding="utf-8"))
        base = f"{COURSE}/{config.get('ref', 'main')}/{config['week']}/assignment_checks"
        url = os.getenv("DS223_CHECKS_URL", base)
        # The temporary set stays separate from student work. Check that all
        # files work together before relying on the new rules.
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            try:
                for name in config["files"]:
                    target = stage / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with urllib.request.urlopen(f"{url}/{name}", timeout=5) as src:
                        target.write_bytes(src.read())
                checks = load_rules(stage)
                empty = stage / "empty"
                empty.mkdir()
                if grade_submission(empty, checks)["score"]:
                    raise ValueError("Empty work passed a check.")
            except Exception as exc:
                note = f"Using bundled checks. Latest checks unavailable ({exc})."
            else:
                return grade_submission(submission_dir, checks), "Latest course checks."
    else:
        note = "Bundled checks."
    return grade_submission(submission_dir, load_rules(HERE)), note


def run_checks(submission_dir=HERE, *, local=False):
    """Print feedback in the last notebook cell and return the same report as --json."""
    result, note = report(submission_dir, local)
    print(note)
    seen = set()
    for test in result["tests"]:
        detail = test["detail"]
        label = "PASS" if test["passed"] else "FIX "
        repeat = " (same fix as above)" if detail in seen else ""
        print(f"[{label}] {test['test-name']}{repeat}")
        if detail and detail not in seen:
            print(f"       {detail}")
            seen.add(detail)
    print(f"Checks passed: {result['score']}/{result['max-score']}")
    if seen:
        print(f"Left to fix: {len(seen)} {'issue' if len(seen) == 1 else 'issues'}.")
    else:
        print("All checks passed.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission_dir", nargs="?", type=Path, default=HERE)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--local-checks", action="store_true", help="use the supplied checks offline")
    args = parser.parse_args()
    if not args.submission_dir.is_dir():
        parser.error(f"No submission directory at {args.submission_dir}")
    if args.json:
        result, _ = report(args.submission_dir, args.local_checks)
        print(json.dumps(result, allow_nan=False))
    else:
        result = run_checks(args.submission_dir, local=args.local_checks)
    return int(result["score"] != result["max-score"])


if __name__ == "__main__":
    raise SystemExit(main())
