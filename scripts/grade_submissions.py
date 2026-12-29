# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["polars==1.35.2", "numpy==2.2.6", "scipy==1.15.3", "scikit-learn==1.6.1", "Pillow>=10", "vl-convert-python==1.8.0"]
# ///
"""Grade DataSci 223 submissions with course checks, adapted from DataSci 217.

    uv run scripts/grade_submissions.py 02 --local /path/to/submission
    uv run scripts/grade_submissions.py 02 --fork owner/repository

Both options can repeat. With neither option, grade all direct forks of the
assignment repository configured in assignments.json. Run from a course clone.
Local directories use the folder name as the student identifier.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request


REPO = Path(__file__).resolve().parents[1]
ASSIGNMENTS_FILE = REPO / "assignments.json"
GRADE_TIMEOUT_SECONDS = 300
GIT_TIMEOUT_SECONDS = 600
GIT_ENVIRONMENT = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
LEADING_COLUMNS = ["github_user", "repository", "commit", "commit_date", "status", "score", "max_score", "checks"]
IDENTITY_COLUMNS = ["email", "last_name", "first_name"]


class SubmissionError(Exception):
    """A fork that could not be fetched or graded; reported, never scored."""


def checks_version(checks: Path) -> str:
    """This repository's commit, flagged when the checks directory differs from it."""
    commit = git("rev-parse", "--short", "HEAD", cwd=REPO)
    changed = git("status", "--porcelain", "--", str(checks.relative_to(REPO)), "scripts/check_assignment.py", cwd=REPO)
    return f"{commit}+local changes" if changed else commit


def github_token() -> str | None:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token or shutil.which("gh") is None:
        return token
    result = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=False)
    return result.stdout.strip() or None


def fork_listing_error(repository: str, error: urllib.error.HTTPError) -> str:
    if error.code == 404:
        return f"GitHub has no repository {repository}; check its entry in {ASSIGNMENTS_FILE.name}."
    if error.code == 401:
        return "GitHub rejected the token; unset GITHUB_TOKEN and GH_TOKEN or run `gh auth login` again."
    if error.code in (403, 429):
        return "GitHub refused to list forks, usually its rate limit; set GITHUB_TOKEN or run `gh auth login`."
    return f"GitHub answered {error.code} {error.reason} when listing forks of {repository}."


def list_forks(repository: str, token: str | None) -> list[dict]:
    """Every direct fork of `repository`, as {'user', 'repository', 'url'}."""
    forks, page = [], 1
    while True:
        request = urllib.request.Request(
            f"https://api.github.com/repos/{repository}/forks?per_page=100&page={page}",
            headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"},
        )
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                batch = json.load(response)
        except urllib.error.HTTPError as error:
            raise SystemExit(fork_listing_error(repository, error)) from None
        except urllib.error.URLError as error:
            raise SystemExit(f"Could not reach GitHub to list forks of {repository}: {error.reason}") from None
        if not batch:
            return sorted(forks, key=lambda fork: fork["user"].casefold())
        forks.extend(
            {"user": fork["owner"]["login"], "repository": fork["full_name"], "url": fork["clone_url"]}
            for fork in batch
        )
        page += 1


def named_fork(name: str) -> dict:
    """A fork given as GitHub's `user/repository`, or as any clone URL or path git accepts."""
    parts = name.split("/")
    if len(parts) == 2 and all(parts) and ":" not in name:
        return {"user": parts[0], "repository": name, "url": f"https://github.com/{name}.git"}
    tail = re.split(r"[/:]", name.rstrip("/").removesuffix(".git"))
    if len(tail) < 2 or not all(tail[-2:]):
        raise SystemExit(f"--fork {name!r} should look like github-user/repository or a clone URL")
    user, repository = tail[-2:]
    return {"user": user, "repository": f"{user}/{repository}", "url": name}


def same_remote(first: str, second: str) -> bool:
    """Whether two clone URLs name one repository, ignoring `.git`, a trailing slash, and case."""
    def key(url: str) -> str:
        return re.sub(r"(\.git)?/*$", "", url.strip()).casefold()
    return key(first) == key(second)


def printable(text: str) -> str:
    """Text safe to print and save, even when it quotes a file name that is not UTF-8."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def git(*arguments: str, cwd: Path | None = None) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=cwd, env=GIT_ENVIRONMENT, capture_output=True, text=True,
            errors="backslashreplace", timeout=GIT_TIMEOUT_SECONDS, check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise SubmissionError(f"git {arguments[0]} did not finish within {GIT_TIMEOUT_SECONDS} seconds") from error
    if result.returncode != 0:
        lines = (result.stderr or result.stdout).strip().splitlines() or ["no output"]
        reason = next((line for line in lines if line.startswith("fatal:")), lines[0])
        raise SubmissionError(f"git {arguments[0]} failed: {reason}")
    return result.stdout.strip()


def sync_clone(url: str, clone: Path) -> dict:
    """Clone the fork's default branch, or move an existing clean clone to its latest commit."""
    if not clone.exists():
        clone.parent.mkdir(parents=True, exist_ok=True)
        # Symlinks become plain files holding the link text, so a committed link
        # cannot point a check at another student's clone or anywhere else.
        git("clone", "--quiet", "--depth", "1", "--no-tags", "--config", "core.symlinks=false",
            "--", url, str(clone))
    else:
        if not (clone / ".git").is_dir():
            raise SubmissionError(f"{clone} exists but is not a clone; move it aside to grade this fork.")
        origin = git("config", "--get", "remote.origin.url", cwd=clone)
        if not same_remote(origin, url):
            raise SubmissionError(f"{clone} is a clone of {origin}, not {url}; move it aside to grade this fork.")
        if git("config", "--default", "true", "--get", "core.symlinks", cwd=clone) != "false":
            raise SubmissionError(f"{clone} was not cloned by this script; move it aside to grade this fork.")
        if git("status", "--porcelain", "--ignored", "--untracked-files=all", cwd=clone):
            raise SubmissionError(f"{clone} has local changes; move or stash them to regrade it.")
        git("fetch", "--quiet", "--depth", "1", "--no-tags", "origin", "HEAD", cwd=clone)
        git("checkout", "--quiet", "--detach", "FETCH_HEAD", cwd=clone)
    commit, committed = git("log", "-1", "--format=%H%x09%cI", cwd=clone).split("\t")
    return {"commit": commit, "commit_date": committed}


def grade(checks: Path, clone: Path) -> dict:
    """Run the trusted checker on the clone's committed files and return its JSON report."""
    command = [sys.executable, "-B", "-I", str(checks / "check_assignment.py"), str(clone), "--local-checks", "--json"]
    try:
        result = subprocess.run(
            command, cwd=checks, capture_output=True, text=True, errors="backslashreplace",
            timeout=GRADE_TIMEOUT_SECONDS, check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise SubmissionError(f"checker did not finish within {GRADE_TIMEOUT_SECONDS} seconds") from error
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise SubmissionError(f"checker crashed: {detail[-1] if detail else 'no output'}") from error
    if isinstance(report, dict) and "error" in report:
        raise SubmissionError(f"checker could not grade: {report['error']}")
    tests = report.get("tests") if isinstance(report, dict) else None
    if result.returncode not in (0, 1) or not tests or not all(isinstance(test, dict) for test in tests):
        raise SubmissionError(f"checker exited {result.returncode} without a usable report")
    return report


def grade_fork(fork: dict, checks: Path, destination: Path, version: str) -> dict:
    row = {"github_user": fork["user"], "repository": fork["repository"], "checks": version}
    try:
        if "local" in fork:
            clone = fork["local"]
            if not clone.is_dir() or clone.is_symlink():
                raise SubmissionError("Expected a submission directory.")
            for root, dirs, files in clone.walk():
                dirs[:] = [name for name in dirs if name not in (".venv", ".git")]
                if any((root / name).is_symlink() for name in files):
                    raise SubmissionError("Expected submission files without symbolic links.")
        else:
            clone = destination / fork["user"].casefold()
            row |= sync_clone(fork["url"], clone)
        report = grade(checks, clone)
    except SubmissionError as error:
        return row | {"status": "error", "details": printable(str(error))}
    failed = [f"{test['test-name']}: {test.get('detail') or 'failed'}" for test in report["tests"] if not test["passed"]]
    return row | {
        "status": "graded",
        "score": report["score"],
        "max_score": report["max-score"],
        **{f"test: {test['test-name']}": test["score"] for test in report["tests"]},
        "details": printable(" | ".join(failed)),
    }


def load_roster(path: Path) -> dict[str, dict]:
    """Read a private TSV mapping GitHub logins to LMS identities; blank logins are unmatched."""
    roster, emails = {}, set()
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if not {"github_user", *IDENTITY_COLUMNS}.issubset(reader.fieldnames or []):
                raise ValueError("expected TSV columns github_user, email, first_name, last_name")
            for line, row in enumerate(reader, 2):
                if None in row or any(row.get(key) is None for key in reader.fieldnames):
                    raise ValueError(f"row {line} has the wrong number of fields")
                identity = {key: row[key].strip() for key in IDENTITY_COLUMNS}
                email = identity["email"].casefold()
                user = row["github_user"].strip().casefold()
                exclude = row.get("exclude", "").strip().casefold()
                if exclude not in ("", "no", "yes"):
                    raise ValueError(f"row {line} exclude must be blank, no, or yes")
                if exclude == "yes" and not user:
                    raise ValueError(f"row {line} needs a GitHub login to exclude")
                if exclude != "yes" and (not identity["first_name"] or not identity["last_name"]):
                    raise ValueError(f"row {line} needs both names")
                if email and (email.count("@") != 1 or any(c.isspace() for c in email)):
                    raise ValueError(f"row {line} has an invalid email")
                if email and email in emails:
                    raise ValueError(f"row {line} repeats an email")
                if email:
                    emails.add(email)
                if user:
                    if user in roster:
                        raise ValueError(f"row {line} repeats a GitHub login")
                    roster[user] = identity | ({"exclude": True} if exclude == "yes" else {})
    except (OSError, UnicodeError, ValueError, csv.Error) as error:
        raise SystemExit(f"Could not read private roster {path}: {error}") from None
    return roster


def write_grades(row: dict, path: Path, roster: dict | None = None) -> dict:
    """Put one fork's result into grades.csv without disturbing any other row; return what was saved."""
    latest = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not set(LEADING_COLUMNS).issubset(reader.fieldnames or []):
                raise ValueError(f"Unrecognized grade file: {path}")
            for saved in reader:
                if None in saved or not saved["github_user"] or saved["github_user"].casefold() in latest:
                    raise ValueError(f"Invalid or repeated grade row in {path}")
                latest[saved["github_user"].casefold()] = {k: v for k, v in saved.items() if k is not None}
    previous = latest.get(row["github_user"].casefold(), {})
    if row["status"] == "error" and previous.get("score"):
        kept_from = previous.get("commit", "")[:7] or "local"
        row = previous | {"status": "error", "details": f"{row['details']} (score kept from commit {kept_from})"}
    else:
        # Columns a TA added, such as notes, stay; the script's own columns are replaced.
        added = {key: value for key, value in previous.items()
                 if key not in LEADING_COLUMNS and key != "details" and not key.startswith("test: ")}
        row = added | row
    latest[row["github_user"].casefold()] = row
    if roster is not None:
        for user, saved in latest.items():
            saved.update(roster.get(user, dict.fromkeys(IDENTITY_COLUMNS, "")))

    rows = sorted(latest.values(), key=lambda saved: saved["github_user"].casefold())
    keys = list(dict.fromkeys(key for saved in rows for key in saved))
    tests = [key for key in keys if key.startswith("test: ")]
    others = [key for key in keys if key not in LEADING_COLUMNS + IDENTITY_COLUMNS and key not in tests and key != "details"]
    with tempfile.NamedTemporaryFile("w", dir=path.parent, newline="", encoding="utf-8", delete=False) as handle:
        temporary = handle.name
        os.fchmod(handle.fileno(), 0o600)
        writer = csv.DictWriter(handle, fieldnames=LEADING_COLUMNS + tests + ["details"] + IDENTITY_COLUMNS + others)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assignment", help="assignment number")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--fork", action="append", help="GitHub user/repo or clone URL")
    selection.add_argument("--local", action="append", type=Path, help="offline submission directory")
    parser.add_argument("--dest", type=Path, help="directory for grades.csv and any clones")
    parser.add_argument("--roster", type=Path, help="private TSV with github_user, email, first_name, last_name")
    args = parser.parse_args(argv)

    number = args.assignment.zfill(2)
    assignments = json.loads(ASSIGNMENTS_FILE.read_text(encoding="utf-8"))["assignments"]
    assignment = next((item for item in assignments if item["number"] == number), None)
    if not assignment:
        parser.error(f"Unknown assignment {number}")
    checks = REPO / (assignment["source"] + "_checks")
    if args.local:
        forks = [{"user": path.name, "repository": str(path), "local": path}
                 for path in map(Path.absolute, args.local)]
    elif args.fork:
        forks = [named_fork(name) for name in args.fork]
    elif assignment.get("repository"):
        forks = list_forks(assignment["repository"], github_token())
    else:
        parser.error("Supply --local or --fork, or configure this week's repository in assignments.json.")
    seen = set()
    for fork in forks:
        user = fork["user"].casefold()
        if user in seen or user in ("", ".", "..") or Path(user).name != user:
            parser.error(f"Expected a unique student identifier, got {user!r}")
        seen.add(user)
    roster = load_roster(args.roster) if args.roster else {}
    excluded = {user for user, entry in roster.items() if entry.pop("exclude", False)}
    version = checks_version(checks)
    destination = (args.dest or REPO / "scratch" / number).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    grades = destination / "grades.csv"
    errors = 0
    for fork in forks:
        if fork["user"].casefold() in excluded:
            continue
        row = write_grades(grade_fork(fork, checks, destination, version), grades, roster or None)
        if row["status"] == "graded":
            print(f"{row['github_user']}: {row['score']}/{row['max_score']}")
        else:
            errors += 1
            print(f"{row['github_user']}: {row['details']}", file=sys.stderr)
    print(f"Results: {grades}")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
