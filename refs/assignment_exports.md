# Export and grade weekly assignments

From the course checkout, export the handout to a new directory under an existing parent. Distribute that directory as the assignment repository. The course source folder also contains instructor files.

```bash
python3 scripts/export_assignment.py 08 /tmp/datasci223-week08-student
```

The [exporter](../scripts/export_assignment.py) copies the listed starter files, clears notebook outputs, and omits solutions. It stops if a required file is missing or the Week 03 mystery database already contains an answer. The SQL mystery keeps its original notebook and database. Its check instructions come from [Week 03’s course checks](../03/assignment_checks/CHECKS.md).

## Student feedback

`CHECKS.md` lists the files to save and commit. From the exported folder, run `python3 check_assignment.py` or use the final check cell where provided. The [push workflow](../scripts/assignment-tests.yml) runs the same command. The checker fetches the current rules from the course’s main branch and falls back to the bundled copy offline. Use `--local-checks` to test an unpublished export. Students can inspect all bundled fixtures, including the Week 05 reference labels.

## Instructor grading

The [instructor script](../scripts/grade_submissions.py) uses the course checkout’s rules in `NN/assignment_checks/` and reads saved results without running submitted code. For a local submission or one student fork, use the corresponding command below. Repeat the selection flag to grade several students.

```bash
uv run scripts/grade_submissions.py 08 --local /path/to/student
uv run scripts/grade_submissions.py 08 --fork owner/repository
```

To grade all direct forks, set the week’s `repository` in [assignments.json](../assignments.json) to its published `owner/repository`, then run `uv run scripts/grade_submissions.py 08`. The optional `--roster` takes a private tab-separated file with `github_user`, `email`, `first_name`, and `last_name`.

Keep `scratch/08/grades.csv` private. Each row records the checks and the submission revision for a fork. A weekly pass requires all checks. Review any row marked `error` before using its score. It can retain the last successful grade if an update fails. The script leaves local changes in a student clone untouched.
