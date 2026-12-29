---
permalink: false
eleventyExcludeFromCollections: true
---

# Week 08 instructor reference

From the course checkout, export the student package into a new directory.

```bash
python3 scripts/export_assignment.py 08 /tmp/datasci223-week08-student
```

Keep `student_model.py` with the instructor materials. For a verification run,
export to a separate directory. Replace the TODO function in that export's
`assignment.py` with `student_model` from this directory, including its
`import math`. Install the assignment requirements from the verification
directory, run `python assignment.py` to generate the trace, then run
`python3 check_assignment.py --local-checks`. Distribute the first export.
