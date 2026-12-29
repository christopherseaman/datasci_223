# Reminder experiment demos

Open a notebook from its break in the lecture, or select a Python 3.12 Jupyter kernel in VS Code and run its cells from the top. Each notebook installs its dependencies and generates a reproducible fictional release. No credentials or files from an earlier demo are needed.

| Notebook | What to check before moving on |
| --- | --- |
| [Design and test selection](01_design.ipynb) | Compare patient mix under voluntary and random assignment. Decide which timing measurements belong in a pair. |
| [Roster and follow-up](02_followup.ipynb) | Verify that repeated events and a change of delivery version leave the original randomized denominator intact. Compare open windows at two cutoffs. |
| [Fixed-horizon decision](03_decision.ipynb) | Read the observed interval against zero and the three-point target, then compare false positives with one and two looks. |

Edit the paired Markdown source to change a notebook. For example, run `jupytext --to notebook 01_design.md` in this directory and execute the resulting notebook to refresh its figures.
