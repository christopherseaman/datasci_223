# Assignment 01 checks

Run `python check_assignment.py` from the assignment folder or run the last cell in `03b_debug_notebook.ipynb`. Each check reports which saved result needs attention. GitHub Actions reads the same files. The checks use the supplied synthetic intake as their reference.

## Save the run evidence

Paste each output under its heading in [run_evidence.md](run_evidence.md). Code fences are optional.

| Heading | Output to copy |
| --- | --- |
| `## 02a logging` | The three `INFO:` lines for rows loaded, BMI calculation starting, and the count above 30. Leave out names and IDs. |
| `## 02b validation` | The final `ValueError:` line from each malformed intake run. The missing-height run names the absent field. The bad-values run names a measurement outside its bounds. |
| `## 02c config` | The `High-risk patients` summary line at cutoff 30, followed by the same line at cutoff 29.2. |
| `## 03a BMI script` | The four BMI lines printed by the repaired script, one per patient. |

## Completion contract

| Artifact | Complete when |
| --- | --- |
| `processed_email.txt` | The file contains one 64-character hexadecimal value. The instructor checks roster identity separately. |
| `run_evidence.md` | All four sections show the requested run results. Restore the supplied input path and YAML settings after collecting the output. |
| `review_queue.csv` | The five columns in the handout hold all 40 eligible patients, one row per patient, with the supplied measurements, correct bands, and scores. Row and column order are flexible. |

The checker reads these artifacts. A fresh Restart and Run All confirms that your notebook can recreate the queue.
