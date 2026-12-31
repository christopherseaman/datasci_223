# Assignment 01 · The Case of the Forty Patients

> **Maya, clinic operations**
>
> I printed the draft before the lab called. Someone who should be on our list is missing. The draft has forty names, exactly the number the lab expected. Can you tell me which calls to change before I hand this to the team?

You have three intake files, the lab's release rules and a broken notebook. Verify the batch, repair the scoring code and send Maya the changes. The records, scores and cutoffs are synthetic programming examples.

## Get started

Fork the assignment repository from the course link. Clone **your fork**, open its folder in VS Code and run these commands in its terminal. Substitute your UCSF address in the second command.

```bash
uv sync --frozen
uv run python3 01_process_email.py your.email@ucsf.edu
```

Choose the project's `.venv` for both the interpreter and the notebook kernel. This week uses Python 3.13 and pandas 3.0.5. The email script saves a hash in `processed_email.txt`. Keep your address out of the notebook.

## Investigate

Work in [MYSTERY.ipynb](MYSTERY.ipynb). Leave the supplied CSVs and YAML intact.

1. **Can we trust the inputs?** Audit all three batches. Reproduce the lab's BMI counts from the released intake. Keep this cross-check separate from the glucose rule for calls.
2. **Can we trust the code?** Find three defects in the lab notebook. Trace a failing comparison, check who survives the filter and watch which records the loop visits.
3. **Who gets a different call?** Compare the saved queue with `draft_queue.csv`. Use the original glucose measurements to explain the changes to Maya.

The [lecture and demos](https://christopherseaman.github.io/datasci_223/01/) show the same checks on an age report. For extra debugger practice, [the optional BMI script](03a_debug_script.py) should produce four results starting with 23.5. It contains three bugs and is outside the grading checks.

## Submit before Lecture 02

Restart the kernel and **Run All**. The last cell checks your files. You can also run `python3 check_assignment.py` in the activated environment or `uv run python3 check_assignment.py` from the assignment folder. [CHECKS.md](CHECKS.md) describes each result.

Commit the edited notebook and its five saved results. Push to your fork and check the **Actions** tab for feedback.

```bash
git add MYSTERY.ipynb processed_email.txt batch_audit.csv cutoff_summary.csv review_queue.csv corrections.csv
git commit -m "Rebuild the lab queue and identify changed calls"
git push
```
