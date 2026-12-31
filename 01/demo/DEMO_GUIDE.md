# Week 01 demo guide

Maya's clinic needs a follow-up list it can reproduce. Start each notebook at the top in Colab or use the [local VS Code setup](01_setup_resources.md). If Colab requests a restart after installing packages, restart and run from the top. The notebooks download missing synthetic inputs automatically.

## Demo 1. Why did the count change?

[Reproduce the intake in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/01/demo/01a_reproduce_intake.ipynb)

Record the file path, configuration, dimensions and measurement types. Compare ages strictly above 65 and 64. The same 50 rows give ten and eleven names respectively. Which record explains the change? Restart and reproduce both counts before moving on.

## Demo 2. Which batches can feed the report?

[Unchecked intake in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/01/demo/02a_brittle_cleaning.ipynb) · [Checked intake in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/01/demo/02b_hardened_cleaning.ipynb)

1. In the unchecked report, identify the file that raises a `KeyError` and the one that quietly produces a BMI of 159.6.
2. In the checked report, test reversed limits and see what happens when two headers clean up to the same name. Compare the batch decisions with the bar chart. Explain why two invalid weights put ten rows on hold.
3. Read `batch_audit.csv` and `cutoff_summary.csv`. Both counts use the same 50 released rows. Fourteen rounded BMIs exceed 30 and sixteen exceed 29.2. P001 equals 29.2. The category labels stay fixed when the reporting cutoff moves.

### Optional local check for a credential

In `01/demo`, run `git check-ignore .env`. Confirm it prints `.env` before adding `INTAKE_API_TOKEN=example-only` to a local `.env` file. Preserve any existing entries. Use only the placeholder here.

```bash
uv run python -c 'import os; from dotenv import load_dotenv; load_dotenv(".env"); print(bool(os.getenv("INTAKE_API_TOKEN")))'
```

The command prints `True` when the token is available without displaying its value.

## Demo 3. Would the same people get a call?

[VS Code walkthrough](vscode_debug_walkthrough.md) · [Broken report in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/01/demo/03b_buggy_analysis.ipynb) · [Repaired report in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/01/demo/03c_fixed_analysis.ipynb)

The broken report stops at a `TypeError` by design. Inspect the age and cutoff types. In the repair, test the boundary and malformed text, then compare `age_follow_up.csv` with `03_friday.csv`. Both files have ten unique IDs. Verify each row of `age_corrections.csv` against the intake.

The optional BMI scripts give another chance to catch a wrong answer that appears before a crash.
