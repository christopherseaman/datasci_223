# Week 01 demo guide

## Demo 1. Reproduce the intake

Follow the [environment guide](01_setup_resources.md). Restart the notebook kernel and reproduce the 50-row intake snapshot. Compare the file path, measurement types, and first two rows.

## Demo 2. Decide which batches to release

Open the [unchecked notebook](02a_brittle_cleaning.ipynb) and the [checked notebook](02b_hardened_cleaning.ipynb) in VS Code or Jupyter. Start at the first cell of each notebook. Each downloads missing synthetic inputs. The checked notebook downloads its YAML settings when needed.

1. In the unchecked notebook, inspect the clean input and its BMI column. The missing-height input produces a `KeyError`. The 500 kg entry produces a BMI of 159.6.
2. In the checked notebook, watch a schema `ValueError` stop the missing-height input and a bounds `ValueError` stop the invalid measurements. The notebook catches both expected failures so it can report the decisions.
3. Use the final table to tell Maya which batch can feed her report. For the bad-values batch, report two invalid weights and 10 held rows.
4. Set `bmi_thresholds.overweight` in `02_config.yaml` to `29.2`. Restart and run the checked notebook. The log counts 16 rows strictly above 29.2. P001 sits on the cutoff and stays out. Restore the original cutoff of 30 and rerun for the original count of 14. The accepted batch still contains 50 rows.

### Keep a local credential out of the report

From `01/demo`, run `git check-ignore .env`. It should print `.env`. Use a local `.env` file with the line `INTAKE_API_TOKEN=example-only`. Keep any existing entries and use only the placeholder for the exercise.

```bash
python -m pip install python-dotenv
python -c 'import os; from dotenv import load_dotenv; load_dotenv(".env"); print(bool(os.getenv("INTAKE_API_TOKEN")))'
```

The command prints `True` when the token is available without showing its value. The report's BMI settings still come from `02_config.yaml`.

## Demo 3. Verify the repaired follow-up list

Follow the [debugging walkthrough](vscode_debug_walkthrough.md). Identify why the comparison stops on the accepted intake. Check that the fixed notebook saves 10 unique IDs. The BMI scripts show the same inspect, repair, and verify cycle for a calculation that returns a wrong number before it raises an error.
