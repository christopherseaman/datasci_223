# Assignment 01 · Patient intake and lab review

Maya's clinic receives three intake files and a draft call list. Your script will decide which file the clinic can use. Your notebook will build the lab review queue and show Maya which calls to change. All records and rules are synthetic.

## Setup

Fork the assignment repository, clone your fork and open its folder in VS Code. Run `uv sync --frozen` in the terminal. Choose the project's `.venv` for both the Python interpreter and notebook kernel. The project uses Python 3.13 and pandas 3.0.5.

Keep the supplied CSVs unchanged. The [lecture and demos](https://christopherseaman.github.io/datasci_223/01/) cover the tools and [CHECKS.md](CHECKS.md) gives the file formats.

## 1. Build the intake checks

Complete [intake.py](intake.py). The first run stops at a `NotImplementedError`. Replace each placeholder with your own code.

1. **Load the settings.** Write `load_config(path)` using `yaml.safe_load`. Replace the hardcoded input path and cutoff list in `main` with lookups in [config.yaml](config.yaml). Start with the supplied cutoff of 30.
2. **Configure logging.** Use `logging.basicConfig` to send INFO and higher levels to `intake.log`. Use the format `%(levelname)s:%(message)s`. Log each filename and row count at INFO when the file loads. Keep names and patient IDs out of the log.
3. **Write both validation functions.** In `require_column`, raise `ValueError` naming a missing field. In `count_invalid`, count missing, nonnumeric and out of range values. Both limits are inclusive.
4. **Handle invalid batches.** In `audit_batch`, raise `ValueError` naming the field when its invalid count is positive. Catch `ValueError` around the two validation loops. Log the filename and error at WARNING, return a hold decision and let the script continue with the next file. Let unexpected errors surface.

Run the script from the assignment folder.

```bash
uv run python3 intake.py
```

Inspect `intake.log` and `batch_audit.csv` before debugging the summary. One batch should pass. A missing field and invalid values should give different reasons for holding the other two.

<details>
<summary>Hints for the validation functions</summary>

- `pd.to_numeric(values, errors="coerce")` turns unparseable values into missing values. Combine `.isna()` with an inverted `.between()` check.
- The loop sets `field` and `reason` before each check. In the exception handler, combine those values and `invalid_rows` with the supplied `hold` dictionary, as in Demo 2b.

</details>

## 2. Debug the script

The supplied `summarize_bmi` function has three defects. Use a breakpoint in VS Code and inspect the columns, intermediate values and loop in **Variables** or **Watch**.

- BMI uses kilograms and metres. Round to one decimal before counting values strictly above each cutoff.
- First reproduce the lab's reference count of 14 above 30 in the 50 released rows.
- Now change only `report_cutoffs` in YAML to `[30, 28]`. Rerun the script. Expect one row per cutoff in `cutoff_summary.csv`.
- Two rounded BMIs equal 28. Check whether the report counts them. Leave both cutoffs in YAML for submission.

## 3. Debug the notebook

Open [follow_up.ipynb](follow_up.ipynb) with the same environment. Use **Debug Cell** to repair the glucose comparison, the selection filter and the scoring loop. Write a small regression test that fails on the original filter and passes after your repair.

Save the full queue and compare it with `draft_queue.csv`. Both lists have forty IDs. If counting to forty were enough, this would be a much shorter assignment.

## Submit before Lecture 02

Run the script again, restart the notebook kernel and **Run All**. Review the last cell or run `python3 check_assignment.py` in the activated environment. From an unactivated terminal, use `uv run python3 check_assignment.py`.

Commit the script, configuration, notebook and five saved results. Push to your fork and check **Actions** for feedback.

```bash
git add intake.py config.yaml follow_up.ipynb intake.log batch_audit.csv cutoff_summary.csv review_queue.csv corrections.csv
git commit -m "Validate intake batches and prepare the lab review queue"
git push
```
