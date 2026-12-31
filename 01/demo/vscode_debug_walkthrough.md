# Demo 3. Find where the follow-up report stops

Use the Python 3.13 environment from the [setup walkthrough](01_setup_resources.md). Open `01/demo` in VS Code and run the terminal commands there.

## Trace the notebook age filter

Open the [buggy notebook](03b_buggy_analysis.ipynb). Run setup and the intake cell, then click the left margin beside `older = patients.loc[patients["age"] > cutoff]`. Choose **Debug Cell** in the menu next to that cell's Run button. In the Debug Console, compare `repr(age)` with `repr(cutoff)`. P004's age is `'71'` and the cutoff is `65`. Continue to see the comparison raise `TypeError`. [VS Code notebook debugging](https://code.visualstudio.com/docs/datascience/jupyter-notebooks#_debug-cell)

![VS Code Debug Cell action beside the notebook cell](../media/debug_cell.png)

Open the [fixed notebook](03c_fixed_analysis.ipynb), restart its kernel, and Run All. It converts ages with `pd.to_numeric(..., errors="raise")` before filtering. Read `age_follow_up.csv` and compare its 10 unique IDs with the selected IDs. The file includes P004 at 71 and excludes P038 at 65. The notebook also verifies that malformed age text fails at conversion.

Compare the saved IDs with Friday's list. In `age_corrections.csv`, P009 joins at age 66 and P038 leaves at 65. Why would a check on row count alone miss this?

## Optional practice with the BMI calculator

Maya's batch check allows a 70 kg weight and a 1.75 m height. Can the calculator still produce the wrong BMI for those values?

```bash
uv run ruff check --select F821 03a_buggy_bmi.py
```

Ruff rule F821 reports the undefined name `catgory` before the script runs. Compare that finding with what you discover about the formula in the debugger.

Open [the buggy script](03a_buggy_bmi.py). Set a breakpoint inside `calculate_bmi` and debug the active file. Compare `weight / height` with `weight / height**2` in the Watch panel. The buggy script prints 40.0 first, then fails with `NameError` when it returns a misspelled variable.

Repair the category name in a copy of the buggy script. Remove the breakpoint, then right-click the margin next to `return bmi` and choose **Add Logpoint**. Use the message `computed BMI: {bmi}`. Debug the copy and check for three BMI lines in the Debug Console. [VS Code logpoints](https://code.visualstudio.com/docs/debugtest/debugging#_logpoints)

The copy now reaches `print_recommendations` and raises `IndexError`. Pause inside the loop and compare its last index with the valid positions 0 through 3. Check which category ID each line was supposed to use. The [fixed script](03a_fixed_bmi.py) prints each requested recommendation once.

```bash
uv run python 03a_buggy_bmi.py
uv run python 03a_fixed_bmi.py
uv run pytest test_03a_bmi.py -q
```

The first command intentionally fails. The fixed script prints a BMI of 22.9 for the first example, three BMI categories, and four recommendations. The [regression checks](test_03a_bmi.py) verify the formula, category boundaries, and recommendation order.
