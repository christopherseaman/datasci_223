# 01: Defensive Programming and Debugging 🐛

## Links & Self-Guided Review

- [A Debugging Manifesto (PDF)](media/Debugging-Manifesto.pdf) by @omarieclaire, @b0rk and @innerloop.press
- [The Debugging Book](https://www.debuggingbook.org/) by Andreas Zeller
- [Debugging Python in VS Code](https://code.visualstudio.com/docs/python/debugging)
- [Ruff](https://docs.astral.sh/ruff/) and [pytest](https://docs.pytest.org/en/stable/getting-started.html)
- [BONUS: local projects, launch settings and the terminal debugger](BONUS.md)

<details>
<summary>DataSci 217 refreshers and student resources</summary>

- [GitHub Student Developer Pack](https://education.github.com/pack)
- [DS-217 Lecture 01](https://www.notion.so/01-Python-the-Command-Line-and-VS-Code-271d9fdd1a1a805784e1fe68dc985696?pvs=21)
- [Markdown Tutorial](https://www.markdownguide.org/basic-syntax/)
- [Markdown Cheat Sheet](https://www.markdownguide.org/cheat-sheet/)
- [Shell Basics](https://swcarpentry.github.io/shell-novice/)
- [Exercism Python Basics](https://exercism.org/tracks/python)
- [GitHub Hello World](https://docs.github.com/en/get-started/start-your-journey/hello-world)

</details>

## Ripped from the Headlines

- [Anthropic forbids Claude from being used to conjure hostile math](https://www.theregister.com/ai-and-ml/2026/12/08/anthropic-forbids-claude-from-being-used-to-conjure-hostile-math/5315434)
- [Working with clay](https://brittany-ellich.offprint.app/a/3mypjxxufes23-working-with-clay)

![Emilia compares the cost of maintaining “free” code to caring for a free puppy.](media/free_as_in_a_puppy.png)

## But First, A Blast from the Past

### Carryovers from DataSci-217

Reproducing a bug often requires the same data, settings, Python environment and notebook state.

#### Reference: DS-217 carryovers

| Topic         | What to reuse                       |
| ------------- | ----------------------------------- |
| Python basics | Inspect the inputs and return value of a function |
| Git hygiene   | Compare the code and settings with a working version |
| Markdown      | Record the command, expected result and actual error |

#### Code Snippet: Compare changes in Git

```bash
git status --short
git diff
git diff --staged
```

`git diff` shows unstaged edits. Add `--staged` to see the next commit. If the previous commit worked, compare settings with `git diff HEAD~1 -- config.yaml`.

### Command line quick hits

Relative paths start at the working directory. Terminals and notebooks can start in different folders.

| Working directory | Where `data/patient_intake.csv` points |
| --- | --- |
| `/course` | `/course/data/patient_intake.csv` |
| `/course/01` | `/course/01/data/patient_intake.csv` |

Both files can exist. Reading the wrong one produces no `FileNotFoundError`.

#### Code Snippet: Resolve a relative path

```python
from pathlib import Path

print(Path.cwd())
print(Path("data/patient_intake.csv").resolve())
```

<details>
<summary>Shell commands for finding and moving files</summary>

#### Reference: Workflow commands

| Command          | Purpose                   |
| ---------------- | ------------------------- |
| `pwd`            | Show current directory    |
| `ls -la`         | List files (long, hidden) |
| `cd <path>`      | Change directory          |
| `cp <src> <dst>` | Copy files                |
| `mv <src> <dst>` | Move/rename               |
| `rm <file>`      | Remove file (careful)     |

#### Code Snippet: Shell basics

```bash
pwd
ls -la
cd 01
```

</details>

### Workflow: local VS Code, Colab or Codespaces

![Python import tips](media/python_import.webp)

- **Local VS Code**. Select the project's `.venv` for scripts and separately for the notebook kernel.
- **Colab**. Use the notebook's setup cell in the hosted Python runtime.
- **Codespaces**. A remote workspace has its own interpreter and files.

Local projects follow DataSci 217 with **Python 3.13**, **pandas 3.0.5** and [uv](https://docs.astral.sh/uv/guides/projects/). A virtual environment isolates packages. Check [UCSF storage guidance](https://secureresearch.ucsf.edu/ucsf-data-storage-research) before working with protected health information (PHI).

> [!WARNING]
> Beware of Symantec Firewall and WSL, they do **NOT** like each other.

#### Reference Card: A local uv project

| Command | Task |
| --- | --- |
| `uv sync` | Recreate the environment from `pyproject.toml` and `uv.lock` in the project directory |
| `uv add pyyaml python-dotenv` | Add dependencies to the project |
| `uv add --dev ruff pytest` | Add development tools |
| `uv run python3 intake.py` | Run a script in the project environment |
| `source .venv/bin/activate` | Activate manually in Bash on macOS, Linux or WSL |
| `.\.venv\Scripts\Activate.ps1` | Activate manually in Windows PowerShell |

#### Code Snippet: Identify the Python interpreter

The terminal and notebook kernel can use different interpreters and packages.

```bash
uv run python3 -c "import sys, pandas as pd; print(sys.executable, sys.version.split()[0], pd.__version__)"
```

Compare that Python path with `sys.executable` in the notebook after `import sys`. Check the kernel before installing pandas for the third time.

### Notebook hygiene and reproducibility

Deleting a cell leaves its variables in the running kernel. Save the failing call, traceback and a safe description of the input before restarting.

#### Reference: Notebook hygiene

| Action | Effect |
| --- | --- |
| Clear outputs | Removes displayed results. Variables stay in memory. |
| Restart kernel | Clears variables and imported objects from memory. |
| Run All | Executes cells in document order with the current kernel. |
| Restart and Run All | Tests whether the saved cells can recreate the result from scratch. |

If a clean run changes the result, check cell order, inputs and random seeds. Keep useful figures. Check code and output for sensitive data before committing.

#### Code Snippet: Clear outputs

```bash
jupyter nbconvert --ClearOutputPreprocessor.enabled=True --inplace nb.ipynb
```

![Notebook cleared outputs](media/jupyter_clear.png)

[![A timer reboots a crashing server daily while the underlying problem goes undiagnosed.](media/xkcd_1495.png)](https://xkcd.com/1495/)

### YAML essentials for config files 🧾

Configuration files let you change settings between runs without editing the code. Version both to reproduce an analysis.

#### Reference Card: What belongs in config vs code

| Change | Where it belongs |
| --- | --- |
| Change an input file path | Configuration |
| Adjust a study's eligibility threshold | Configuration |
| Correct a formula or handle a malformed record | Python |

- [YAML Ain't Markup Language](https://yaml.org/spec/1.2.2/) uses indentation for nesting where JSON uses braces.
- Indent consistently with **spaces**. A space followed by `#` starts a comment outside quotes.
- Quote text like `"001"` to preserve leading zeros.

#### Reference Card: YAML building blocks

| Concept          | YAML syntax example                      | Tip for beginners                        |
| ---------------- | ---------------------------------------- | ---------------------------------------- |
| Key/value        | `project: intake_audit`                  | Keys end with `:` followed by a value    |
| Nested structure | `data:`<br>&nbsp;&nbsp;`input_file: data/patient_intake.csv` | Indentation defines hierarchy |
| Lists            | `emails:`<br>&nbsp;&nbsp;`- alice@example.com` | Dashes introduce list items |
| Inline objects   | `height_cm: { min: 120, max: 230 }`      | Use cautiously; easier to read multiline |

#### Code Snippet: Sample `config.yaml`

```yaml
data:
    input_file: "data/patient_intake.csv"

bounds:
    weight_kg:
        min: 30
        max: 250
    height_cm:
        min: 120
        max: 230

bmi_thresholds:
    underweight: 18.5
    normal: 25
    overweight: 30
```

#### Code Snippet: Load YAML safely

```python
from pathlib import Path
import yaml

CONFIG_PATH = Path("config.yaml")

with CONFIG_PATH.open() as f:
    config = yaml.safe_load(f)  # safe_load avoids executing arbitrary code

source = Path(config["data"]["input_file"])
print(source.resolve(), config["bmi_thresholds"]["overweight"])
```

#### Validate configuration values

![When code works first time (suspicious)](media/code-worked-the-first-time-suspicious.jpg)

| `height_cm` setting | Original | Accidental edit |
| --- | ---: | ---: |
| `min` | 120 | 230 |
| `max` | 230 | 120 |

Both settings parse correctly, but reversed bounds reject every height. Validate settings at startup and use `raise` to stop on invalid values.

```python
height = config["bounds"]["height_cm"]
if height["min"] > height["max"]:
    raise ValueError("height_cm minimum exceeds maximum in config.yaml")
```

### Environment variables and `.env`

Environment variables let each analyst supply credentials separately from shared configuration. A local `.env` file is plain text. Add it to `.gitignore` and verify with `git check-ignore .env` before saving secrets.

[Python-dotenv](https://github.com/theskumar/python-dotenv) loads variables for [`os.getenv`](https://docs.python.org/3/library/os.html#os.getenv). Check availability without printing the token.

#### Code Snippet: `.env`

```bash
# .env
INTAKE_API_TOKEN=example-only
```

```python
import os
from dotenv import load_dotenv

load_dotenv(".env")
print("Token available?", bool(os.getenv("INTAKE_API_TOKEN")))
```

### Jupyter magics & shell in notebooks

Use `%pwd` and `!ls data` to check which files the kernel can see.

<details>
<summary>Notebook commands for inspection and timing</summary>

#### Reference: Jupyter magics

| Magic            | Purpose                     |
| ---------------- | --------------------------- |
| `%pwd`, `%ls`    | Show the working directory and list files |
| `%run script.py` | Run another script/notebook |
| `%timeit expr`   | Quick timing                |
| `%%bash`         | Run a bash cell             |
| `!ls data`       | Shell command from a cell   |

#### Code Snippet: Magics

```python
%pwd
%timeit [x**2 for x in range(1000)]
!ls data
```

</details>

### Git, GitHub and Markdown

Commit a fix with a **regression test** that catches the bug if it returns. Inspect the staged diff before committing.

![Read the docs](media/read-the-docs.jpeg)

<details>
<summary>Git workflow and Markdown reference</summary>

![Git branches at a glance](media/git_branches.png)

- Minimal loop: status → add → commit → push.
- Markdown: one `# Title`, structured headings, fenced code blocks.
- GUI (VS Code Source Control) is fine if it keeps you moving.

#### Reference: Git/Markdown cheatsheet

| Command                         | Purpose                     |
| ------------------------------- | --------------------------- |
| `git status`                    | See staged/unstaged changes |
| `git add <path>`                | Stage files                 |
| `git commit -m "feat: message"` | Save a snapshot             |
| `git push`                      | Sync to GitHub              |
| `git config user.email`         | Set author email            |

| Markdown | Purpose |
| --- | --- |
| `# Heading` | Section titles |
| `- bullet`<br>`1. ordered` | Bulleted and numbered lists |
| ```` ```python ````<br>`print("Hello")`<br>```` ``` ```` | Code fences with language |
| `[text](url)` | Links |
| `![alt text](url)` | Images |
| `**bold**`<br>`_italic_`<br>`` `code` `` | Bold, italic and inline code |
| `> quote` | Blockquotes |

#### Code Snippet: Git loop

```bash
git status
git add intake.py test_intake.py
git diff --staged
git commit -m "fix: reject reversed height bounds"
git push
```

</details>

## LIVE DEMO!

[Reproduce the intake snapshot in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/01/demo/01a_reproduce_intake.ipynb)

## Defensive programming for data science

### Common failure modes in data projects

![XKCD: Error Types](media/xkcd_error_types.png)

**Defensive programming** means checking assumptions about inputs and results early. An unhandled exception gives you a traceback. A silent error can make it all the way to Table 1.

A table's **schema** specifies its column names and data types. Check each processing stage against its expected schema.

#### Reference Card: Failure modes

| Failure mode | Symptom | First check |
| --- | --- | --- |
| Missing columns | `KeyError` on column selection | Check `df.columns` against the expected schema in both raw and processed data |
| Wrong data type | `TypeError` or `"10"` sorting before `"2"` | Check `df.dtypes` against the expected schema in both raw and processed data |
| Unexpected units | A ridiculous answer from a valid calculation | Check units and ranges before calculating |
| Duplicate records | Inflated counts | Check uniqueness of the columns that identify a record |
| Unseeded randomness | A different sample each run | Check the random seed and input order |
| Stale environment | Only one machine fails | Compare interpreters and package versions |
| PHI in diagnostic output | Names or record numbers in logs or screenshots | Inspect logging calls and displayed fields for identifiers |

#### Code Snippet: Check required columns

```python
def assert_expected_columns(df, expected, source: Path):
    missing = [c for c in expected if c not in df]
    if missing:
        raise ValueError(f"{source.name}: Missing columns: {missing}")
```

### DRY + KISS (and pure functions)

When you copy/paste the same logic, one bug fix becomes N bug fixes.

#### Reference Card: DRY/KISS and pure functions

| Idea          | Meaning                                               | Why it matters                            |
| ------------- | ----------------------------------------------------- | ----------------------------------------- |
| DRY           | Don’t repeat yourself                                 | Fix bugs in one place                     |
| KISS          | Keep it simple (small functions, clear names)         | Easier to read, debug, and refactor       |
| Pure function | The output depends only on the values passed in. The function changes nothing outside itself. | Easy to test independently |

#### Code Snippet: Pure functions and side effects

```python
def normalize_column_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_")

def normalize_in_place(df):
    df.columns = df.columns.map(normalize_column_name)
```

`normalize_column_name(" Patient ID ")` always returns `"patient_id"`. Changing the caller's table is a **side effect**, even though `normalize_in_place(df)` returns `None`.

> [!TIP]
> Logging is a good reason to write an impure function. Reading the `DEBUG` environment variable makes its behavior depend on more than its arguments. Writing extra log messages when `DEBUG=1` is a side effect.

### Raising exceptions

Raise an exception when a requirement fails. Let it travel back to the caller unless you can recover.

![XKCD: Compiler Complaint](media/xkcd_compiler_complaint.png)

#### Reference Card: Exception types

| Exception | Cause |
| --- | --- |
| `ValueError` | An argument has the right type but an unacceptable value |
| `FileNotFoundError` | The requested file is missing |
| `KeyError` | A required dictionary key or column is missing |
| `TypeError` | The operation doesn't support this type |

#### Code Snippet: Specific exceptions

```python
def read_lines(path: Path) -> list[str]:
    if path.suffix != ".csv":
        raise ValueError(f"Expected .csv, got {path.suffix}")
    with path.open() as source:
        return source.read().splitlines()
```

`path.open()` raises `FileNotFoundError` for a missing file. The `with` block guarantees cleanup. This helper returns text lines. Use `pd.read_csv` for CSV records with quoted fields.

### Catching and handling exceptions

Catch the most specific exception you can handle. Substituting an empty table for a missing file turns an unknown count into zero.

| Input | Appropriate response |
| --- | --- |
| Required file missing | Stop and identify the missing path |
| Optional display labels missing | Use column names and log a warning |
| Valid file with headers and zero rows | Count zero if the input is complete and empty tables are allowed |

#### Reference: try/except/finally patterns

| Pattern | Use when | Example |
| --- | --- | --- |
| `try`/`except` | You can handle the error | Optional labels missing → use column names |
| `try`/`finally` | You need cleanup | Always close file handles |
| `try`/`except`/`finally` | Both: recover AND clean up | Read file, handle error, close handle |
| Re-raise with `raise` | You caught it but can't fix it | Log error, then re-raise |

#### Code Snippet: Recover only from a missing label file

```python
import logging

logger = logging.getLogger(__name__)
try:
    labels = pd.read_csv("labels.csv")
except FileNotFoundError:
    logger.warning("No labels.csv. Using column names.")
    labels = None
```

A malformed file still raises its own error. A bare `except:` would hide that clue.

### Logging

Use `print()` for a quick look. Logging lets you control message detail and destination without editing each call.

#### Reference Card: Logging levels

| Level | When to use it | Example output |
| --- | --- | --- |
| DEBUG | Diagnose an intermediate value | `DEBUG:age dtype is string` |
| INFO | Record progress | `INFO:Loaded 1284 rows` |
| WARNING | Explain a fallback | `WARNING:No labels.csv. Using column names.` |
| ERROR | Explain why a stage failed | `ERROR:patient_intake.csv: Missing columns: ['age']` |

#### Code Snippet: Configure logging at script startup

```python
import os

level = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=level, format="%(levelname)s:%(message)s")
logging.info("Loaded %d rows", len(df))
```

Append to a file by adding `filename="app.log"` to the same call. A [second call](https://docs.python.org/3.13/library/logging.html#logging.basicConfig) usually has no effect.

Inside `except`, `logging.exception()` records the traceback. Check paths and messages for PHI before sharing.

### Fail fast with actionable messages

![XKCD: Existential Bug Reports](media/xkcd_existential_bug_reports.png)

#### Reference: Actionable messages

| Bad | Better | Why |
| --- | --- | --- |
| `raise ValueError("error")` | `raise ValueError(f"{source.name}: Missing columns: {missing}")` | Names the file and fields |
| `assert len(df) > 0` | `if len(df) == 0: raise ValueError("Empty input file")` | Explain why processing must stop |
| Silent `pass` | Raise or log the issue | Prevents hours of debugging downstream |

#### Code Snippet: Guard clauses

A **guard clause** stops a function early when a requirement fails. These checks assume numeric ages.

```python
def process_patients(df, source):
    assert_expected_columns(df, ["patient_id", "age"], source)
    if df.empty:
        raise ValueError("Intake batch has no records to process")
    if (df["age"] < 0).any():
        raise ValueError("Negative ages in intake. Check the source values.")
    logging.info("Processing %d rows", len(df))
    return df
```

#### Checking counts and membership

Two visits by one patient contribute two rows to `len(df)` and one ID to `df["patient_id"].nunique()`. Two tables with equal counts can contain entirely different IDs.

- Check for missing and duplicate IDs before converting to sets. Sets discard duplicates.
- `set(old_ids) - set(new_ids)` gives the IDs removed.
- `set(new_ids) - set(old_ids)` gives the IDs added.

### Linters and code quality tools

![Linter reminder](media/linter.png)

A linter checks source code before execution. Look for squiggles and the VS Code Problems panel.

#### Reference Card: What each tool checks

| Command | Purpose |
| --- | --- |
| `uv run ruff check` | Flag likely mistakes such as undefined names |
| `uv run ruff format --check` | List files the formatter would change |
| `uv run pytest` | Run tests and report failures |

`uv run ruff format` changes `len( names )` to `len(names)`. Neither Ruff nor [Black](https://black.readthedocs.io/) knows whether you meant to count unique names.

#### Code Snippet: One typo hides a second bug

Adapted from Thomas Monks' [Debug challenge 1](https://www.pythonhealthdatascience.com/content/appendix/labs/debug1.html).

```python
def first_half(to_split):
    half = len(to_spit) / 2
    return to_split[:half]
```

```text
F821 Undefined name `to_spit`
```

Fix the spelling and [Ruff](https://docs.astral.sh/ruff/rules/undefined-name/) is happy. Python still raises `TypeError` for `first_half("faster")`. Division gives `3.0`, and a slice needs an integer. With `len(to_split) // 2` the result is `"fas"`.

### Automated Testing: `pytest`

Give a function a known input and check the result. A **fixture** supplies reusable data or setup. Use pytest as you work. The course checker evaluates saved results separately.

#### Code Snippet: Ordinary input, an edge case and an expected error

```python
import pytest

def test_normalize_column_name():
    assert normalize_column_name("Age") == "age"
    assert normalize_column_name(" Patient ID ") == "patient_id"

def test_missing_age():
    df = pd.DataFrame(columns=["patient_id"])
    with pytest.raises(ValueError, match=r"batch\.csv: Missing columns.*age"):
        assert_expected_columns(df, ["patient_id", "age"], Path("batch.csv"))
```

`uv run pytest` finds `test_*` functions in `test_*.py` or `*_test.py` files. [`pytest.raises`](https://docs.pytest.org/en/stable/how-to/assert.html) checks the exception type. `match` checks the message.

#### Reference: `pytest` outcomes

| Behavior | Result |
| --- | --- |
| All assertions hold | Pass |
| An assertion fails or an unexpected exception escapes | Fail |
| The expected exception never appears | Fail |
| A test returns normally without checking anything | Pass. An impressively low bar. |
| Infinite loop | Can hang. A [traceback dump](https://docs.pytest.org/en/stable/how-to/failures.html) alone won't stop it. |
| Import or syntax error during collection | Error before the test runs |

![A clinically studied ingredient leaves the result of the study a mystery.](media/clinically_tested.png)

#### Code Snippet: A flaky test

```python
import random

def test_example():
    if random.random() < 0.5:
        raise ValueError("Random failure")
    assert True
```

The same code passes or fails by chance. A useful regression test reproduces the bug reliably.

## LIVE DEMO!!

[Unchecked intake in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/01/demo/02a_brittle_cleaning.ipynb) · [Checked intake in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/01/demo/02b_hardened_cleaning.ipynb)

## Debugging in VS Code + Jupyter

![A mug defines debugging as playing both detective and culprit.](media/debugging-detective-mug.png)

### Debugging checklist for messy data

The last line of a traceback identifies the exception. The mistake that caused it can be several function calls earlier.

| Step | Method |
| --- | --- |
| Reproduce | Record the input, settings and call that trigger the failure |
| Minimize | Remove rows, columns and operations while preserving the failure |
| Inspect | Compare values before and after each transformation |
| Explain | Identify the failed assumption about types, units, missing values or names |
| Fix | Correct the operation that introduced the error or reject invalid input there |
| Test | Add a regression test that fails before the fix and passes afterward |

#### Duplicate column names after cleaning

Lowercasing column names can create duplicates. The original headers below come from three tables with one numeric row each.

- A. `patient_id, Age`
- B. `patient_id`
- C. `patient_id, Age, age`

| Table | After cleaning | `process_patients(df, source)` | Explanation |
| --- | --- | --- | --- |
| A | `patient_id, age` | `df`, shape `(1, 2)` | All checks pass |
| B | `patient_id` | `ValueError` | Missing `age` |
| C | `patient_id, age, age` | `ValueError` | `age` selects two columns |

```python
df = pd.DataFrame([[1, 41, 42]], columns=["patient_id", "Age", "age"])
normalize_in_place(df)
process_patients(df, source)
```

```text
    if (df["age"] < 0).any():
ValueError: The truth value of a Series is ambiguous. ...
```

In C, `normalize_in_place(df)` gives `Age` and `age` the same name. The comparison succeeds on both columns. `.any()` returns a Series with two Booleans, but `if` requires a single truth value.

### Reference Card: Where to start debugging

| Symptom | First check | What to look for |
| --- | --- | --- |
| Only the notebook fails | Compare `sys.executable` and `Path.cwd()`, then restart | Different interpreter, folder or leftover state |
| Missing column or unexpected type | Compare raw and processed schemas | First step that drops, renames or converts the field |
| `TypeError` comparing ages with a number | Inspect `df["age"].dtype` | Numeric values stored as text |
| Ambiguous truth value after renaming | Watch `df.columns.is_unique` | `True` becomes `False` |
| An old bug returns | Run its regression test | The failing assertion |

### Print debugging: start here

![XKCD: Debugging](media/xkcd_debugging.png)

#### Code Snippet: Inspect the inputs and result

```python
def calculate_bmi(weight_kg, height_m):
    print(f"{weight_kg=}, {height_m=}")
    bmi = weight_kg / (height_m ** 2)
    print(f"{bmi=}")
    return bmi
```

At 70 kg, `height_m=175` gives a BMI of `0.00229`. Converting centimetres to metres gives `height_m=1.75` and a BMI of `22.86`. Python happily does the arithmetic either way.

#### Reference Card: Print patterns

| Expression | Useful for spotting |
| --- | --- |
| `type(x)` | An unexpected object type |
| `repr(x)` | Hidden whitespace and quotes around numeric text |
| `df.shape` | Rows or columns gained or lost |
| `df.dtypes` | Numbers imported as text |
| `df.columns.is_unique` | Duplicate column names (`False`) |

Remove temporary prints before committing. Use logging for diagnostics worth keeping.

### VS Code debugger basics (scripts)

![Debug run button](media/debug-run.png)

- Select the project interpreter. Click the gutter beside a line to set a breakpoint.
- Press F5 and choose **Python Debugger** for the active file. Execution pauses before the marked line.
- [BONUS](BONUS.md) covers `launch.json`, environment variables and `pdb`.

![Gutter bullets](media/gutter_bullet.png)

#### Reference Card: Breakpoints and stepping

| Control | Effect |
| --- | --- |
| Continue | Run to the next breakpoint or the end |
| Step Over | Execute the current line, including any function calls |
| Step Into | Follow a call into the function |
| Step Out | Finish the current function and return to its caller |
| Conditional breakpoint | Pause only when an expression such as `height_m > 100` is true |
| Logpoint | Print a message such as `height={height_m}` without stopping |

Right-click the gutter to add a condition or logpoint. A conditional breakpoint can save you 9,999 clicks on **Continue**.

#### Code Snippet: Pause on an exception

```python
try:
    process_patients(df, source)
except ValueError:
    breakpoint()
    raise
```

`breakpoint()` opens the [terminal debugger](BONUS.md). The final `raise` preserves the original exception when you continue.

### Runtime variable inspection in VS Code

![VS Code debug panels](media/debug_view.png)

#### Reference Card: VS Code panels

| Panel | Purpose |
| --- | --- |
| Variables | Expand local variables in the selected function |
| Watch | Follow an expression as the program advances |
| Debug Console | Evaluate an expression such as `df.dtypes` while paused |
| Call Stack | Select a caller to see what it passed into the current function |

**Watch** reevaluates expressions each time the debugger pauses. Stepping over `normalize_in_place(df)` shows a change that `df.shape` misses.

| Watch expression | Before | After |
| --- | --- | --- |
| `list(df.columns)` | `['patient_id', 'Age', 'age']` | `['patient_id', 'age', 'age']` |
| `df.shape` | `(1, 3)` | `(1, 3)` |
| `df.columns.is_unique` | `True` | `False` |
| `type(df["age"]).__name__` | `'Series'` | `'DataFrame'` |

With [duplicate labels](https://pandas.pydata.org/docs/user_guide/duplicates.html), `df["age"]` selects both columns. A second `.any()` would silence the exception while leaving two conflicting ages. Check for duplicate names before assigning the cleaned headers.

#### Missing fields and mismatched names

Comparing a raw API response with the resulting object in **Variables** exposes field mapping errors. [Aliona Matveeva's model](https://medium.com/@yellalena/a-guide-to-debugging-python-code-and-why-you-should-learn-it-ae30d20419b7) ignores unfamiliar keys and defaults missing fields to `None`.

| City | API response | Model output |
| --- | --- | --- |
| New York | `{"id": 42, "temperature": 25.6, "weather_type": "sunny"}` | `city_id=None temperature=25.6 weather=None` |
| Marrakech | `{"id": 12, "temperature": 30}` | `city_id=None temperature=30.0 weather=None` |

Mapping `id` to `city_id` and `weather_type` to `weather` restores both IDs and New York's weather. Marrakech still has `weather=None` because the response omits `weather_type`.

### Debugging Notebooks in VS Code

![XKCD: Debugger](media/xkcd_debugger.png)

**Debug Cell** beside the Run button supports breakpoints and Watch in the current kernel.

![Debug notebook cell](media/debug_cell.png)

Record the failing inputs before **Restart Kernel** clears them. If **Run All** then succeeds, check for cells executed out of order.

### Tests to lock in fixes

#### Reduce the failing input

Andreas Zeller's [manual input reduction](https://www.debuggingbook.org/html/DeltaDebugger.html#Manual-Input-Reduction) isolates the failure. Testing just the names requires zero patient records.

| Original headers | Duplicate after cleaning |
| --- | --- |
| `Age, patient_id, site, age` | Yes |
| `Age, patient_id` | No |
| `site, age` | No |
| `Age, age` | Yes |

Each half passes. Removing the middle columns preserves the failure.

#### Code Snippet: Reject a collision before changing the table

```python
def clean_headers(headers):
    originals = {}
    for header in headers:
        name = normalize_column_name(header)
        if name in originals:
            pair = f"{originals[name]!r} and {header!r}"
            raise ValueError(f"Duplicate name {name!r} from {pair}")
        originals[name] = header
    return list(originals)
```

The dictionary preserves insertion order. With `df.columns = clean_headers(df.columns)`, a collision stops the assignment before any header changes.

```text
ValueError: Duplicate name 'age' from 'Age' and 'age'
```

#### Code Snippet: Test the cause

```python
def test_clean_headers():
    assert clean_headers(["Patient ID", "Age"]) == ["patient_id", "age"]
    with pytest.raises(ValueError, match="Duplicate name.*Age.*age"):
        clean_headers(["Age", "age"])
```

The original pandas crash also raised `ValueError`. Only the new message identifies both headers.

#### Code Snippet: Test a Boolean helper

```python
def has_required_columns(df, required):
    return all(col in df.columns for col in required)

def test_detects_missing_height_column():
    required = ["patient_id", "height_cm", "weight_kg", "age", "sex"]
    complete = pd.DataFrame(columns=required)
    assert has_required_columns(complete, required)
    missing = complete.drop(columns="height_cm")
    assert not has_required_columns(missing, required)
```

Only `height_cm` changes. The first assertion catches a helper that always returns `False`.

### Rubber ducking

**Rubber duck debugging** means explaining the code line by line, out loud. Describing what each line actually does often exposes an assumption you skipped while reading.

[![A programmer asks why his code won't compile. The rubber duck answers.](media/rubber-ducky.png)](https://www.smbc-comics.com/comic/the-rubber-duck-method)

Any duck will do. [Zach Weinersmith's](https://www.smbc-comics.com/comic/the-rubber-duck-method) talks back.

## LIVE DEMO!!!

[VS Code debugging walkthrough](https://github.com/christopherseaman/datasci_223/blob/26-review/01/demo/vscode_debug_walkthrough.md) · [Broken report in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/01/demo/03b_buggy_analysis.ipynb) · [Repaired report in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/01/demo/03c_fixed_analysis.ipynb)
