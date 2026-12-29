# Week 01 BONUS: tools for the curious

The lecture’s core route is deliberately short: reproduce, enforce the contract, then debug the bad age value. These notes preserve useful alternatives without making students choose among five workflows during their first investigation.

## Shell and Git refresher

Use the shell when the action should be repeatable and visible in a terminal:

```bash
pwd
ls -la
git status
git diff -- 01/assignment
```

The small Git loop is `status → add → commit → push`. A branch gives Maya a reviewable correction when the intake cleaner accepts a blank height:

```bash
git switch -c fix-intake-height
git add 01/assignment/02b_validation.ipynb
git commit -m "fix: reject incomplete intake rows"
git push -u origin fix-intake-height
```

Check the staged diff before sharing it. In Markdown, use one `#` title, real `##` sections, fenced code blocks, and relative image links. The [GitHub Hello World](https://docs.github.com/en/get-started/start-your-journey/hello-world) and [Markdown tutorial](https://www.markdownguide.org/basic-syntax/) are useful references.

## A second configuration channel: `.env`

YAML is appropriate for the assignment’s paths and thresholds. Environment variables are better for machine-specific or secret values, provided the file is ignored by Git:

```bash
# .env — never commit real credentials
API_KEY=replace-locally
LOG_LEVEL=INFO
```

```python
import os
from dotenv import load_dotenv

load_dotenv()
log_level = os.getenv("LOG_LEVEL", "INFO").upper()
```

Do not put patient identifiers, tokens, or passwords in notebooks, logs, screenshots, or committed YAML. Configuration changes behavior; it does not make a secret safe.

## Jupyter magics and shell escape hatches

These commands are convenient while exploring, but they make a notebook less portable when they silently depend on a particular directory or installed package:

```python
%pwd
%timeit [x**2 for x in range(1000)]
!ls data
%run helper.py
```

Prefer a declared requirements file and ordinary Python for the final workflow. If a notebook uses a shell command, show the expected working directory and make the input path explicit.

## Logging and exception policy

`print()` is excellent for the first observation. Logging becomes useful when a script has multiple stages or needs selectable detail:

```python
import logging
import os

level = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=getattr(logging, level),
                    format="%(levelname)s:%(message)s")
logging.info("Loaded %d rows", len(df))
```

Raise a specific error when the caller cannot safely continue. Catch only errors you can recover from:

```python
from pathlib import Path

def read_lines(path: str) -> list[str]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Missing input: {source}")
    return source.read_text().splitlines()
```

Do not log names or row-level values from real health data. Counts, column names, and a sanitized reason are usually enough.

## Linters and formatters

Ruff can catch an unused import or typo before a run reaches the debugger:

```bash
uv run ruff check 01/assignment
uv run ruff format --check 01/assignment
```

Use the editor’s Problems panel as a hint, not as a substitute for execution. A formatter changes presentation; pytest and a fresh Run All establish behavior.

## VS Code launch settings and logpoints

The Python extension supplies a default interpreter and run action. A project launch configuration is useful when the script needs stable arguments or environment variables:

```json
{
  "name": "Debug BMI demo",
  "type": "debugpy",
  "request": "launch",
  "program": "${workspaceFolder}/01/demo/03a_buggy_bmi.py",
  "console": "integratedTerminal",
  "env": {"LOG_LEVEL": "DEBUG"}
}
```

Use a conditional breakpoint when only one patient is wrong. A logpoint can print `value={value}` without pausing every row. Restart the notebook kernel after an exploratory breakpoint so hidden state does not become part of the result.

## A small regression test

The teaching loop ends with a known input/output pair. For a pure BMI helper, a tiny test is enough:

```python
def test_bmi_uses_squared_height():
    assert round(calculate_bmi(70, 1.75), 1) == 22.9
```

For a data boundary, test the failure message as well as the exception type. Keep fixtures synthetic and small. The assignment’s bundled tests intentionally run notebooks and scripts from a copied assignment directory; they do not require a hosted service.

## Rubber duck protocol

Explain the failing line aloud using one row: input type, expected type, operation, observed error, and the smallest repair. If the explanation cannot name the value that violated the assumption, return to the Reproduce checkpoint. Rubber ducking is still undefeated at finding the first wrong assumption.
