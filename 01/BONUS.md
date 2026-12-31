# Week 01 BONUS: tools for the curious

Two headers walk into a cleaner. One name walks out. Follow the collision in VS Code or a terminal.

## Optional local setup with uv

**Starting from an existing project?** Find the folder containing `.python-version`, `pyproject.toml` and `uv.lock`. Run `uv sync` there to rebuild its environment. Keep those three files in Git.

**Starting from scratch?** Open an empty folder in VS Code. These Bash commands use the DataSci 217 setup for Python 3.13, pandas and YAML.

```bash
uv python pin 3.13
uv init --bare
uv venv --seed
source .venv/bin/activate
uv add pandas==3.0.5 pyyaml python-dotenv
uv add --dev pytest ruff
```

WSL uses the Bash command above. In Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The `uv run` commands also work without activation.

```bash
uv run python3 -c "import sys, pandas as pd; print(sys.executable, sys.version.split()[0], pd.__version__)"
```

Expect a path inside `.venv`, Python 3.13.x and pandas 3.0.5. In VS Code, use **Python: Select Interpreter** for scripts. For notebooks, use **Select Kernel** separately and compare `sys.executable`.

## Shell, Git and notebook shortcuts

| Question | Where to look |
| --- | --- |
| Which folder did I open? | `pwd` and `ls -la` in Bash, `%pwd` and `%ls` in Jupyter |
| What changed in this repository? | `git status --short` lists files. `git diff` shows unstaged edits. |
| What will my next commit include? | `git diff --staged` after adding the files you chose |
| Can I try the script in a notebook? | `%run intake.py` runs it from the kernel’s working directory. Restart and Run All afterward to check for hidden state. |

For a refresher, see [GitHub Hello World](https://docs.github.com/en/get-started/start-your-journey/hello-world) and the [Markdown tutorial](https://www.markdownguide.org/basic-syntax/).

## Environment files and logging

Keep shared paths and thresholds in YAML. For a local logging preference, add `.env` and `.venv/` to `.gitignore`. Save `LOG_LEVEL=DEBUG` in a file named `.env`. The file is plain text. Keep credentials and patient data out of shared files, logs and screenshots.

Save this example as `intake.py` beside `.env`. This version logs all the synthetic headers together so you can see the collision. The lecture's version identifies just the conflicting pair.

```python
import logging
import os


def normalize_column_name(name):
    return name.strip().lower().replace(" ", "_")


def clean_headers(headers):
    cleaned = [normalize_column_name(name) for name in headers]
    logging.getLogger("intake").debug("Cleaned headers: %s", cleaned)
    if len(set(cleaned)) < len(cleaned):
        raise ValueError(f"Duplicate name after cleaning {headers}")
    return cleaned


if __name__ == "__main__":
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
    clean_headers(["patient_id", "Age", "age"])
```

With `LOG_LEVEL` unset in your shell, compare the two runs.

```bash
uv run python3 intake.py
uv run --env-file .env python3 intake.py
```

Both raise `ValueError`. Only the second shows `DEBUG:intake:Cleaned headers: ['patient_id', 'age', 'age']` before the traceback. The `intake` logger reveals the duplicate before the check fails.

## VS Code launch settings and logpoints

Save this as `.vscode/launch.json` in the new folder. For an existing launch file, add just the entry inside `configurations`. The Python Debugger extension uses your selected interpreter. Here `cwd` sets the working directory and `env` supplies the logging level directly.

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Inspect intake headers",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/intake.py",
      "cwd": "${workspaceFolder}",
      "console": "integratedTerminal",
      "env": {"LOG_LEVEL": "DEBUG"}
    }
  ]
}
```

Right-click the gutter beside `return name.strip()...` and add a conditional breakpoint with `name == "Age"`. Start **Inspect intake headers** with F5. Why did the debugger pause on the second call? Try a logpoint there instead with `Header: {name}` to see every call without pausing.

## Terminal debugging with pdb

Run `uv run python3 -m pdb intake.py`. At the `(Pdb)` prompt, enter `continue`. Python stops at the unhandled exception. Inspect the headers in the frame where the check failed.

| Command | What it shows or does |
| --- | --- |
| `where` | Show the call stack. The arrow marks the current frame. |
| `p headers` and `p cleaned` | Compare the original and cleaned names. |
| `up` and `down` | Visit the caller and return to the failing function. |
| `quit` | End the session. |

To catch the change earlier, start again and enter `break intake.py:10`, then `continue`. At the list comprehension, `step` follows the next call while `next` runs the line and stays in `clean_headers`. Check the line number if you edited the script.

## A small regression test

Save this as `test_intake.py` in the same folder. The test needs only two headers and no patient records.

```python
import pytest

from intake import clean_headers


def test_duplicate_headers():
    with pytest.raises(ValueError, match="Duplicate name.*Age.*age"):
        clean_headers(["Age", "age"])
```

Run `uv run pytest test_intake.py`. The script fails on the duplicate, so the test passes. Could a test that accepts *any* `ValueError` catch a failure in the wrong place?

For a separate check, `uv run ruff check intake.py` flags issues such as unused imports. `uv run ruff format --check intake.py` checks formatting without changing the file.

Still stuck? Explain to the duck how a function can be right about each name individually and still get the pair wrong.
