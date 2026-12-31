# Demo 1. Reproduce the intake

[Open in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/01/demo/01a_reproduce_intake.ipynb) or use [the local notebook](01a_reproduce_intake.ipynb). Each notebook downloads missing synthetic inputs. Keep real patient data and credentials out of these examples.

## Local VS Code setup

Open `01/demo` as the workspace. From its terminal, run these commands.

```bash
uv sync --frozen
uv run python3 -c "import sys, pandas as pd; print(sys.executable, sys.version.split()[0], pd.__version__)"
```

Expect the local `.venv`, Python 3.13 and pandas 3.0.5. Choose that environment in **Python: Select Interpreter** and separately in **Select Kernel**. Colab provides its own Python runtime.

## Check the rerun

Save the printed file path, age cutoff, table shape and counts. Restart the kernel and run every cell in order. Expect 50 rows, seven columns and ten people older than 65. If the count changes, compare the YAML settings and resolved path before reinstalling packages.
