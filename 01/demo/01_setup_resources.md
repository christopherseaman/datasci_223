# Demo 1. Verify the intake notebook environment

Use [the intake smoke test in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/main/01/demo/01a_reproduce_intake.ipynb) or [open the same notebook locally](01a_reproduce_intake.ipynb). The synthetic intake has 50 rows and seven columns.

## Open a local kernel

Use Python 3.12. In a terminal at the root of the course repository, run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r 01/assignment/requirements.txt
python --version
git status --short
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Open the course folder in VS Code with the Python and Jupyter extensions. Choose the new environment in **Python: Select Interpreter**, then use **Select Kernel** in the notebook toolbar to choose `.venv` again. To use Jupyter in a browser, run `cd 01/demo` then `jupyter notebook` from the activated environment.

## Repeat the data load

1. Run both cells in `01a_reproduce_intake.ipynb`. The first cell downloads the fixture only if it is missing.
2. Write down the resolved file path, the shape `(50, 7)`, and the dtypes for age, height and weight.
3. Restart the kernel and run both cells again. If anything differs, check the kernel and working directory before changing the code.

Checkpoint. Both runs identify the same input and report the same shape, types, and first two rows. Use this baseline when you test the malformed batches in Demo 2.
