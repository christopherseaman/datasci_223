# Demo 1. Reproduce the intake snapshot

Maya's follow-up report stopped before producing a new list. Start by checking whether another kernel sees the same intake. Run all cells, restart the kernel, and run all cells again.

## Load the same synthetic intake

```python
%pip install -q pandas
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

source = Path("data/patient_intake.csv")
if not source.exists():
    source.parent.mkdir(exist_ok=True)
    urlretrieve(
        "https://raw.githubusercontent.com/christopherseaman/datasci_223/main/01/demo/data/patient_intake.csv",
        source,
    )
intake = pd.read_csv(source)
```

## Record what you can reproduce

```python
import sys

print(f"Python {sys.version.split()[0]}; pandas {pd.__version__}")
print(f"Input: {source.resolve()}; shape: {intake.shape}")
print(intake.dtypes)
display(intake[["weight_kg", "height_cm", "age"]].head(2))
```

Checkpoint. Both runs in the same location should find the same file with 50 rows and seven columns. The first two heights are 177 and 164 cm, and age is numeric. Carry this file into the batch checks. If a run differs, compare the resolved path and selected kernel before changing the code.
