---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Demo 1. Did we run the same report?

Maya got ten names on Friday. A colleague got ten again from the synthetic intake. Before comparing names, test how much difference a one-year change to the age cutoff would make.

Run the cells from the top. If Colab asks for a restart after installation, restart and run again.

```python
%pip install -q --no-warn-conflicts pandas==3.0.5 pyyaml==6.0.3
```

## Which inputs did Python see?

```python
import sys
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
import yaml

base = "https://raw.githubusercontent.com/christopherseaman/datasci_223/631da2ac2d5a1ee8faa68983866bdb35a9f67620/01/demo"
settings = Path("02_config.yaml")
if not settings.exists():
    urlretrieve(f"{base}/{settings}", settings)

config = yaml.safe_load(settings.read_text())
source = Path(config["data"]["input_file"])
if not source.exists():
    source.parent.mkdir(exist_ok=True, parents=True)
    urlretrieve(f"{base}/{source}", source)

intake = pd.read_csv(source)
cutoff = config["age_cutoff"]
print(sys.executable, sys.version.split()[0], pd.__version__)
print(source.resolve(), intake.shape)
print(settings.resolve(), "Age cutoff:", cutoff)
display(intake[["height_cm", "weight_kg", "age"]].head(2))
display(intake.dtypes.to_frame("read as"))
```

Check for 50 rows, seven columns, numeric ages and heights of 177 and 164 cm. Colab and a laptop will have different absolute paths. Compare paths within each environment.

## What changes when the cutoff moves?

Maya wants people **strictly older** than the configured age. Compare the two settings on the same records.

```python
counts = []
for limit in [cutoff, cutoff - 1]:
    counts.append({"older than": limit, "rows": (intake["age"] > limit).sum()})
display(pd.DataFrame(counts))
display(intake.loc[intake["age"] == cutoff, ["patient_id", "age"]])
```

**Checkpoint.** At 65 the count is ten. At 64 it is eleven. P038 is exactly 65. Save the path, cutoff and counts, restart the kernel and Run All. Can you reproduce both counts? Would matching totals prove that two lists contain the same people?
