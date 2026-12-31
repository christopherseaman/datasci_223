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

# Demo 3b. Why did the age filter stop?

Maya's intake passed validation. The export still fails on the age comparison. Run through the final cell, which deliberately raises `TypeError`. In VS Code, use **Debug Cell** to pause before the comparison.

```python
%pip install -q --no-warn-conflicts pandas==3.0.5 pyyaml==6.0.3
```

## Read the same intake as text

```python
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
cutoff = config["age_cutoff"]
if not source.exists():
    source.parent.mkdir(exist_ok=True, parents=True)
    urlretrieve(f"{base}/{source}", source)

patients = pd.read_csv(source, dtype={"age": "string"})
print(source.name, patients.shape, "Unique headers?", patients.columns.is_unique)
display(patients.loc[patients["patient_id"].isin(["P004", "P009", "P038"]), ["patient_id", "age"]])
```

## What does the table hide?

The earlier header collision produced two columns. Inspect the object selected here, the representation of P004's age and the cutoff type. Can you reproduce the failure with just that age?

```python
age = patients.loc[patients["patient_id"] == "P004", "age"].iat[0]
print(type(patients["age"]).__name__, repr(age), type(cutoff).__name__)
older = patients.loc[patients["age"] > cutoff]
print("Selected rows:", len(older))
```

**Expected failure.** A single Series contains text. Python cannot order `"71"` and `65`. Converting the cutoff to text would order values alphabetically. Would `"100"` sort above `"65"`?

[Open the repaired report in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/01/demo/03c_fixed_analysis.ipynb) or compare with `03c_fixed_analysis.ipynb` locally.
