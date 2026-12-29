# Demo 3b. Find where the follow-up report stops

Maya's 50-row batch passed validation, but the report still has no new follow-up list. Run until the age comparison raises the expected `TypeError`. In VS Code, pause on that line and inspect the dtype and the age for P004.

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
patients = pd.read_csv(source, dtype={"age": "string"})
print(f"Loaded {len(patients)} rows. Age dtype: {patients['age'].dtype}")
```

## Stop at the comparison

The rule is strictly older than 65. The CSV reader has been told to retain age as a string. What happens when the filter tries to use a numeric threshold?

```python
print(patients["age"].dtype, type(patients["age"].iat[0]).__name__)
print(patients.loc[patients["patient_id"] == "P004", "age"].tolist())
older = patients.loc[patients["age"] > 65]
print(f"Rows older than 65: {len(older)}")
```

Checkpoint. P004's age is `"71"`, a string. The notebook loads 50 rows, then stops with `TypeError` before printing a count. Compare with [the repaired report](03c_fixed_analysis.ipynb) after locating the failing value.
