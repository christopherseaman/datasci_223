---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Would you change the reminder?

Maya sets three extra confirmations per hundred people as the smallest worthwhile gain. Use the same synthetic six-clinic release to report an effect, its uncertainty, and the opt-out guardrail. This notebook reconstructs the data and runs by itself.

```python
%pip -q install "numpy>=1.26,<3" "pandas>=2.2,<4" "matplotlib>=3.8,<4" "scipy>=1.11,<2" "statsmodels>=0.14,<1"
```

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.proportion import confint_proportions_2indep

arms = ["plain", "illustrated"]
```

## Assemble the planned analysis

```python
rng = np.random.default_rng(22310)
n = 1200
clinic = rng.integers(0, 6, n)
roster = pd.DataFrame({
    "person_id": [f"P{i:04d}" for i in range(n)],
    "clinic": [f"Clinic {i+1}" for i in clinic],
    "arm": rng.permutation(np.repeat(arms, n // 2)),
    "assigned_at": pd.Timestamp("2026-04-01", tz="UTC")
                   + pd.to_timedelta(rng.integers(0, 14*24*60, n), unit="m")
})
events = []
for row in roster.itertuples(index=False):
    def record(kind, hours):
        events.append((row.person_id, kind, row.assigned_at + pd.Timedelta(hours=hours)))
    improved = row.arm == "illustrated"
    regularity = int(row.clinic.split()[-1]) / 100
    if rng.random() < 0.31 + regularity + 0.055 * improved:
        hour = int(rng.integers(1, 69))
        record("confirmed", hour)
        if rng.random() < 0.08:
            record("confirmed", hour + 1)
    if rng.random() < 0.02:
        record("opt_out", int(rng.integers(0, 48)))
    if rng.random() < 0.03:
        record("other_version_delivered", 2)
events = pd.DataFrame(events, columns=["person_id", "event", "event_at"])
```

```python
def followup(roster, events, cutoff):
    enrolled = roster.loc[roster["assigned_at"] <= cutoff].copy()
    enrolled["end"] = enrolled["assigned_at"] + pd.Timedelta(hours=48)
    joined = enrolled.merge(events, how="left", on="person_id")
    visible = joined["event_at"].le(cutoff)
    inside = joined["event_at"].between(joined["assigned_at"], joined["end"])
    for event, column in [("confirmed", "confirmed"), ("opt_out", "opt_out")]:
        hits = joined.loc[visible & inside & joined["event"].eq(event), "person_id"]
        enrolled[column] = enrolled["person_id"].isin(hits).astype("Int64")
        enrolled.loc[enrolled["end"] > cutoff, column] = pd.NA
    return enrolled
```

```python
complete = followup(roster, events, pd.Timestamp("2026-04-17", tz="UTC"))
assert complete["confirmed"].notna().all()
summary = complete.groupby("arm").agg(people=("person_id","size"), confirmed=("confirmed","sum"),
                                       opt_out=("opt_out","sum")).loc[arms]
summary["rate"] = summary.confirmed / summary.people
summary["opt_out_rate"] = summary.opt_out / summary.people
display(summary.round(3))
summary[["rate","opt_out_rate"]].plot.bar(rot=0, ylabel="Fraction of randomized people")
plt.show()
```

## Put uncertainty on the same scale as the decision

```python
p0, p1 = summary.rate.astype(float)
n0, n1 = summary.people
difference = p1-p0
low, high = confint_proportions_2indep(summary.at["illustrated","confirmed"], n1,
                                      summary.at["plain","confirmed"], n0,
                                      method="newcomb", compare="diff")
ax = plt.subplots(figsize=(8,2.5))[1]
ax.errorbar(100*difference, 0, xerr=[[100*(difference-low)], [100*(high-difference)]], fmt="o", capsize=5)
ax.axvline(0, color="gray")
ax.axvline(3, color="#00786e", linestyle="--", label="Worthwhile gain")
ax.set(yticks=[], xlabel="Additional confirmations per 100 people assigned")
ax.legend()
plt.show()
print(f"Difference {100*difference:.1f} points, interval [{100*low:.1f}, {100*high:.1f}].")
print(f"Relative lift: {100*(p1/p0-1):.1f}%" if p0 else "Relative lift undefined.")
```

Read the point against both vertical lines. Would the clinic still choose a change at the lower end of the interval? Cite the guardrail counts when discussing that decision.

## What if the team acted on the halfway result?

Use two independent standard-normal scores to stand in for equal amounts of new information in each half of a null experiment. The final score uses both halves. At either look, a score beyond ±1.96 declares a difference in either direction.

```python
rng = np.random.default_rng(917)
first, second = rng.normal(size=(2, 50000))
full = (first+second)/np.sqrt(2)
false_alarms = pd.Series({"Planned final look": (abs(full)>1.96).mean(),
                         "Halfway or final": ((abs(first)>1.96)|(abs(full)>1.96)).mean()})
(100*false_alarms).plot.barh(xlabel="False alarms per 100 null experiments", color="#00786e")
plt.show()
display(false_alarms.round(3))
```

**Checkpoint.** Write a sentence giving the difference and interval in percentage points, say whether the worthwhile gain is still uncertain, and explain which release and stopping rule support the statement.
