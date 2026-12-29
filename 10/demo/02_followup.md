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

# Did every person get 48 hours?

Maya receives two dated exports of the same six-clinic reminder study. One person can generate several events, including a duplicate confirmation or an accidental second reminder. The simulated study randomizes which 600 people go to each arm and logs timestamped events.

```python
%pip -q install "numpy>=1.26,<3" "pandas>=2.2,<4" "matplotlib>=3.8,<4" "scipy>=1.11,<2"
```

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

arms = ["plain", "illustrated"]
```

## Read the randomization ledger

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
display(roster.head(3))
display(events.groupby("event").size().rename("event records"))
counts = pd.crosstab(roster.clinic, roster.arm)[arms]
counts.plot.bar(rot=0, ylabel="People originally assigned", color=["#455a64","#00786e"])
plt.show()
```

Only the assignment ledger defines the analysis arm. The six bars per version show who entered. An extra delivery belongs in the event audit.

## Draw the 48-hour window

```python
ids = events.loc[events.event.eq("confirmed"), "person_id"].drop_duplicates().head(8)
view = roster.loc[roster.person_id.isin(ids)].merge(events, on="person_id")
view["hours"] = (view.event_at-view.assigned_at).dt.total_seconds()/3600
early_cutoff = pd.Timestamp("2026-04-15", tz="UTC")
ax = plt.subplots()[1]
ax.axvspan(0,48,color="#dceeea")
for event, rows in view.groupby("event"):
    ax.scatter(rows.hours, rows.person_id, label=event)
ax.axvline(48, color="black", linestyle=":")
ax.set(xlabel="Hours since original assignment", ylabel="Person")
ax.legend()
plt.show()
display(
    view.assign(visible_early=view.event_at.le(early_cutoff))
    [["person_id", "event", "hours", "event_at", "visible_early"]]
    .sort_values(["person_id", "event_at"])
)
```

The plot shows events in the final log by hour since assignment. The table adds the calendar timestamps and whether each event was visible by April 15 at midnight UTC. P0013 and P0020 both confirmed after hour 48. Only P0020's event was visible early, and neither counts as an on-time confirmation.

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
early = followup(roster, events, early_cutoff)
final = followup(roster, events, pd.Timestamp("2026-04-17", tz="UTC"))
coverage = pd.DataFrame({"early": early.groupby("arm").confirmed.count(),
                         "final": final.groupby("arm").confirmed.count()})
display(coverage)
print("Original assignments:", roster.arm.value_counts().to_dict())
print("People still pending at the early cutoff:", early.confirmed.isna().sum())
coverage.plot.bar(rot=0, ylabel="People with complete follow-up")
plt.show()
assert final.person_id.is_unique and len(final) == len(roster)
```

**Checkpoint.** Compare complete windows against original arm sizes. In the early release, a person with no confirmation and only 18 hours of follow-up stays pending. The release with all 1,200 observed windows can support the planned estimate.
