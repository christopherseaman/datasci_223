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

# Which comparison can Maya defend?

Maya wants to test an illustrated reminder. The first proposal compares people who volunteered for the illustrated version with everyone else. A second proposal randomizes reminder versions. A third compares the time the same schedulers take using both interfaces. These fictional studies are generated locally from fixed seeds.

```python
%pip -q install "numpy>=1.26,<3" "pandas>=2.2,<4" "matplotlib>=3.8,<4" "scipy>=1.11,<2"
```

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

arms = ["plain", "illustrated"]
```

## What changes when people choose their group?

```python
rng = np.random.default_rng(73)
n = 2400
returning = rng.random(n) < 0.5
volunteered = rng.random(n) < np.where(returning, 0.8, 0.2)
randomized = rng.random(n) < 0.5
# Both reminder versions have the same effect in this simulation.
confirmed = rng.random(n) < np.where(returning, 0.68, 0.30)
study = pd.DataFrame({"returning": returning, "volunteered": volunteered,
                      "randomized": randomized, "confirmed": confirmed})
rates = pd.DataFrame({design: study.groupby(design)["confirmed"].mean().to_numpy()
                      for design in ["volunteered", "randomized"]}, index=arms)
display(rates.round(3))
rates.T.plot.bar(rot=0, ylabel="Fraction confirmed", ylim=(0, 1), color=["#455a64", "#00786e"])
plt.show()
```

The volunteer comparison mixes design and patient history. Inspect the percentage of returning patients in each arm. Which enrollment method balances that pre-existing difference?

```python
balance = pd.DataFrame({key: study.groupby(key)["returning"].mean().to_numpy()
                        for key in ["volunteered", "randomized"]}, index=arms)
display((100 * balance).round(1))
```

## Which rows belong together?

Thirty-six schedulers each try both interfaces on comparable mock tasks. Randomly assign 18 to start with the illustrated version and 18 to start with the plain version. Suppose practice saves 0.8 minutes on whichever task comes second.

```python
order = rng.permutation(np.repeat(["plain", "illustrated"], 18))
pace = rng.normal(10, 2.1, 36)
plain_first = pace + rng.normal(0, .55, 36)
illustrated_first = pace - .65 + rng.normal(0, .55, 36)
practice_gain = 0.8
timings = pd.DataFrame({
    "scheduler_id": np.arange(36),
    "plain": plain_first - practice_gain * (order == "illustrated"),
    "illustrated": illustrated_first - practice_gain * (order == "plain"),
}).melt(id_vars="scheduler_id", var_name="interface", value_name="minutes")
pair = timings.pivot(index="scheduler_id", columns="interface", values="minutes")

ax = plt.subplots()[1]
for values in pair[arms].itertuples(index=False, name=None):
    ax.plot(arms, values, color="#18777c", alpha=.32)
ax.set_ylabel("Minutes per mock task")
plt.show()
matched = stats.ttest_rel(pair.illustrated, pair.plain)
print("Mean paired change with balanced order:", round((pair.illustrated - pair.plain).mean(), 2))
always_illustrated_second = illustrated_first - practice_gain - plain_first
print("Mean change with illustrated always second:", round(always_illustrated_second.mean(), 2))
print("95% paired interval:", matched.confidence_interval())
```

The lines connect the same scheduler. Subtracting within person removes stable differences in pace. Even after subtraction, always testing illustrated second gives it all the credit for practice. Balancing order controls the difference in this simulation. A separate trial that gives each version to its own team needs an independent comparison.

```python
team_plain = rng.normal(10, 2.3, 60)
team_illustrated = rng.normal(9.4, 1.6, 70)
independent = stats.ttest_ind(team_illustrated, team_plain, equal_var=False)
print("Independent difference, minutes:", round(team_illustrated.mean()-team_plain.mean(), 2))
print("95% Welch interval:", independent.confidence_interval())
```

**Checkpoint.** Which comparison permits a causal claim about *assigning* the illustrated reminder? Which comparison uses 36 independent units despite having 72 measurements? Record one reason before reading the answer.

The randomized reminder contrast supports an assignment effect under complete follow-up and well-defined delivery. The matched interface study has 36 independent schedulers. The volunteer contrast can reflect who signed up.
