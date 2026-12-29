"""Draw the two worked examples used in the experiment-design lecture."""
from pathlib import Path
from math import sqrt
import matplotlib.pyplot as plt

media = Path(__file__).resolve().parents[1] / "media"
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
for y, (assigned, seen, label) in enumerate([(0, 48, "Confirmed at deadline"),
                                            (24, 73, "After deadline"),
                                            (58, None, "Window still open"),
                                            (0, None, "Complete, no event")]):
    ax.plot([assigned, assigned+48], [y,y], color="#327670", linewidth=5, solid_capstyle="round")
    ax.scatter(assigned, y, color="#20354a", marker="|", s=160)
    if seen is not None:
        ax.scatter(seen, y, color="#923820", marker="D", s=42, zorder=3)
ax.axvline(76, color="#374151", linestyle="--", label="Release cutoff")
ax.scatter([],[], color="#923820", marker="D", label="Confirmation")
ax.set(yticks=range(4), yticklabels=["At 48 hours","At 49 hours","Pending","Observed zero"],
       xticks=[0,24,48,72,96], xlabel="Hours since Monday at 08:00")
ax.legend(loc="upper right", frameon=False)
ax.invert_yaxis()
fig.savefig(media/"followup_windows.png", dpi=140)
plt.close(fig)

control_n = illustrated_n = 1000
control = 300 / control_n
illustrated = 350 / illustrated_n
delta = illustrated - control
margin = 1.96 * sqrt(control*(1-control)/control_n + illustrated*(1-illustrated)/illustrated_n)
fig, ax = plt.subplots(figsize=(7.2, 2.5), layout="constrained")
ax.axvline(0, color="#455a64", linewidth=1)
ax.axvline(3, linestyle="--", color="#007465", label="Worthwhile gain: 3 points")
ax.errorbar(100*delta, 0, xerr=100*margin, fmt="o", color="#213b61", capsize=6)
ax.set(yticks=[], xlabel="Additional confirmations per 100 people", xlim=(-1,10))
ax.legend(frameon=False)
fig.savefig(media/"reminder_effect.png", dpi=140)
plt.close(fig)
