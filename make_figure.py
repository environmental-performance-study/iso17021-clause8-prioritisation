#!/usr/bin/env python3
"""Plot the consensus mean ranks from a local baseline_results.csv file."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--results", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--k", type=int, default=5)
p.add_argument("--red", action="store_true", help="Mark the revised figure in red")
a = p.parse_args()
d = pd.read_csv(a.results)
# Keep all rows tied within the requested competition-rank threshold.
d = d.loc[d.consensus_rank <= a.k].sort_values("mean_rank", kind="stable")
color = "#FF0000" if a.red else "#000000"
plt.rcParams.update({"font.family":"DejaVu Serif", "font.size":11,
                     "text.color":color, "axes.labelcolor":color,
                     "xtick.color":color, "ytick.color":color,
                     "axes.edgecolor":color})
fig, ax = plt.subplots(figsize=(1966/240, 780/240))
y = list(range(len(d)))
bars = ax.barh(y, d.mean_rank, color="#FF0000" if a.red else "#236B8E", height=.64)
ax.set_yticks(y, d.requirement)
ax.invert_yaxis()
ax.set_xlabel("Mean method rank (lower = higher priority)")
ax.set_ylabel("Requirement")
ax.set_xlim(0, max(d.mean_rank)*1.18)
ax.xaxis.grid(True, color="#dddddd", linewidth=.6)
ax.set_axisbelow(True)
for b, value in zip(bars, d.mean_rank):
    ax.text(value+.07, b.get_y()+b.get_height()/2, f"{value:.2f}", va="center", fontsize=10)
for name in ["top", "right"]:ax.spines[name].set_visible(False)
fig.tight_layout(pad=.8)
a.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.output, dpi=240, facecolor="white")
plt.close(fig)
