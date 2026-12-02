import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

modes = ["Fixed", "Heuristic", "Learned"]
tokens = [1432.8, 1432.8, 651.9]
latency = [23.1095, 23.6160, 9.5459]
accuracy = [0, 0, 0]

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].bar(modes, tokens)
axes[0].set_title("Average Token Usage")
axes[0].set_ylabel("Tokens per example")

axes[1].bar(modes, latency)
axes[1].set_title("Average Inference Latency")
axes[1].set_ylabel("Seconds per example")

axes[2].bar(modes, accuracy)
axes[2].set_title("GSM8K Pilot Accuracy")
axes[2].set_ylabel("Accuracy (%)")
axes[2].set_ylim(0, 1)

for ax in axes:
    ax.grid(axis="y", linestyle="--", alpha=0.35)

fig.suptitle(
    "CALM-Delib: 10-Example GSM8K Pilot (Job 122239)",
    fontweight="bold"
)
fig.tight_layout()
fig.savefig("figures/fig2_comparison_pilot.png", dpi=220, bbox_inches="tight")
print("Created figures/fig2_comparison_pilot.png")
