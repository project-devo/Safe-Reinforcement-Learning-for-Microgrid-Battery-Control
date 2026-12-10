"""
plot_training.py
----------------
Reads results/training_logs/<tag>_seed<k>.csv (written by train.py) and plots
cumulative SAFETY VIOLATIONS DURING TRAINING, shield ON vs shield OFF,
mean +/- std over seeds.

This is the direct evidence for the main claim: with the shield, the battery
never leaves its hard limits -- not even while the agent is still exploring
randomly at the start of training. The right panel shows the agent still
PROPOSES unsafe actions (the shield is doing real work), and the bottom panel
shows the learning curve (episode cost) for both agents.

Output: results/training_violations.png, results/training_summary.csv

Usage:
    python plot_training.py
"""

import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOG_DIR = os.path.join("results", "training_logs")
RESULTS_DIR = "results"
COLORS = {"safe": "#1a9d5c", "unsafe": "#e0472c"}
LABELS = {"safe": "Safe RL (shield ON)", "unsafe": "Plain RL (shield OFF)"}


def load(tag):
    runs = {}
    for path in sorted(glob.glob(os.path.join(LOG_DIR, f"{tag}_seed*.csv"))):
        seed = int(re.search(r"seed(\d+)", path).group(1))
        runs[seed] = pd.read_csv(path)
    return runs


def band(ax, runs, column, tag, smooth=1):
    steps = next(iter(runs.values()))["timestep"].to_numpy()
    data = np.stack([r[column].to_numpy() for r in runs.values()])
    if smooth > 1:
        k = np.ones(smooth) / smooth
        data = np.stack([np.convolve(np.nan_to_num(d, nan=np.nanmean(d)), k, mode="valid") for d in data])
        steps = steps[smooth - 1:]
    mean, std = data.mean(0), data.std(0)
    ax.plot(steps, mean, color=COLORS[tag], label=f"{LABELS[tag]} (n={len(runs)} seeds)")
    ax.fill_between(steps, mean - std, mean + std, color=COLORS[tag], alpha=0.2)
    return data


def main():
    safe, unsafe = load("safe"), load("unsafe")
    if not safe or not unsafe:
        raise FileNotFoundError("No training logs found. Run `python train.py` first.")

    fig = plt.figure(figsize=(12, 8.5))
    gs = fig.add_gridspec(2, 2)
    ax_v = fig.add_subplot(gs[0, 0])
    ax_p = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    band(ax_v, unsafe, "cum_violations", "unsafe")
    band(ax_v, safe, "cum_violations", "safe")
    ax_v.set_title("Cumulative hard-limit violations DURING training\n(SOC outside 10%-95%)")
    ax_v.set_xlabel("Training timestep")
    ax_v.set_ylabel("Cumulative violations")
    ax_v.legend(loc="upper left")

    band(ax_p, unsafe, "cum_unsafe_proposals", "unsafe")
    band(ax_p, safe, "cum_unsafe_proposals", "safe")
    ax_p.set_title("Cumulative UNSAFE PROPOSALS by the policy\n(shield ON: all intercepted -> 0 executed)")
    ax_p.set_xlabel("Training timestep")
    ax_p.set_ylabel("Raw actions that would violate")
    ax_p.legend(loc="upper left")

    band(ax_c, unsafe, "mean_episode_cost", "unsafe", smooth=10)
    band(ax_c, safe, "mean_episode_cost", "safe", smooth=10)
    ax_c.set_title("Learning curve: mean weekly cost (grid + degradation, excl. penalty), smoothed")
    ax_c.set_xlabel("Training timestep")
    ax_c.set_ylabel("Cost per 7-day episode (Rs)")
    ax_c.legend(loc="upper right")

    fig.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "training_violations.png")
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")

    rows = []
    for tag, runs in (("safe", safe), ("unsafe", unsafe)):
        final = pd.DataFrame([r.iloc[-1] for r in runs.values()])
        rows.append({
            "agent": LABELS[tag],
            "seeds": len(runs),
            "timesteps": int(final["timestep"].iloc[0]),
            "training_violations_mean": final["cum_violations"].mean(),
            "training_violations_std": final["cum_violations"].std(ddof=0),
            "unsafe_proposals_mean": final["cum_unsafe_proposals"].mean(),
            "unsafe_proposals_std": final["cum_unsafe_proposals"].std(ddof=0),
            "shield_interventions_mean": final["cum_shield_interventions"].mean(),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(RESULTS_DIR, "training_summary.csv"), index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
