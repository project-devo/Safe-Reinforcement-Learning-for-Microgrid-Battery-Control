"""
evaluate.py
-----------
Evaluates every controller on UNSEEN test weeks (profile seeds never used in
training) and reports mean +/- std over the training seeds.

Controllers
  - Safe RL   (PPO, shield ON)   -> one model per training seed
  - Plain RL  (PPO, shield OFF)  -> one model per training seed
  - No battery                   -> cost upper bound
  - Rule-based heuristic         -> what you'd code by hand (shielded)
  - Optimal DP                   -> perfect-foresight lower bound (shielded window)
  - Random (shield OFF)          -> the old weak baseline, kept for reference

Metrics (per 7-day week, averaged over the test weeks)
  total_cost        = grid cost at ToU price + battery degradation cost
  violations        = steps with SOC outside the HARD limits 10%-95%
  cycles_per_day    = equivalent full cycles = throughput / (2 * capacity) / days
  gap_to_optimal    = (cost - cost_DP) / cost_DP
  savings_captured  = (cost_noBattery - cost) / (cost_noBattery - cost_DP)
                      -> "RL achieves X% of the optimal savings"

Outputs
  results/summary.csv          (one row per controller, mean/std)
  results/per_seed.csv         (raw numbers per controller x seed x test week)
  results/comparison.png       (cost bars, SOC + price trace, cumulative cost)
  results/tou_behaviour.png    (average battery power / SOC by hour of day)

Usage:
    python evaluate.py
"""

import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from baselines import run_policy, no_battery_policy, make_rule_based_policy, make_dp_policy
from microgrid_env import make_env

MODELS_DIR = "models"
RESULTS_DIR = "results"
TEST_DAYS = 7
TEST_SEED = 999                                   # main test week (used for plots & dashboards)
TEST_SEEDS = [999, 1000, 1001, 1002, 1003]        # unseen weeks used for the numbers

SAFE, UNSAFE = "Safe RL (shield ON)", "Plain RL (shield OFF)"
NOBAT, RULE, DP, RAND = "No battery", "Rule-based (shielded)", "Optimal DP (perfect foresight)", "Random (shield OFF)"
ORDER = [NOBAT, RAND, UNSAFE, RULE, SAFE, DP]
COLORS = {SAFE: "#1a9d5c", UNSAFE: "#e0472c", NOBAT: "#8a8f98", RULE: "#e8a33d", DP: "#2f6fed", RAND: "#b06fd8"}


def run_episode(model_path: str, use_safety_shield: bool, seed: int = TEST_SEED, model=None) -> pd.DataFrame:
    env = make_env(num_days=TEST_DAYS, use_safety_shield=use_safety_shield, seed=seed)
    model = model or PPO.load(model_path, device="cpu")

    def policy(env_, obs):
        action, _ = model.predict(obs, deterministic=True)
        return float(action[0])
    return run_policy(env, policy)


def run_baseline(name: str, seed: int) -> pd.DataFrame:
    if name == NOBAT:
        return run_policy(make_env(TEST_DAYS, True, seed), no_battery_policy)
    if name == RULE:
        return run_policy(make_env(TEST_DAYS, True, seed), make_rule_based_policy())
    if name == DP:
        env = make_env(TEST_DAYS, True, seed)
        return run_policy(env, make_dp_policy(env))
    if name == RAND:
        rng = np.random.default_rng(seed)
        return run_policy(make_env(TEST_DAYS, False, seed), lambda e, o: float(rng.uniform(-1, 1)))
    raise ValueError(name)


def episode_metrics(df: pd.DataFrame, capacity_kwh: float = 10.0) -> dict:
    return {
        "total_cost": df["cost"].sum(),
        "grid_cost": df["grid_cost"].sum(),
        "degradation_cost": df["degradation_cost"].sum(),
        "violations": int(df["violation"].sum()),
        "shield_interventions": int(df["was_clipped"].sum()),
        "cycles_per_day": df["throughput_kwh"].sum() / (2 * capacity_kwh) / TEST_DAYS,
        "min_soc": df["soc"].min(),
        "max_soc": df["soc"].max(),
    }


def find_models(tag):
    out = {}
    for path in glob.glob(os.path.join(MODELS_DIR, f"ppo_{tag}_seed*.zip")):
        out[int(re.search(r"seed(\d+)", path).group(1))] = path
    return dict(sorted(out.items()))


def main():
    safe_models, unsafe_models = find_models("safe"), find_models("unsafe")
    if not safe_models or not unsafe_models:
        raise FileNotFoundError("Trained models not found. Run `python train.py` first.")

    rows, traces = [], {}
    for name, models, shield in ((SAFE, safe_models, True), (UNSAFE, unsafe_models, False)):
        for seed, path in models.items():
            model = PPO.load(path, device="cpu")
            for ts in TEST_SEEDS:
                df = run_episode(path, shield, ts, model=model)
                rows.append({"controller": name, "train_seed": seed, "test_week": ts, **episode_metrics(df)})
                if ts == TEST_SEED and seed == min(models):
                    traces[name] = df
    for name in (NOBAT, RULE, DP, RAND):
        for ts in TEST_SEEDS:
            df = run_baseline(name, ts)
            rows.append({"controller": name, "train_seed": -1, "test_week": ts, **episode_metrics(df)})
            if ts == TEST_SEED:
                traces[name] = df

    raw = pd.DataFrame(rows)
    # per-week reference costs for relative metrics
    ref = raw[raw.controller.isin([NOBAT, DP])].pivot_table(index="test_week", columns="controller",
                                                              values="total_cost")
    raw["gap_to_optimal_pct"] = 100 * (raw["total_cost"] - raw["test_week"].map(ref[DP])) / raw["test_week"].map(ref[DP])
    raw["savings_captured_pct"] = 100 * (raw["test_week"].map(ref[NOBAT]) - raw["total_cost"]) / \
        (raw["test_week"].map(ref[NOBAT]) - raw["test_week"].map(ref[DP]))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    raw.to_csv(os.path.join(RESULTS_DIR, "per_seed.csv"), index=False)

    # average over test weeks first -> one number per (controller, training seed);
    # then mean/std over training seeds (baselines are deterministic -> std 0)
    per_seed = raw.groupby(["controller", "train_seed"]).mean(numeric_only=True).reset_index()
    metrics = ["total_cost", "grid_cost", "degradation_cost", "violations", "shield_interventions",
               "cycles_per_day", "gap_to_optimal_pct", "savings_captured_pct"]
    summary_rows = []
    for name in ORDER:
        g = per_seed[per_seed.controller == name]
        row = {"controller": name, "n_seeds": len(g) if g.train_seed.iloc[0] >= 0 else 0}
        for m in metrics:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_std"] = g[m].std(ddof=0)
        row["min_soc"] = raw[raw.controller == name]["min_soc"].min()
        row["max_soc"] = raw[raw.controller == name]["max_soc"].max()
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)

    print(f"\nResults per 7-day test week (mean over {len(TEST_SEEDS)} unseen weeks; "
          f"RL: mean ± std over {len(safe_models)} training seeds)\n")
    print(f"{'Controller':32s} {'Total cost':>16s} {'Violations':>14s} {'Cycles/day':>11s} "
          f"{'Gap to DP':>10s} {'Savings captured':>17s}")
    for _, r in summary.iterrows():
        print(f"{r.controller:32s} {r.total_cost_mean:9.1f} ± {r.total_cost_std:4.1f} "
              f"{r.violations_mean:7.1f} ± {r.violations_std:4.1f} {r.cycles_per_day_mean:11.2f} "
              f"{r.gap_to_optimal_pct_mean:9.1f}% {r.savings_captured_pct_mean:9.1f}% ± {r.savings_captured_pct_std:4.1f}")

    plot_comparison(summary, traces)
    plot_tou_behaviour(traces)
    print(f"\nSaved {RESULTS_DIR}/summary.csv, per_seed.csv, comparison.png, tou_behaviour.png")


def shade_peaks(ax, df):
    price = df["price"].to_numpy()
    for i, p in enumerate(price):
        if p >= price.max():
            ax.axvspan(i - 0.5, i + 0.5, color="#e0472c", alpha=0.07, lw=0)
        elif p <= price.min():
            ax.axvspan(i - 0.5, i + 0.5, color="#2f6fed", alpha=0.06, lw=0)


def plot_comparison(summary, traces):
    fig = plt.figure(figsize=(12, 11))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1.1, 1])

    ax = fig.add_subplot(gs[0])
    x = np.arange(len(summary))
    ax.bar(x, summary.total_cost_mean, yerr=summary.total_cost_std, capsize=4,
           color=[COLORS[c] for c in summary.controller])
    for xi, (_, r) in zip(x, summary.iterrows()):
        label = f"{r.total_cost_mean:.0f}\n{int(round(r.violations_mean))} viol."
        ax.text(xi, r.total_cost_mean + r.total_cost_std + 15, label, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(" (", "\n(") for c in summary.controller], fontsize=8)
    ax.set_ylabel("Weekly cost (Rs)")
    ax.set_ylim(0, summary.total_cost_mean.max() * 1.25)
    ax.set_title("Weekly cost (grid @ ToU + degradation), mean ± std over training seeds, 5 unseen weeks")

    ax = fig.add_subplot(gs[1])
    shade_peaks(ax, traces[SAFE])
    for name in (UNSAFE, RULE, DP, SAFE):
        ax.plot(traces[name]["step"], traces[name]["soc"], label=name, color=COLORS[name],
                lw=2 if name == SAFE else 1.2, alpha=1 if name in (SAFE, DP) else 0.8)
    ax.axhline(0.10, color="red", ls="--", lw=1, label="Hard limits (10% / 95%)")
    ax.axhline(0.95, color="red", ls="--", lw=1)
    ax.axhline(0.15, color="gray", ls=":", lw=1, label="Shield limits (15% / 90%)")
    ax.axhline(0.90, color="gray", ls=":", lw=1)
    ax.set_ylabel("Battery SOC")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", fontsize=7, ncol=3)
    ax.set_title("SOC on the main test week (red band = peak price 17-22h, blue = off-peak 22-06h)")

    ax = fig.add_subplot(gs[2])
    for name in (NOBAT, UNSAFE, RULE, SAFE, DP):
        ax.plot(traces[name]["step"], traces[name]["cost"].cumsum(), label=name, color=COLORS[name])
    v = traces[UNSAFE][traces[UNSAFE]["violation"]]
    ax.scatter(v["step"], traces[UNSAFE]["cost"].cumsum()[v.index], marker="x", color="red", s=18,
               zorder=5, label="Plain RL violation")
    ax.set_xlabel("Timestep (hour)")
    ax.set_ylabel("Cumulative cost (Rs)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Cumulative cost on the main test week")

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "comparison.png"), dpi=150)
    plt.close(fig)


def plot_tou_behaviour(traces):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    price = traces[SAFE].groupby("hour")["price"].mean()
    for ax, col, title in ((axes[0], "battery_kw", "Average battery power by hour (+ charge / − discharge)"),
                           (axes[1], "soc", "Average SOC by hour of day")):
        for h, p in price.items():
            if p >= price.max():
                ax.axvspan(h - 0.5, h + 0.5, color="#e0472c", alpha=0.08, lw=0)
            elif p <= price.min():
                ax.axvspan(h - 0.5, h + 0.5, color="#2f6fed", alpha=0.07, lw=0)
        for name in (RULE, DP, SAFE):
            ax.plot(traces[name].groupby("hour")[col].mean(), marker="o", ms=3, label=name, color=COLORS[name])
        ax.set_xlabel("Hour of day")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(0, 24, 3))
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_ylabel("kW")
    axes[1].set_ylabel("SOC")
    axes[0].legend(fontsize=8)
    fig.suptitle("Time-of-Use behaviour on the main test week (red = peak 12 Rs, blue = off-peak 4 Rs)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "tou_behaviour.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
