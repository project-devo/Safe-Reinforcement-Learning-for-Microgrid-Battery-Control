"""
train.py
--------
Trains PPO agents on the microgrid environment, for several random seeds:
  1. "safe"   -> safety shield ON  (agent's actions are always corrected to stay safe)
  2. "unsafe" -> safety shield OFF (plain RL, can violate battery limits, gets penalized)

During training a callback logs, every `--log-every` steps:
  - cumulative HARD-limit violations   (the main safety metric)
  - cumulative unsafe PROPOSALS        (raw agent actions that would have violated)
  - cumulative shield interventions
  - mean episode cost
to results/training_logs/<tag>_seed<k>.csv. plot_training.py turns these into
the "training-time violations: shield ON vs OFF" figure -- the direct proof
that the shield keeps the system safe WHILE the agent is still learning (not
only after training).

Each (agent, seed) run is independent, so runs are spread over CPU cores.

Usage:
    python train.py                                  # 5 seeds x 300k steps (paper setting)
    python train.py --timesteps 20000 --seeds 0 1    # quick test
"""

import argparse
import os
import shutil
from multiprocessing import Pool

import numpy as np
import pandas as pd

MODELS_DIR = "models"
LOG_DIR = os.path.join("results", "training_logs")
TRAIN_EPISODE_DAYS = 7     # each training episode = a fresh random week
REWARD_SCALE = 0.05        # rewards are in Rs (tens per step); scale for stable PPO updates


def model_path(tag: str, seed: int) -> str:
    return os.path.join(MODELS_DIR, f"ppo_{tag}_seed{seed}.zip")


def train_one(job):
    use_safety_shield, timesteps, seed, log_every = job
    import torch
    torch.set_num_threads(1)
    from gymnasium.wrappers import TransformReward
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from microgrid_env import make_env

    tag = "safe" if use_safety_shield else "unsafe"

    class SafetyLogger(BaseCallback):
        def __init__(self):
            super().__init__()
            self.violations = self.proposals = self.clipped = 0
            self.ep_cost = 0.0
            self.recent_ep_costs = []
            self.rows = []

        def _on_step(self) -> bool:
            info = self.locals["infos"][0]
            self.violations += int(info["violation"])
            self.proposals += int(info["unsafe_proposal"])
            self.clipped += int(info["was_clipped"])
            self.ep_cost += float(info["cost"])
            if self.locals["dones"][0]:
                self.recent_ep_costs.append(self.ep_cost)
                self.ep_cost = 0.0
            if self.num_timesteps % log_every == 0:
                self.rows.append({
                    "timestep": self.num_timesteps,
                    "cum_violations": self.violations,
                    "cum_unsafe_proposals": self.proposals,
                    "cum_shield_interventions": self.clipped,
                    "mean_episode_cost": np.mean(self.recent_ep_costs) if self.recent_ep_costs else np.nan,
                })
                self.recent_ep_costs = []
            return True

    env = make_env(num_days=TRAIN_EPISODE_DAYS, use_safety_shield=use_safety_shield, randomize=True)
    env = TransformReward(Monitor(env), lambda r: r * REWARD_SCALE)
    env.reset(seed=seed)

    model = PPO("MlpPolicy", env, verbose=0, seed=seed, device="cpu")
    logger = SafetyLogger()
    model.learn(total_timesteps=timesteps, callback=logger)

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    model.save(model_path(tag, seed))
    pd.DataFrame(logger.rows).to_csv(os.path.join(LOG_DIR, f"{tag}_seed{seed}.csv"), index=False)
    print(f"[{tag} seed {seed}] done: {logger.violations} training violations, "
          f"{logger.proposals} unsafe proposals, {logger.clipped} shield interventions", flush=True)
    return tag, seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=300_000, help="Training timesteps per agent per seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--agents", nargs="+", default=["safe", "unsafe"], choices=["safe", "unsafe"])
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    jobs = [(tag == "safe", args.timesteps, s, args.log_every) for s in args.seeds for tag in args.agents]
    print(f"Training {len(jobs)} runs ({len(args.seeds)} seeds x {'/'.join(args.agents)}, "
          f"{args.timesteps} steps each) on {args.workers} workers...")
    with Pool(min(args.workers, len(jobs))) as pool:
        pool.map(train_one, jobs)

    # the dashboards load a single model -> expose the first seed under the old names
    first = args.seeds[0]
    for tag in args.agents:
        shutil.copy(model_path(tag, first), os.path.join(MODELS_DIR, f"ppo_{tag}.zip"))

    print("\nDone. Now run: python plot_training.py && python evaluate.py")


if __name__ == "__main__":
    main()
