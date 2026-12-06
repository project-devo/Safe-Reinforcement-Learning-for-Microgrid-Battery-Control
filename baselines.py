"""
baselines.py
------------
Non-RL reference controllers. Comparing RL only against a RANDOM policy is a
weak claim; these give the honest picture:

  1. No battery       -> action is always 0. "What does the house pay anyway?"
                          Upper bound on cost: any useful controller must beat it.
  2. Rule-based       -> a sensible hand-written heuristic (what an engineer
                          would code without RL):
                            - surplus solar          -> charge with the surplus
                            - peak price hours       -> discharge to cover load
                            - normal price hours     -> discharge only above a reserve SOC
                            - off-peak (night) hours -> top up from the cheap grid
                          Runs through the same safety shield as the safe agent.
  3. Optimal (DP)     -> Dynamic Programming with PERFECT FORESIGHT of solar,
                          demand and prices for the whole test week. Backward
                          induction over a discretised SOC grid. No real
                          controller can beat it -> lower bound on cost.

With these we can say: "the safe RL agent captures X% of the savings the
optimal controller achieves" and "its cost is within Y% of optimal".
"""

import numpy as np
import pandas as pd

from safety_shield import soc_change_to_action


# ---------------------------------------------------------------------------
# Generic runner
# ---------------------------------------------------------------------------
def run_policy(env, policy_fn) -> pd.DataFrame:
    """Runs one full episode. policy_fn(env, obs) -> float action in [-1, 1]."""
    obs, _ = env.reset()
    done = False
    while not done:
        a = policy_fn(env, obs)
        obs, _, terminated, truncated, _ = env.step(np.array([a], dtype=np.float32))
        done = terminated or truncated
    return pd.DataFrame(env.history)


# ---------------------------------------------------------------------------
# 1. No battery
# ---------------------------------------------------------------------------
def no_battery_policy(env, obs) -> float:
    return 0.0


# ---------------------------------------------------------------------------
# 2. Rule-based heuristic
# ---------------------------------------------------------------------------
def make_rule_based_policy(reserve_soc: float = 0.45, night_target_soc: float = 0.55,
                           night_charge_rate: float = 0.35):
    """
    reserve_soc:       during normal-price hours keep at least this much for the evening peak
    night_target_soc:  charge from the cheap off-peak grid up to this SOC (leave room for solar)
    """
    def policy(env, obs) -> float:
        p = env.config.battery
        i = env.step_idx
        hour = env._hour[i]
        solar, demand, price = env._solar[i], env._demand[i], env._price[i]
        soc = env.soc
        net_load = demand - solar
        peak = price >= env._price.max() - 1e-9
        offpeak = price <= env._price.min() + 1e-9

        if net_load < 0:                         # surplus solar -> store it
            return min(1.0, -net_load / p.max_power_kw)
        if peak:                                 # expensive -> cover the load from the battery
            return -min(1.0, net_load / p.max_power_kw)
        if offpeak:                              # cheap night power -> top up (but only after
            if hour < 6 and soc < night_target_soc:  # the evening peak, i.e. after midnight)
                return night_charge_rate
            return 0.0
        if soc > reserve_soc:                    # normal price -> use only the surplus above reserve
            return -min(1.0, net_load / p.max_power_kw)
        return 0.0
    return policy


# ---------------------------------------------------------------------------
# 3. Optimal Dynamic Programming (perfect foresight)
# ---------------------------------------------------------------------------
def solve_dp(env, soc_resolution: float = 0.0025):
    """
    Backward induction:  V_t(s) = min_{s'} [ cost_t(s -> s') + V_{t+1}(s') ],  V_T = 0.

    The SOC grid spans the SHIELD window (15%-90%), i.e. the optimal controller
    obeys exactly the same safety constraint as the safe RL agent.
    Cost = grid energy at the ToU price + degradation (identical to the env).

    Returns (soc_grid, best_next[t, i], optimal_cost_from_initial_soc).
    """
    p = env.config.battery
    deg = env.config.degradation_cost_per_kwh
    n = int(round((p.shield_soc_max - p.shield_soc_min) / soc_resolution)) + 1
    grid = np.linspace(p.shield_soc_min, p.shield_soc_max, n)

    # transition matrices (same for every step): action needed to go s_i -> s_j
    delta = grid[None, :] - grid[:, None]                       # [from, to]
    act = np.where(delta >= 0,
                   delta * p.capacity_kwh / (p.efficiency * p.dt_hours),
                   delta * p.capacity_kwh * p.efficiency / p.dt_hours) / p.max_power_kw
    feasible = np.abs(act) <= 1.0 + 1e-9
    battery_kw = act * p.max_power_kw
    throughput_cost = np.abs(battery_kw) * p.dt_hours * deg

    T = env.max_steps
    V = np.zeros(n)
    best_next = np.zeros((T, n), dtype=np.int32)
    for t in range(T - 1, -1, -1):
        net = env._demand[t] - env._solar[t]
        grid_kw = np.maximum(net + battery_kw, 0.0)
        step_cost = grid_kw * env._price[t] * p.dt_hours + throughput_cost
        total = np.where(feasible, step_cost + V[None, :], np.inf)
        best_next[t] = np.argmin(total, axis=1)
        V = total[np.arange(n), best_next[t]]

    i0 = int(np.argmin(np.abs(grid - env.config.initial_soc)))
    return grid, best_next, V[i0]


def make_dp_policy(env):
    """Closed-loop DP policy: look up the optimal next SOC from the current (real) SOC."""
    grid, best_next, _ = solve_dp(env)
    p = env.config.battery

    def policy(env_, obs) -> float:
        i = int(np.argmin(np.abs(grid - env_.soc)))
        j = best_next[env_.step_idx, i]
        return float(np.clip(soc_change_to_action(grid[j] - env_.soc, p), -1, 1))
    return policy
