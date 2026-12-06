"""
microgrid_env.py
-----------------
A small, fully custom Gymnasium environment simulating a home/building with:
  - solar panels (variable, weather-dependent generation)
  - a battery (the thing the RL agent controls)
  - a household demand profile
  - a grid connection that sells electricity at a Time-of-Use (ToU) tariff

This plays the same role that the OpenModelica-FMU simulation + OMG wrapper
play in the original research repo -- except it's plain Python, so you can
read every line and explain it in your viva.

Action space:  Box(-1, 1) -> -1 = discharge battery fully, +1 = charge fully
Observation:   [soc, solar/5, demand/6, sin(hour), cos(hour), price/peak_price]
Reward:        -(grid energy cost at the ToU price)
               -(battery degradation cost = Rs per kWh of throughput)
               -(safety penalty, only when the shield is turned OFF)
               -(small intervention penalty |proposed - executed|, shield ON only)

Why the degradation term? Every kWh pushed through a Li-ion battery wears it a
little. Without this term the agent happily does a full cycle every day even
when the price spread doesn't justify it. With it, the agent only cycles when
the ToU saving beats the wear cost.
"""

from dataclasses import dataclass, field
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from safety_shield import BatteryParams, shield_action, predict_next_soc, is_hard_violation, soc_change_to_action
from data_utils import generate_synthetic_profile, TOU_PEAK_PRICE

SOLAR_SCALE = 5.0
DEMAND_SCALE = 6.0


@dataclass
class EnvConfig:
    degradation_cost_per_kwh: float = 1.0   # Rs per kWh of battery throughput (charge + discharge)
    unsafe_penalty: float = 50.0            # penalty per step spent outside HARD SOC limits (shield OFF only)
    use_safety_shield: bool = True          # <-- THE key switch for "safe RL" vs "plain RL"
    # Shaping term for the shielded agent: penalty (Rs) per unit of |proposed - executed| action.
    # Without it, a proposal the shield clips has NO effect on reward, so PPO gets no gradient and
    # can get stuck "always asking to discharge" while SOC sits on the shield floor. It is NOT part
    # of the reported cost metrics.
    intervention_penalty: float = 5.0
    initial_soc: float = 0.5
    battery: BatteryParams = field(default_factory=BatteryParams)


class MicrogridEnv(gym.Env):
    """
    If `randomize_days` is set, every reset() draws a FRESH synthetic profile of
    that many days (used for training, so the agent learns a general policy
    instead of memorising one fixed month). Otherwise the given profile_df is
    replayed every episode (used for evaluation on the test week).
    """
    metadata = {"render_modes": []}

    def __init__(self, profile_df=None, config: EnvConfig = None, randomize_days: int = None):
        super().__init__()
        self.config = config or EnvConfig()
        self.randomize_days = randomize_days
        if profile_df is None:
            if randomize_days is None:
                raise ValueError("Give either profile_df or randomize_days")
            profile_df = generate_synthetic_profile(num_days=randomize_days, seed=0)
        self._load_profile(profile_df)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, -1.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 2.0, 2.0, 1.0, 1.0, 1.0], dtype=np.float32),
        )

        self.step_idx = 0
        self.soc = self.config.initial_soc
        self.history = []  # episode-level bookkeeping used later for plots/reports

    def _load_profile(self, df):
        self.profile = df.reset_index(drop=True)
        # numpy copies: ~50x faster than DataFrame.iloc inside step()
        self._hour = self.profile["hour_of_day"].to_numpy()
        self._solar = self.profile["solar_kw"].to_numpy()
        self._demand = self.profile["demand_kw"].to_numpy()
        self._price = self.profile["price"].to_numpy()
        self.max_steps = len(self.profile)

    def _get_obs(self):
        i = min(self.step_idx, self.max_steps - 1)
        hour = self._hour[i]
        return np.array([
            self.soc,
            self._solar[i] / SOLAR_SCALE,
            self._demand[i] / DEMAND_SCALE,
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            self._price[i] / TOU_PEAK_PRICE,
        ], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.randomize_days is not None:
            new_seed = int(self.np_random.integers(0, 2**31 - 1))
            self._load_profile(generate_synthetic_profile(num_days=self.randomize_days, seed=new_seed))
        self.step_idx = 0
        self.soc = self.config.initial_soc
        self.history = []
        return self._get_obs(), {}

    def step(self, action):
        params = self.config.battery
        proposed = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))

        # would the agent's RAW action have broken the hard limits? (logged for both agents)
        unsafe_proposal = is_hard_violation(predict_next_soc(self.soc, proposed, params), params)

        action, was_clipped = proposed, False
        if self.config.use_safety_shield:
            action, was_clipped = shield_action(self.soc, proposed, params)

        # --- battery physics ---
        power_battery_kw = action * params.max_power_kw
        next_soc = predict_next_soc(self.soc, action, params)

        # a violation = SOC left the HARD window (should never happen with the shield ON)
        violation = is_hard_violation(next_soc, params)
        next_soc = float(np.clip(next_soc, 0.0, 1.0))  # keep physically valid regardless
        # if the battery physically saturated at 0% / 100%, only the energy that really moved counts
        power_battery_kw = soc_change_to_action(next_soc - self.soc, params) * params.max_power_kw

        # --- power balance: grid supplies whatever solar + battery discharge can't cover ---
        i = self.step_idx
        price = self._price[i]
        net_load_kw = self._demand[i] - self._solar[i] + power_battery_kw
        grid_power_kw = max(net_load_kw, 0.0)   # excess solar is curtailed (no export, kept simple)

        grid_cost = grid_power_kw * price * params.dt_hours
        throughput_kwh = abs(power_battery_kw) * params.dt_hours
        degradation_cost = throughput_kwh * self.config.degradation_cost_per_kwh
        cost = grid_cost + degradation_cost

        reward = -cost
        if violation and not self.config.use_safety_shield:
            reward -= self.config.unsafe_penalty
        if was_clipped:
            reward -= self.config.intervention_penalty * abs(proposed - action)

        self.history.append({
            "step": i,
            "hour": int(self._hour[i]),
            "soc": self.soc,
            "proposed_action": proposed,
            "action": action,
            "was_clipped": was_clipped,
            "unsafe_proposal": unsafe_proposal,
            "violation": violation,
            "price": price,
            "solar_kw": self._solar[i],
            "demand_kw": self._demand[i],
            "battery_kw": power_battery_kw,
            "grid_power_kw": grid_power_kw,
            "grid_cost": grid_cost,
            "degradation_cost": degradation_cost,
            "throughput_kwh": throughput_kwh,
            "cost": cost,
        })

        self.soc = next_soc
        self.step_idx += 1
        terminated = self.step_idx >= self.max_steps
        truncated = False

        info = {"violation": violation, "was_clipped": was_clipped, "unsafe_proposal": unsafe_proposal,
                "cost": cost}
        return self._get_obs(), reward, terminated, truncated, info


def make_env(num_days=7, use_safety_shield=True, seed=42, randomize=False, config: EnvConfig = None):
    """
    Convenience factory used by train.py / evaluate.py.
      randomize=False -> fixed profile generated from `seed` (evaluation)
      randomize=True  -> fresh random `num_days` profile every episode (training)
    """
    config = config or EnvConfig()
    config.use_safety_shield = use_safety_shield
    if randomize:
        return MicrogridEnv(config=config, randomize_days=num_days)
    df = generate_synthetic_profile(num_days=num_days, seed=seed)
    return MicrogridEnv(df, config)


if __name__ == "__main__":
    # quick smoke test: random actions for a few steps
    env = make_env(num_days=1)
    obs, _ = env.reset()
    print("Initial obs:", obs)
    for _ in range(5):
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        print(f"action={a[0]:+.2f} soc={obs[0]:.3f} reward={r:.2f} info={info}")
