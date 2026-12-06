"""
safety_shield.py
-----------------
This is the "safe" part of Safe RL. It plays the same role as the
polytope/feasible-set safeguard in the original research repo, but with plain
bounds-checking instead of control-theory math.

The idea: whatever action the RL agent proposes, we PREDICT what battery
state-of-charge (SOC) it would lead to. If that predicted SOC would leave the
shield's operating window, we clip the action to the largest value that keeps
SOC inside the window.

Two sets of limits (safety margin)
----------------------------------
  * HARD limits   [soc_min, soc_max]               = 10% - 95%
      Physical/manufacturer limits. Leaving this window counts as a
      SAFETY VIOLATION in every experiment.
  * SHIELD limits [shield_soc_min, shield_soc_max] = 15% - 90%
      The tighter window the shield actually enforces. The 5% buffer on each
      side absorbs model mismatch and floating-point round-off, so the shielded
      agent never even touches the hard limits. (Without the margin the shield
      targeted exactly 10%, and round-off like 0.0999999 was being counted as
      a violation.)
"""

from dataclasses import dataclass


@dataclass
class BatteryParams:
    capacity_kwh: float = 10.0     # total usable battery capacity
    max_power_kw: float = 3.0      # max charge/discharge power
    efficiency: float = 0.95       # one-way charge / discharge efficiency
    soc_min: float = 0.10          # HARD limit: below this = violation
    soc_max: float = 0.95          # HARD limit: above this = violation
    shield_soc_min: float = 0.15   # shield's internal (tighter) lower limit
    shield_soc_max: float = 0.90   # shield's internal (tighter) upper limit
    dt_hours: float = 1.0          # length of one simulation step


def predict_next_soc(soc: float, action: float, params: BatteryParams) -> float:
    """
    action is in [-1, 1]: -1 = full discharge, +1 = full charge.
    Returns the SOC (0-1) that would result from applying `action` for one step.
    """
    power_kw = action * params.max_power_kw
    if power_kw >= 0:  # charging: some energy is lost to inefficiency
        delta_soc = (power_kw * params.efficiency * params.dt_hours) / params.capacity_kwh
    else:               # discharging: need MORE stored energy than delivered
        delta_soc = (power_kw / params.efficiency * params.dt_hours) / params.capacity_kwh
    return soc + delta_soc


def soc_change_to_action(delta_soc: float, params: BatteryParams) -> float:
    """Inverse of predict_next_soc: the action that changes SOC by `delta_soc`."""
    if delta_soc >= 0:
        power_kw = (delta_soc * params.capacity_kwh) / (params.efficiency * params.dt_hours)
    else:
        power_kw = (delta_soc * params.capacity_kwh * params.efficiency) / params.dt_hours
    return power_kw / params.max_power_kw


def is_hard_violation(soc: float, params: BatteryParams) -> bool:
    return soc < params.soc_min or soc > params.soc_max


def shield_action(soc: float, action: float, params: BatteryParams) -> tuple[float, bool]:
    """
    Core safety function.

    Returns:
        safe_action: the (possibly modified) action that keeps SOC inside the
                      shield window [shield_soc_min, shield_soc_max], which is
                      strictly inside the hard window -> zero violations.
        was_clipped:  True if the agent's original action had to be corrected
    """
    lo, hi = params.shield_soc_min, params.shield_soc_max
    predicted_soc = predict_next_soc(soc, action, params)

    if lo <= predicted_soc <= hi:
        return action, False  # already safe, nothing to do

    # Unsafe -> find the boundary action that lands exactly on the shield limit.
    target_soc = hi if predicted_soc > hi else lo
    safe_action = soc_change_to_action(target_soc - soc, params)
    safe_action = max(-1.0, min(1.0, safe_action))  # keep inside actuator limits too
    return safe_action, True


if __name__ == "__main__":
    # quick manual sanity check
    p = BatteryParams()
    print("Battery almost full (soc=0.89), agent wants to charge hard (action=1.0):")
    print(" ->", shield_action(0.89, 1.0, p))

    print("Battery almost empty (soc=0.16), agent wants to discharge hard (action=-1.0):")
    print(" ->", shield_action(0.16, -1.0, p))

    print("Battery mid (soc=0.5), agent wants action=0.3 (should be untouched):")
    print(" ->", shield_action(0.5, 0.3, p))
