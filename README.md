# 🔋 Safe Reinforcement Learning for Microgrid Battery Control

A beginner-friendly project that applies **Reinforcement Learning (RL)** to battery energy management in a microgrid.

The project compares a **Safe RL agent** with a **Plain RL agent** and demonstrates how a simple rule-based **Safety Shield** can prevent unsafe battery actions while the RL agent learns to reduce electricity usage from the grid.

---

## 🚀 Project Overview

In a home microgrid, electricity can come from:

* ☀️ Solar generation
* 🔌 The main electricity grid
* 🔋 A battery storage system

The RL agent decides whether the battery should:

* Charge
* Discharge
* Stay idle

The objective is to reduce the amount of electricity purchased from the grid while maintaining safe battery operation.

### The key idea

The project trains and compares two agents:

| Agent        | Safety Shield | Unsafe Actions                     |
| ------------ | ------------- | ---------------------------------- |
| **Safe RL**  | ✅ Enabled     | Corrected before execution         |
| **Plain RL** | ❌ Disabled    | Penalized when limits are violated |

The **Safety Shield** checks the proposed RL action before it reaches the battery and clips actions that would cause the battery's State of Charge (SOC) to exceed its safe limits.

---

## 🧠 How It Works

```text
                 ☀️ Solar
                    │
                    ▼
              ┌─────────────┐
              │ Microgrid   │
              │ Environment │
              └──────┬──────┘
                     │
                     ▼
               ┌───────────┐
               │ RL Agent  │
               │   PPO     │
               └─────┬─────┘
                     │
              Proposed Action
                     │
                     ▼
             ┌──────────────┐
             │   Safety     │
             │    Shield    │
             └──────┬───────┘
                    │
          Safe / Corrected Action
                    │
                    ▼
             ┌─────────────┐
             │   Battery   │
             │    SOC      │
             └──────┬──────┘
                    │
                    ▼
                 🔌 Grid
```

At every time step:

1. Solar generation and household demand are observed.
2. The PPO agent proposes a battery action.
3. The Safety Shield checks whether the action is safe.
4. Unsafe actions are clipped to the allowable range.
5. The battery state is updated.
6. A reward is calculated based on grid usage and safety violations.

---

## ✨ Key Features

* 🤖 **PPO-based Reinforcement Learning**
* 🔋 Battery charge/discharge control
* ☀️ Synthetic solar generation
* 🏠 Synthetic household electricity demand
* 🛡️ Rule-based Safety Shield with a **safety margin** (enforces 15%–90%, hard limits 10%–95%)
* 💸 **Time-of-Use tariff** (4 / 8 / 12 Rs/kWh) + **battery degradation cost**
* 📊 Safe RL vs Plain RL comparison, **5 seeds × 300k steps**, mean ± std
* 🧮 Strong baselines: **No battery**, **Rule-based heuristic**, **Optimal Dynamic Programming**
* 📉 **Training-time violation tracking** (shield ON vs OFF)
* 📈 Evaluation plots and summary CSV
* 🌐 Optional Streamlit dashboard
* 💻 Standalone offline HTML dashboard
* 🧪 No external dataset required

---

## 📁 Project Structure

```text
Safe-Reinforcement-Learning-for-Microgrid-Battery-Control/
│
├── data_utils.py
├── safety_shield.py
├── microgrid_env.py
├── baselines.py
├── train.py
├── plot_training.py
├── evaluate.py
├── dashboard.py
├── .streamlit/config.toml       # dashboard theme
├── build_dashboard.py
├── dashboard_template.html
├── dashboard.html
├── requirements.txt
├── README.md
│
├── models/                       # ppo_{safe,unsafe}_seed{0..4}.zip
│
└── results/
    ├── training_logs/            # per-seed training-time safety logs
    ├── training_violations.png
    ├── training_summary.csv
    ├── comparison.png
    ├── tou_behaviour.png
    ├── summary.csv
    └── per_seed.csv
```

### File Description

| File                          | Description                                                        |
| ----------------------------- | ------------------------------------------------------------------ |
| `data_utils.py`               | Synthetic solar / demand profiles + Time-of-Use tariff             |
| `safety_shield.py`            | Rule-based battery safety layer (with 5% safety margin)            |
| `microgrid_env.py`            | Custom Gymnasium environment (ToU price + degradation cost)        |
| `baselines.py`                | No-battery, rule-based heuristic and optimal DP controllers        |
| `train.py`                    | Trains Safe / Plain PPO agents over several seeds (in parallel) and logs training-time violations |
| `plot_training.py`            | Plots cumulative training-time violations, shield ON vs OFF        |
| `evaluate.py`                 | Evaluates all controllers on unseen test weeks, mean ± std         |
| `dashboard.py`                | Optional Streamlit dashboard for demonstration                     |
| `dashboard.html`              | Standalone browser-based dashboard                                 |
| `build_dashboard.py`          | Regenerates the HTML dashboard using latest results                |
| `requirements.txt`            | Python dependencies required to run the project                    |

---

## 🛠️ Tech Stack

**Programming Language**

* Python

**Machine Learning / RL**

* Stable-Baselines3
* PPO (Proximal Policy Optimization)

**Environment**

* Gymnasium
* Custom Python-based microgrid simulator

**Data & Visualization**

* NumPy
* Pandas
* Matplotlib

**Dashboard**

* Streamlit
* HTML
* JavaScript

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/dhruvbajaj13/Safe-Reinforcement-Learning-for-Microgrid-Battery-Control.git

cd Safe-Reinforcement-Learning-for-Microgrid-Battery-Control
```

### 2. Create a virtual environment

#### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### Step 1 — Train the Agents

Full experiment (5 seeds × 300k steps per agent, runs spread over all CPU cores, ~15 min on 4 cores):

```bash
python train.py
```

For a quick test:

```bash
python train.py --timesteps 20000 --seeds 0 1
```

Training saves `models/ppo_{safe,unsafe}_seed{k}.zip` and a training-time safety
log per run in `results/training_logs/`.

### Step 1b — Plot training-time violations

```bash
python plot_training.py
```

This produces `results/training_violations.png` and `results/training_summary.csv`.

---

### Step 2 — Evaluate the Agents

```bash
python evaluate.py
```

This generates:

```text
results/summary.csv        one row per controller (mean / std)
results/per_seed.csv       every controller × training seed × test week
results/comparison.png     cost bars, SOC trace, cumulative cost
results/tou_behaviour.png  what each controller does at each hour of the day
```

All controllers (Safe RL, Plain RL, No battery, Rule-based, Optimal DP, Random)
are evaluated on 5 unseen test weeks.

---

### Step 3 — Streamlit Dashboard

Run:

```bash
streamlit run dashboard.py
```

The dashboard can be used to demonstrate the project during a **viva or project presentation**.

* **Sidebar parameters** (controller, model seed, test-week seed, horizon, ToU prices,
  degradation cost, shield window, initial SOC) **re-run the simulation**, so the
  curves change shape. The RL models were trained with the default values, so changing
  them shows how well the trained policy generalises.
* **Inspect hour t slider**: each chart is drawn solid up to hour t and faded after it,
  with a cursor and markers at t. The second row of tiles shows that hour's SOC,
  proposed vs executed action, tariff, grid import and cost so far.
* **Tabs**: time series (SOC with hard/shield limits, power flows, cumulative cost vs
  other controllers), hour-of-day profile, a step-by-step log, and training results.

---

### Step 4 — Standalone HTML Dashboard

Generate the latest dashboard:

```bash
python build_dashboard.py
```

Then open:

```text
dashboard.html
```

The dashboard works directly in a browser and does not require a server or external CDN.

---

## 📊 Experimental Comparison

The main experiment compares:

### Safe RL

```text
RL Action
    ↓
Safety Shield
    ↓
Corrected Safe Action
    ↓
Battery
```

### Plain RL

```text
RL Action
    ↓
Battery
```

The comparison can be used to study:

* Grid electricity consumption
* Battery SOC behavior
* Unsafe actions
* Reward obtained by the agents
* Effect of safety constraints

---

## 📊 Results (5 seeds × 300k steps, 5 unseen test weeks)

Setup: 10 kWh / 3 kW battery, ToU tariff **4 / 8 / 12 Rs/kWh** (off-peak 22–06h /
normal / peak 17–22h), degradation cost **1 Rs per kWh of throughput**, hard SOC
limits **10%–95%**, shield limits **15%–90%**. All numbers are per 7-day week,
averaged over 5 unseen test weeks; RL rows are mean ± std over 5 training seeds.

### 1. Training-time safety (the main claim)

![training violations](results/training_violations.png)

| Agent | Hard-limit violations during 300k training steps | Unsafe actions proposed by the policy |
|---|---|---|
| **Safe RL (shield ON)**  | **0 ± 0** | 121,828 ± 13,187 (all intercepted) |
| Plain RL (shield OFF)    | 5,732 ± 400 | 5,732 ± 400 |

The shielded agent proposes over a hundred thousand unsafe actions while learning,
and **none of them reaches the battery**. The plain agent learns to avoid the
penalty only after thousands of real violations. On a real battery, those would
have been thousands of over-charge or deep-discharge events.

### 2. Cost vs strong baselines

![comparison](results/comparison.png)

| Controller | Weekly cost (Rs) | Violations | Cycles/day | Gap to optimal | Savings captured* |
|---|---|---|---|---|---|
| No battery                      | 1843.1 | 0 | 0.00 | 43.4% | 0% |
| Random (shield OFF)             | 2298.7 | 58.4 | 1.41 | 78.9% | −81.8% |
| Plain RL (shield OFF)           | 1568.5 ± 34.3 | 0 | 0.67 | 22.0% | 49.3 ± 6.2% |
| Rule-based heuristic (shielded) | 1352.5 | 0 | 1.06 | 5.2% | 87.9% |
| **Safe RL (shield ON)**         | **1394.6 ± 22.8** | **0** | 0.92 | **8.5%** | **80.4 ± 4.1%** |
| Optimal DP (perfect foresight)  | 1285.4 | 0 | 1.39 | 0% | 100% |

\* Savings captured = (cost_no_battery − cost) / (cost_no_battery − cost_DP).

**Takeaways (stated honestly):**

* The safe RL agent is **within 8.5% of the optimal DP cost** and captures **~80% of
  the achievable savings**, with zero violations, using no forecast at all (DP knows
  the whole week in advance).
* Safe RL beats Plain RL clearly (1395 vs 1569 Rs/week) and is far more consistent
  across seeds. The shield removes the need to learn the safety boundary by trial and
  error, so the agent can focus on the economics.
* A well-tuned **rule-based heuristic is still slightly better (5.2% gap)** in this
  simple synthetic setting. RL does not beat good domain rules here. Its advantage is
  that nobody had to hand-tune it, and that it can adapt to new tariffs or loads by
  retraining.

### 3. Time-of-Use behaviour and degradation

![ToU behaviour](results/tou_behaviour.png)

The safe agent learned to **fill the battery from midday solar, hold it until the
12 Rs evening peak, and empty it during 17–22h**. Because of the degradation cost it
does **not** do the extra night-time grid-charge cycle that DP uses for the morning
peak, since that cycle saves very little after the wear cost. As a result it averages
**0.92 equivalent full cycles/day vs 1.39 for DP**.

### Note on shield + learning

With a hard shield alone, 3 of 5 seeds got stuck. They learned "always ask to
discharge", the shield clipped that request to ~0 at the 15% floor, and since a
clipped action has no effect on the reward, PPO got no gradient to escape. Adding a
small training-only penalty proportional to `|proposed − executed|`
(`intervention_penalty = 5`) fixed this: all 5 seeds converge. The penalty is not
included in any reported cost.

---

## 🛡️ Why Use a Safety Shield?

A reinforcement learning agent may initially produce actions that are not physically valid.

For example:

```text
Battery SOC = 89%,  RL Agent Action → Charge hard

Without Shield:
SOC → beyond 95% hard limit ❌

With Shield (margin):
Action is clipped so SOC stops at 90% ✅
→ 5% buffer below the 95% hard limit, so round-off
  or model error can never cause a violation
```

The important property of the safety layer is that it operates **independently of how well the RL policy has learned**.

This means battery safety can still be enforced even when the agent is poorly trained or produces unexpected actions.

---

## 📈 Experiment Parameters

Several parameters can be modified to study system behavior:

```text
ToU prices (data_utils.py: TOU_OFFPEAK/NORMAL/PEAK_PRICE)
degradation_cost_per_kwh
unsafe_penalty
shield_soc_min / shield_soc_max (safety margin)
battery capacity
maximum battery power
number of training timesteps / seeds
```

Changing these parameters can be useful for a **sensitivity analysis** in a B.Tech report.

---

## 🧪 Synthetic Data

The project does not require downloading an external dataset.

`data_utils.py` generates synthetic profiles containing:

```text
solar_kw
demand_kw
```

This keeps the project lightweight and makes experimentation easier.

A real-world solar/load dataset can be integrated later using the same data format.

---

## 🔬 Original Research vs This Implementation

| Original Research Project         | This Implementation                       |
| --------------------------------- | ----------------------------------------- |
| OpenModelica + FMU simulation     | Pure Python simulation                    |
| Complex microgrid model           | Simplified battery + solar + demand model |
| OpenModelica Gym integration      | Custom Gymnasium environment              |
| Polytope / feasible-set safeguard | Rule-based Safety Shield                  |
| PPO reinforcement learning        | PPO reinforcement learning                |
| Optuna + MongoDB experiments      | CSV-based experiment results              |

The goal is not to reproduce the complete research system, but to provide a **simplified and understandable implementation of the core safe-RL concept**.

---

## 🚀 Future Improvements

Possible extensions include:

* Replace synthetic profiles with real solar/load datasets
* Add EV charging to the microgrid
* Support multiple batteries
* Add solar/load forecasting
* Compare PPO with SAC or DDPG
* Add more advanced safety constraints
* Introduce real-time (hourly market) energy pricing
* Add solar export (feed-in tariff)
* Improve the dashboard with additional experiment visualizations

---

## 🎓 Academic Context

This project is designed as a **beginner-friendly B.Tech implementation** of Safe Reinforcement Learning for energy management.

It demonstrates concepts from:

* Reinforcement Learning
* PPO
* Energy Storage Systems
* Microgrids
* Constraint Handling
* Safe AI
* Simulation

---

