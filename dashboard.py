"""
dashboard.py
------------
Interactive Streamlit dashboard for the Safe RL microgrid project.

Every sidebar parameter (controller, test week, tariff, degradation cost,
shield limits, ...) RE-RUNS the simulation, so the charts change shape.
The "Inspect hour" slider scrubs through the episode: the trajectory up to
the selected hour is drawn solid, the rest faded, with a cursor + markers on
every chart and a per-step breakdown table.

Run with:
    streamlit run dashboard.py

Requires trained models in models/ (run train.py first, or use the committed ones).
"""

import glob
import os
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from stable_baselines3 import PPO

from baselines import run_policy, no_battery_policy, make_rule_based_policy, make_dp_policy
from data_utils import generate_synthetic_profile, tou_price
from microgrid_env import EnvConfig, MicrogridEnv
from safety_shield import BatteryParams

st.set_page_config(page_title="Safe RL Microgrid | Battery Control Dashboard", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px;}
  h1 {font-size: 1.55rem !important; font-weight: 650; margin-bottom: 0 !important;}
  .subtitle {color: #6b7280; font-size: 0.88rem; margin-bottom: 1.1rem;}
  .section {font-size: 0.78rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
            color: #6b7280; border-bottom: 1px solid #e5e7eb; padding-bottom: 4px; margin: 1.1rem 0 .6rem;}
  .kpis {display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 10px; margin-bottom: 6px;}
  .kpi {background: #f8fafc; border: 1px solid #e2e8f0; border-left: 3px solid #1e3a8a; border-radius: 4px;
        padding: 8px 12px;}
  .kpi .l {font-size: 0.68rem; font-weight: 600; color: #64748b; text-transform: uppercase; letter-spacing: .05em;
           white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
  .kpi .v {font-size: 0.98rem; overflow: hidden; text-overflow: ellipsis; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
           color: #0f172a; margin-top: 2px; white-space: nowrap;}
  .kpi .n {font-size: 0.7rem; color: #64748b; margin-top: 1px; white-space: nowrap;}
  .kpi.good {border-left-color: #15803d;} .kpi.bad {border-left-color: #dc2626;} .kpi.warn {border-left-color: #d97706;}
  section[data-testid="stSidebar"] {min-width: 310px;}
  .stTabs [data-baseweb="tab"] {font-size: 0.86rem;}
</style>
""", unsafe_allow_html=True)

MODELS_DIR = "models"
C = {"safe": "#15803d", "unsafe": "#dc2626", "rule": "#d97706", "dp": "#2563eb", "none": "#6b7280",
     "solar": "#eab308", "demand": "#334155", "battery": "#15803d", "grid": "#dc2626"}
CONTROLLERS = {
    "Safe RL (PPO + shield)": "safe",
    "Plain RL (PPO, no shield)": "unsafe",
    "Rule-based heuristic (shielded)": "rule",
    "Optimal DP (perfect foresight)": "dp",
    "No battery": "none",
}
LABEL = {v: k for k, v in CONTROLLERS.items()}


def kpi_row(items):
    """items: list of (label, value, note, kind) -> one responsive row of KPI cards."""
    html = "".join(f"<div class='kpi {kind}'><div class='l'>{l}</div><div class='v'>{v}</div>"
                   f"<div class='n'>{n or '&nbsp;'}</div></div>" for l, v, n, kind in items)
    st.markdown(f"<div class='kpis'>{html}</div>", unsafe_allow_html=True)


def seeds_for(tag):
    out = [int(re.search(r"seed(\d+)", p).group(1)) for p in glob.glob(os.path.join(MODELS_DIR, f"ppo_{tag}_seed*.zip"))]
    return sorted(out)


@st.cache_resource
def load_model(tag, seed):
    return PPO.load(os.path.join(MODELS_DIR, f"ppo_{tag}_seed{seed}.zip"), device="cpu")


@st.cache_data(show_spinner=False)
def simulate(controller, train_seed, week_seed, days, prices, deg_cost, shield_lo, shield_hi, init_soc):
    df = generate_synthetic_profile(num_days=days, seed=week_seed)
    df["price"] = tou_price(df["hour_of_day"].to_numpy(), *prices)
    battery = BatteryParams(shield_soc_min=shield_lo, shield_soc_max=shield_hi)
    cfg = EnvConfig(degradation_cost_per_kwh=deg_cost, initial_soc=init_soc, battery=battery,
                    use_safety_shield=(controller != "unsafe"))
    env = MicrogridEnv(df, cfg)

    if controller in ("safe", "unsafe"):
        model = load_model(controller, train_seed)

        def policy(e, obs):
            return float(model.predict(obs, deterministic=True)[0][0])
    elif controller == "rule":
        policy = make_rule_based_policy()
    elif controller == "dp":
        policy = make_dp_policy(env)
    else:
        policy = no_battery_policy
    out = run_policy(env, policy)
    out["cum_cost"] = out["cost"].cumsum()
    out["cum_violations"] = out["violation"].cumsum()
    out["soc_after"] = out["soc"].shift(-1).fillna(env.soc)
    return out


# ---------------------------------------------------------------------------
# Sidebar: simulation parameters
# ---------------------------------------------------------------------------
sb = st.sidebar
sb.markdown("### Simulation parameters")
sb.caption("Every change re-runs the simulation.")

ctrl_label = sb.selectbox("Controller", list(CONTROLLERS), index=0)
ctrl = CONTROLLERS[ctrl_label]
train_seed = 0
if ctrl in ("safe", "unsafe"):
    avail = seeds_for(ctrl)
    if not avail:
        st.error("No trained models found in models/. Run `python train.py` first.")
        st.stop()
    train_seed = sb.selectbox("Training seed (model)", avail, index=0)

compare = sb.multiselect("Compare cumulative cost with",
                         [k for k in CONTROLLERS if CONTROLLERS[k] != ctrl],
                         default=[k for k in ("No battery", "Optimal DP (perfect foresight)") if CONTROLLERS[k] != ctrl])

sb.markdown("**Test scenario**")
week_seed = sb.number_input("Profile seed (999-1003 = evaluation weeks)", 0, 100_000, 999, step=1)
days = sb.slider("Horizon (days)", 1, 14, 7)
init_soc = sb.slider("Initial SOC", 0.15, 0.90, 0.50, 0.05)

sb.markdown("**Time-of-Use tariff (Rs/kWh)**")
p_off = sb.slider("Off-peak 22:00-06:00", 1.0, 15.0, 4.0, 0.5)
p_norm = sb.slider("Normal 06:00-17:00", 1.0, 15.0, 8.0, 0.5)
p_peak = sb.slider("Peak 17:00-22:00", 1.0, 20.0, 12.0, 0.5)

sb.markdown("**Battery & safety**")
deg_cost = sb.slider("Degradation cost (Rs per kWh throughput)", 0.0, 5.0, 1.0, 0.25)
shield_lo, shield_hi = sb.slider("Shield SOC window (hard limits: 10%-95%)", 0.10, 0.95, (0.15, 0.90), 0.01)
sb.caption("RL models were trained with the defaults (4/8/12 Rs, 1 Rs/kWh, 15-90%). "
           "Changing them tests how the trained policy generalises.")

params = dict(train_seed=train_seed, week_seed=int(week_seed), days=days, prices=(p_off, p_norm, p_peak),
              deg_cost=deg_cost, shield_lo=shield_lo, shield_hi=shield_hi, init_soc=init_soc)

with st.spinner("Simulating..."):
    df = simulate(ctrl, **params)
    others = {CONTROLLERS[k]: simulate(CONTROLLERS[k], **params) for k in compare}
    dp_df = others.get("dp") if ctrl != "dp" else df
    if dp_df is None:
        dp_df = simulate("dp", **params)
    none_df = others.get("none") if ctrl != "none" else df
    if none_df is None:
        none_df = simulate("none", **params)

# ---------------------------------------------------------------------------
# Header + episode KPIs
# ---------------------------------------------------------------------------
st.markdown("<h1>Safe Reinforcement Learning for Microgrid Battery Control</h1>", unsafe_allow_html=True)
st.markdown(f"<div class='subtitle'>Controller: <b>{ctrl_label}</b>"
            f"{f' &middot; model seed {train_seed}' if ctrl in ('safe', 'unsafe') else ''}"
            f" &middot; profile seed {int(week_seed)} &middot; {days} days ({len(df)} h) &middot; "
            f"10 kWh / 3 kW battery &middot; hard SOC limits 10%-95%</div>", unsafe_allow_html=True)

total = df["cost"].sum()
dp_total, none_total = dp_df["cost"].sum(), none_df["cost"].sum()
gap = 100 * (total - dp_total) / dp_total if dp_total else 0.0
captured = 100 * (none_total - total) / (none_total - dp_total) if none_total != dp_total else 0.0

st.markdown("<div class='section'>Episode summary</div>", unsafe_allow_html=True)
n_viol = int(df["violation"].sum())
kpi_row([
    ("Total cost", f"{total:,.1f} Rs", "grid + degradation", ""),
    ("Grid energy cost", f"{df['grid_cost'].sum():,.1f} Rs", f"{df['grid_power_kw'].sum():,.0f} kWh imported", ""),
    ("Degradation cost", f"{df['degradation_cost'].sum():,.1f} Rs", f"{df['throughput_kwh'].sum():,.0f} kWh throughput", ""),
    ("Violations", f"{n_viol}", "SOC outside 10%-95%", "bad" if n_viol else "good"),
    ("Shield interventions", f"{int(df['was_clipped'].sum())}", "actions corrected", ""),
    ("Cycles per day", f"{df['throughput_kwh'].sum() / 20 / days:.2f}", "equivalent full cycles", ""),
    ("Gap to optimal (DP)", f"{gap:+.1f}%", f"{captured:.0f}% of max savings", "good" if gap < 10 else "warn"),
])

# ---------------------------------------------------------------------------
# Timestep inspector
# ---------------------------------------------------------------------------
st.markdown("<div class='section'>Timestep inspector</div>", unsafe_allow_html=True)
t = st.slider("Inspect hour t", 0, len(df) - 1, min(len(df) - 1, 19), key=f"t_{len(df)}",
              help="Trajectory up to t is solid, the rest is faded. All charts and the tables below follow t.")
row = df.iloc[t]
day, hour = divmod(int(row["step"]), 24)

kpi_row([
    ("Time", f"Day {day + 1} &middot; {hour:02d}:00", f"step {t}", ""),
    ("SOC", f"{row['soc']*100:.1f}% &rarr; {row['soc_after']*100:.1f}%", "start &rarr; end of hour", ""),
    ("Proposed action", f"{row['proposed_action']:+.3f}", "agent output [-1, 1]", ""),
    ("Executed action", f"{row['action']:+.3f}", "corrected by shield" if row["was_clipped"] else "unchanged",
     "warn" if row["was_clipped"] else ""),
    ("Tariff", f"{row['price']:.1f} Rs/kWh", f"solar {row['solar_kw']:.2f} / load {row['demand_kw']:.2f} kW", ""),
    ("Grid import", f"{row['grid_power_kw']:.2f} kW", f"battery {row['battery_kw']:+.2f} kW", ""),
    ("Cumulative cost to t", f"{row['cum_cost']:,.1f} Rs", f"{100 * row['cum_cost'] / total:.0f}% of episode" if total else "", ""),
])


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
x = df["step"].to_numpy()
price = df["price"].to_numpy()
main_color = C[ctrl]
pmax, pmin = price.max(), price.min()


def base_fig(title, height, ytitle):
    f = go.Figure()
    # tariff shading: contiguous peak / off-peak blocks
    if pmax > pmin:
        for target, color, op in ((pmax, "#dc2626", 0.06), (pmin, "#2563eb", 0.05)):
            mask = price == target
            i = 0
            while i < len(mask):
                if mask[i]:
                    j = i
                    while j + 1 < len(mask) and mask[j + 1]:
                        j += 1
                    f.add_vrect(x0=i - 0.5, x1=j + 0.5, fillcolor=color, opacity=op, line_width=0, layer="below")
                    i = j + 1
                else:
                    i += 1
    f.add_vline(x=t, line=dict(color="#0f172a", width=1, dash="dash"))
    f.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=14, color="#1f2937")),
        height=height, template="plotly_white", margin=dict(l=64, r=230, t=42, b=58, autoexpand=False),
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12),
        legend=dict(orientation="v", x=1.01, y=1, xanchor="left", font=dict(size=11),
                    bgcolor="rgba(255,255,255,0)"),
        hovermode="x unified", xaxis=dict(range=[-0.5, len(df) - 0.5], dtick=24 if len(df) > 48 else 6,
                                          title="Hour of episode", showline=True, linecolor="#cbd5e1",
                                          gridcolor="#eef2f7"),
        yaxis=dict(title=ytitle, showline=True, linecolor="#cbd5e1", gridcolor="#eef2f7"),
    )
    return f


def add_split(f, y, name, color, width=2.0, dash=None, marker=True, hover="%{y:.2f}"):
    """Solid line up to t, faded after t, marker at t."""
    f.add_trace(go.Scatter(x=x[:t + 1], y=y[:t + 1], mode="lines", name=name, legendgroup=name,
                           line=dict(color=color, width=width, dash=dash),
                           hovertemplate=f"{name}: {hover}<extra></extra>"))
    f.add_trace(go.Scatter(x=x[t:], y=y[t:], mode="lines", legendgroup=name, showlegend=False, hoverinfo="skip",
                           line=dict(color=color, width=max(1.0, width * 0.6), dash=dash), opacity=0.22))
    if marker:
        f.add_trace(go.Scatter(x=[t], y=[y[t]], mode="markers", legendgroup=name, showlegend=False,
                               hoverinfo="skip", marker=dict(size=10, color=color, line=dict(color="white", width=2))))


# --- SOC chart
fig_soc = base_fig("Battery state of charge", 360, "SOC")
add_split(fig_soc, df["soc"].to_numpy(), "SOC", main_color, 2.4, hover="%{y:.1%}")
for yv, dash, col, name in ((0.10, "dash", "#dc2626", "Hard limits 10% / 95%"), (0.95, "dash", "#dc2626", None),
                            (shield_lo, "dot", "#64748b", f"Shield {shield_lo:.0%} / {shield_hi:.0%}"),
                            (shield_hi, "dot", "#64748b", None)):
    fig_soc.add_trace(go.Scatter(x=[-0.5, len(df) - 0.5], y=[yv, yv], mode="lines", hoverinfo="skip",
                                 name=name or "", showlegend=name is not None, legendgroup=f"lim{col}",
                                 line=dict(color=col, dash=dash, width=1)))
clipped = df[(df["was_clipped"]) & (df["step"] <= t)]
fig_soc.add_trace(go.Scatter(x=clipped["step"], y=clipped["soc"], mode="markers", name="Shield intervention",
                             hovertemplate="shield corrected action<extra></extra>",
                             marker=dict(symbol="triangle-up", size=7, color="#7c3aed")))
viol = df[(df["violation"]) & (df["step"] <= t)]
fig_soc.add_trace(go.Scatter(x=viol["step"], y=viol["soc"], mode="markers", name="Hard-limit violation",
                             hovertemplate="VIOLATION<extra></extra>",
                             marker=dict(symbol="x", size=9, color="#dc2626", line=dict(width=2))))
fig_soc.update_yaxes(range=[0, 1.02], tickformat=".0%")

# --- power chart
fig_pw = base_fig("Power flows", 330, "kW")
for col, name, color, dash in (("solar_kw", "Solar", C["solar"], None), ("demand_kw", "Demand", C["demand"], None),
                               ("battery_kw", "Battery (+chg / -dis)", C["battery"], None),
                               ("grid_power_kw", "Grid import", C["grid"], "dot")):
    add_split(fig_pw, df[col].to_numpy(), name, color, 1.8, dash)
fig_pw.add_hline(y=0, line=dict(color="#94a3b8", width=0.8))

# --- cumulative cost chart
fig_cost = base_fig("Cumulative cost", 330, "Rs")
for tag, d in [(ctrl, df)] + list(others.items()):
    add_split(fig_cost, d["cum_cost"].to_numpy(), LABEL[tag], C[tag], 2.4 if tag == ctrl else 1.5,
              hover="%{y:,.1f} Rs")

tab_ts, tab_hod, tab_tbl, tab_res = st.tabs(["Time series", "Hour-of-day profile", "Step log", "Training results"])

with tab_ts:
    cfg = {"displaylogo": False}
    st.plotly_chart(fig_soc, width="stretch", config=cfg)
    st.plotly_chart(fig_pw, width="stretch", config=cfg)
    st.plotly_chart(fig_cost, width="stretch", config=cfg)
    st.caption("Shading: red = peak tariff, blue = off-peak. Solid = up to the inspected hour, faded = after it. "
               "Triangles = shield corrected the action; crosses = hard-limit violation.")

with tab_hod:
    upto = df.iloc[: t + 1]
    hod = upto.groupby("hour").agg(battery_kw=("battery_kw", "mean"), soc=("soc", "mean")).reindex(range(24))
    hod_price = df.groupby("hour")["price"].mean().reindex(range(24))

    def hod_fig(title, ytitle):
        f = go.Figure()
        for h, p in hod_price.items():
            if pmax > pmin and p == pmax:
                f.add_vrect(x0=h - 0.5, x1=h + 0.5, fillcolor="#dc2626", opacity=0.07, line_width=0, layer="below")
            elif pmax > pmin and p == pmin:
                f.add_vrect(x0=h - 0.5, x1=h + 0.5, fillcolor="#2563eb", opacity=0.06, line_width=0, layer="below")
        f.add_vline(x=hour, line=dict(color="#0f172a", dash="dash", width=1))
        f.update_layout(title=dict(text=title, x=0, font=dict(size=14, color="#1f2937")), height=360,
                        template="plotly_white", margin=dict(l=60, r=20, t=42, b=50), showlegend=False,
                        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12),
                        xaxis=dict(range=[-0.5, 23.5], dtick=3, title="Hour of day", showline=True,
                                   linecolor="#cbd5e1"),
                        yaxis=dict(title=ytitle, showline=True, linecolor="#cbd5e1", gridcolor="#eef2f7"))
        return f

    h1, h2 = st.columns(2)
    f_b = hod_fig("Mean battery power by hour of day", "kW (+charge / -discharge)")
    f_b.add_trace(go.Bar(x=hod.index, y=hod["battery_kw"], hovertemplate="%{x}:00  %{y:+.2f} kW<extra></extra>",
                         marker_color=[C["safe"] if v >= 0 else C["unsafe"] for v in hod["battery_kw"].fillna(0)]))
    f_b.add_hline(y=0, line=dict(color="#94a3b8", width=0.8))
    h1.plotly_chart(f_b, width="stretch", config={"displaylogo": False})
    f_s = hod_fig("Mean SOC by hour of day", "SOC")
    f_s.add_trace(go.Scatter(x=hod.index, y=hod["soc"], mode="lines+markers", line=dict(color=main_color, width=2),
                             hovertemplate="%{x}:00  %{y:.1%}<extra></extra>"))
    f_s.update_yaxes(range=[0, 1], tickformat=".0%")
    h2.plotly_chart(f_s, width="stretch", config={"displaylogo": False})
    st.caption(f"Averages over episode hours 0..{t} (follows the inspector slider). "
               f"Red band = peak tariff ({pmax:.1f} Rs/kWh), blue = off-peak ({pmin:.1f} Rs/kWh).")

with tab_tbl:
    lo = max(0, t - 12)
    cols = ["step", "hour", "price", "solar_kw", "demand_kw", "soc", "proposed_action", "action", "was_clipped",
            "violation", "battery_kw", "grid_power_kw", "grid_cost", "degradation_cost", "cum_cost"]
    names = {"step": "Step", "hour": "Hour", "price": "Tariff [Rs/kWh]", "solar_kw": "Solar [kW]",
             "demand_kw": "Demand [kW]", "soc": "SOC", "proposed_action": "Proposed a", "action": "Executed a",
             "was_clipped": "Shield", "violation": "Violation", "battery_kw": "Battery [kW]",
             "grid_power_kw": "Grid [kW]", "grid_cost": "Grid cost [Rs]", "degradation_cost": "Degr. cost [Rs]",
             "cum_cost": "Cum. cost [Rs]"}
    view = df.loc[lo:t + 12, cols].rename(columns=names)
    st.dataframe(
        view.style.format({c: "{:.3f}" for c in view.columns if view[c].dtype.kind == "f"})
            .apply(lambda r: ["background-color: #e0e7ff" if r["Step"] == t else "" for _ in r], axis=1),
        width="stretch", hide_index=True, height=520)
    st.caption("Window of +-12 h around the inspected hour (highlighted).")

with tab_res:
    summary_path, train_path = os.path.join("results", "summary.csv"), os.path.join("results", "training_summary.csv")
    if os.path.exists(train_path):
        st.markdown("**Training-time safety (5 seeds x 300k steps)**")
        st.dataframe(pd.read_csv(train_path).round(1), width="stretch", hide_index=True)
    if os.path.exists(summary_path):
        st.markdown("**Evaluation on 5 unseen weeks (default parameters)**")
        sm = pd.read_csv(summary_path)
        keep = ["controller", "total_cost_mean", "total_cost_std", "violations_mean", "cycles_per_day_mean",
                "gap_to_optimal_pct_mean", "savings_captured_pct_mean"]
        st.dataframe(sm[keep].round(2), width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    for col_, img in ((c1, "training_violations.png"), (c2, "comparison.png")):
        p = os.path.join("results", img)
        if os.path.exists(p):
            col_.image(p, width="stretch")
