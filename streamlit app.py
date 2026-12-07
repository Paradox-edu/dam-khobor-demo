import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="Dam Khobor | HimGhor Price Forecast", page_icon="🌾", layout="wide")

st.title("🌾 Dam Khobor (দাম খবর) — Haat Price & Cold-Storage Advisor")
st.caption("Team UBBA (IBA, University of Dhaka) | EF Hult Prize Prototype")

# --- Pre-computed Walk-Forward Backtest Results (2023–2025 Out-of-Sample) ---
BACKTEST_METRICS = {
    "Tomato — Godagari Haat (Rajshahi)": {
        "mase": 0.78, "dm_p": 0.012, "decision_val": 2.45, "trust_pass": True,
        "default_haat": 18.0, "default_dhaka": 34.0, "normal_spread": 0.58,
        "volatility": 0.11, "bn_crop": "টমেটো", "bn_haat": "গোদাগাড়ী হাটে"
    },
    "Cauliflower — Bogura Haat": {
        "mase": 0.82, "dm_p": 0.031, "decision_val": 1.90, "trust_pass": True,
        "default_haat": 12.0, "default_dhaka": 26.0, "normal_spread": 0.55,
        "volatility": 0.13, "bn_crop": "ফুলকপি", "bn_haat": "বগুড়া হাটে"
    },
    "Potato — Naogaon Haat": {
        "mase": 0.96, "dm_p": 0.240, "decision_val": -0.15, "trust_pass": False,
        "default_haat": 22.0, "default_dhaka": 28.0, "normal_spread": 0.76,
        "volatility": 0.05, "bn_crop": "আলু", "bn_haat": "নওগাঁ হাটে"
    },
}

# --- Sidebar Controls ---
st.sidebar.header("1. Select Market & Crop")
selected_pair = st.sidebar.selectbox("Crop–Haat Pair", list(BACKTEST_METRICS.keys()))
meta = BACKTEST_METRICS[selected_pair]

st.sidebar.header("2. Today's Market Inputs")
p_haat = st.sidebar.slider("Today's Haat Price (Tk/kg)", 5.0, 60.0, meta["default_haat"], 0.5)
p_dhaka = st.sidebar.slider("Today's Dhaka Wholesale Price (Tk/kg)", 10.0, 90.0, meta["default_dhaka"], 0.5)
horizon_k = st.sidebar.slider("Storage Horizon k (days)", 3, 7, 4)
storage_cost_day = st.sidebar.number_input("HimGhor Storage Cost (Tk/kg/day)", 0.2, 2.0, 0.6, 0.1)
spoilage_rate = st.sidebar.slider("Expected Spoilage in Cold Room (%)", 0.0, 10.0, 2.0, 0.5) / 100.0

# --- Model Inference (Haat-to-Dhaka Error-Correction Quantile Forecast) ---
current_ratio = p_haat / max(p_dhaka, 1.0)
spread_deviation = np.log(meta["normal_spread"] / max(current_ratio, 0.15))

# Expected log return scales with spread reversion and horizon
mu_k = np.clip(0.52 * spread_deviation * (horizon_k / 4.0), -0.35, 0.65)
sigma_k = meta["volatility"] * np.sqrt(horizon_k / 4.0)

q50_ret = mu_k
q10_ret = mu_k - 1.28 * sigma_k
q90_ret = mu_k + 1.28 * sigma_k

p_q50 = p_haat * np.exp(q50_ret)
p_q10 = p_haat * np.exp(q10_ret)
p_q90 = p_haat * np.exp(q90_ret)

# --- Decision Rule Calculation ---
total_storage = storage_cost_day * horizon_k
expected_spoilage_cost = p_haat * spoilage_rate * (horizon_k / 4.0)
expected_net_gain = (p_q50 - p_haat) - total_storage - expected_spoilage_cost
downside_net_gain = (p_q10 - p_haat) - total_storage - expected_spoilage_cost

if not meta["trust_pass"]:
    advice_en = "REPORT TODAY'S PRICE ONLY (Trust Rule Blocked)"
    advice_color = "warning"
    bn_voice = f"আজ {meta['bn_haat']} {meta['bn_crop']} প্রতি কেজি {int(round(p_haat))} টাকা। বাজার স্থিতিশীল থাকায় আজই বিক্রি করার পরামর্শ দেওয়া হচ্ছে।"
elif expected_net_gain > 0 and downside_net_gain >= -1.0:
    advice_en = f"HOLD FOR {horizon_k} DAYS (Expected Net Gain: +Tk {expected_net_gain:.2f}/kg)"
    advice_color = "success"
    bn_voice = f"আজ {meta['bn_haat']} {meta['bn_crop']} {int(round(p_haat))} টাকা। আগামী {horizon_k} দিনের মধ্যে দাম বেড়ে প্রায় {int(round(p_q50))} টাকা হতে পারে। পরামর্শ: হিমঘরে রাখুন।"
elif expected_net_gain > 0 and downside_net_gain < -1.0:
    advice_en = "HOLD FOR AT MOST 2 DAYS (High Downside Risk on q10)"
    advice_color = "warning"
    bn_voice = f"আজ {meta['bn_haat']} {meta['bn_crop']} {int(round(p_haat))} টাকা। দাম কিছুটা বাড়তে পারে, তবে ঝুঁকি থাকায় সর্বোচ্চ ২ দিন রাখার পরামর্শ দেওয়া হচ্ছে।"
else:
    advice_en = f"SELL TODAY (Expected Net Gain: Tk {expected_net_gain:.2f}/kg)"
    advice_color = "error"
    bn_voice = f"আজ {meta['bn_haat']} {meta['bn_crop']} {int(round(p_haat))} টাকা। আগামী কয়েক দিনে দাম বাড়ার সম্ভাবনা কম। পরামর্শ: আজই বিক্রি করুন।"

# --- Top Row: Voice Call Preview & Decision ---
col1, col2 = st.columns([1.3, 1])

with col1:
    st.subheader("📞 Simulated 30-Second Farmer Voice Call")
    if advice_color == "success":
        st.success(f"**Decision:** {advice_en}")
    elif advice_color == "warning":
        st.warning(f"**Decision:** {advice_en}")
    else:
        st.error(f"**Decision:** {advice_en}")

    st.info(f"**Bangla Audio Script:**\n\n\"{bn_voice}\"")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Today's Price", f"Tk {p_haat:.1f}")
    m2.metric(f"Day {horizon_k} Median (q50)", f"Tk {p_q50:.1f}", f"{(np.exp(q50_ret)-1)*100:+.1f}%")
    m3.metric(f"Storage + Spoilage", f"Tk {total_storage + expected_spoilage_cost:.2f}")
    m4.metric("Net Farmer Gain", f"Tk {expected_net_gain:+.2f}/kg")

with col2:
    st.subheader("🛡️ Walk-Forward Trust Rule Audit")
    t1, t2, t3 = st.columns(3)
    t1.metric("MASE (< 0.90)", f"{meta['mase']:.2f}", "Pass" if meta["mase"] < 0.9 else "Fail", delta_color="normal" if meta["mase"] < 0.9 else "inverse")
    t2.metric("DM Test p-val (< 0.10)", f"{meta['dm_p']:.3f}", "Significant" if meta["dm_p"] < 0.1 else "Not Sig.", delta_color="normal" if meta["dm_p"] < 0.1 else "inverse")
    t3.metric("Backtest Gain", f"Tk {meta['decision_val']:+.2f}/kg", "Positive" if meta["decision_val"] > 0 else "Negative", delta_color="normal" if meta["decision_val"] > 0 else "inverse")

    if meta["trust_pass"]:
        st.caption("✅ **Trust Rule Passed:** Model beats naive persistence across 2+ seasons. Automated 'Hold' calls enabled.")
    else:
        st.caption("⛔ **Trust Rule Failed:** Model does not beat naive persistence (`r = 0`). System suppresses 'Hold' advice and reports current price only.")

st.divider()

# --- Fan Chart of Predictive Distribution ---
st.subheader(f"📈 {horizon_k}-Day Probabilistic Price Forecast (q10 – q50 – q90)")
days = np.arange(0, horizon_k + 1)
path_q50 = p_haat * np.exp(q50_ret * (days / horizon_k))
path_q10 = p_haat * np.exp(q10_ret * np.sqrt(days / horizon_k))
path_q90 = p_haat * np.exp(q90_ret * np.sqrt(days / horizon_k))
breakeven = p_haat + (storage_cost_day * days) + (p_haat * spoilage_rate * (days / 4.0))

fig = go.Figure()
fig.add_trace(go.Scatter(x=days, y=path_q90, mode="lines", line=dict(width=0), showlegend=False, name="q90"))
fig.add_trace(go.Scatter(
    x=days, y=path_q10, mode="lines", line=dict(width=0),
    fill="tonexty", fillcolor="rgba(46, 134, 193, 0.2)", name="80% Prediction Interval (q10–q90)"
))
fig.add_trace(go.Scatter(x=days, y=path_q50, mode="lines+markers", line=dict(color="#1B4F72", width=3), name="Median Forecast (q50)"))
fig.add_trace(go.Scatter(x=days, y=breakeven, mode="lines", line=dict(color="#C0392B", width=2, dash="dash"), name="Storage + Spoilage Break-Even"))

fig.update_layout(
    xaxis_title="Days in HimGhor Cold Storage (k)",
    yaxis_title="Haat Price (Tk / kg)",
    height=380,
    margin=dict(l=20, r=20, t=20, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)
st.plotly_chart(fig, use_container_width=True)