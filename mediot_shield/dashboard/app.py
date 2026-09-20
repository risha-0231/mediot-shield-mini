"""Streamlit dashboard: live trust scores for a simulated medical IoT fleet.

Run with ``mediot dashboard`` (or ``streamlit run mediot_shield/dashboard/app.py``).
The simulator, detectors, XGBoost model and SHAP all run inside this process,
so there is nothing else to start.
"""
from __future__ import annotations

import html
import os

import altair as alt
import pandas as pd
import streamlit as st

from mediot_shield import config as cfg
from mediot_shield.explain import feature_label
from mediot_shield.pipeline import FleetMonitor
from mediot_shield.simulator import ATTACKS, BENIGN, FleetSimulator
from mediot_shield.trust import load_or_train

MODEL_DIR = os.environ.get("MEDIOT_MODEL_DIR", str(cfg.DEFAULT_MODEL_DIR))
N_DEVICES = 6
HISTORY_TICKS = 400

# Palette: paper, ink, and one colour per severity.
INK, SLATE, LINE, PAPER = "#14232B", "#5B6B73", "#D5DDDF", "#F4F6F5"
SEVERITY_COLORS = {"Trusted": "#1E7F74", "Watch": "#B98214", "Suspicious": "#D4522A", "Critical": "#8C1D3F"}
SIGNAL_COLORS = {"bytes_out": "#1F4E8C", "packets_out": "#4C8BC8", "dest_count": "#7A4FA3",
                 "reading": "#B5651D", "latency_ms": "#77858C"}
SCENARIO_LABELS = {
    "exfiltration": "Data exfiltration burst",
    "slow_leak": "Slow data leak",
    "sensor_spoof": "Sensor spoofing",
    "port_scan": "Port scan",
    BENIGN: "Harmless sync burst (should not alert)",
}

st.set_page_config(page_title="MedIoT Shield mini", page_icon="🛡️", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, select, textarea {{
    font-family: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}}
.block-container {{ padding-top: 2.2rem; max-width: 1400px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; color: {INK}; }}
.summary {{ font-size: 1.15rem; color: {INK}; margin: 0.1rem 0 1.1rem 0; }}
.ledger-row {{ display: flex; gap: 14px; align-items: center; padding: 10px 14px;
    border-left: 6px solid {LINE}; border-bottom: 1px solid {LINE}; background: transparent; }}
.ledger-row.selected {{ background: #E9EFEE; }}
.score {{ font-size: 2rem; font-weight: 600; min-width: 62px; text-align: right;
    font-variant-numeric: tabular-nums; line-height: 1; }}
.name {{ font-weight: 600; color: {INK}; }}
.dtype {{ color: {SLATE}; font-weight: 400; margin-left: 6px; }}
.verdict {{ color: {INK}; font-size: 0.92rem; line-height: 1.35; margin-top: 2px; }}
.event {{ padding: 6px 0; border-bottom: 1px solid {LINE}; font-size: 0.9rem; color: {INK}; }}
.event .when {{ color: {SLATE}; margin-right: 8px; font-variant-numeric: tabular-nums; }}
.truth {{ color: {SLATE}; font-size: 0.9rem; }}
.detail-head {{ display: flex; align-items: baseline; gap: 14px; margin-bottom: 4px; }}
.detail-head .big {{ font-size: 2.6rem; font-weight: 600; font-variant-numeric: tabular-nums; }}
</style>
""", unsafe_allow_html=True)


# --- state -------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trust model (it trains once on first launch)...")
def get_engine():
    return load_or_train(MODEL_DIR, log=lambda *a: None)


def apply_random_attacks(sim: FleetSimulator, enabled: bool) -> None:
    for d in sim.devices:
        d.attack_rate = cfg.ATTACK_RATE if enabled else 0.0
        d.benign_rate = cfg.BENIGN_RATE if enabled else 0.0


def new_session(seed: int) -> None:
    sim = FleetSimulator(N_DEVICES, seed=seed)
    fleet = FleetMonitor(get_engine())
    with st.spinner("Calibrating devices: learning what normal looks like..."):
        for _ in range(cfg.CALIBRATION_TICKS):
            fleet.process_tick(sim.step())
    st.session_state.update(sim=sim, fleet=fleet, history=[], latest={}, truth={}, events=[],
                            last_sev={}, seed=seed)
    apply_random_attacks(sim, st.session_state.get("random_attacks", True))
    advance(1)  # so the first render already has scores


def add_event(tick: int, text: str) -> None:
    st.session_state.events.insert(0, {"tick": tick, "text": text})
    del st.session_state.events[12:]


def advance(n_ticks: int) -> None:
    ss = st.session_state
    for _ in range(n_ticks):
        records = ss.sim.step()
        ss.truth = {r["device_id"]: r["scenario"] for r in records}
        for status in ss.fleet.process_tick(records):
            if status.calibrating:
                continue
            row = {"tick": status.tick, "device_id": status.device_id, "trust": status.trust,
                   "severity": status.severity}
            row.update({f"z_{s}": v for s, v in status.z.items()})
            ss.history.append(row)
            ss.latest[status.device_id] = status
            previous = ss.last_sev.get(status.device_id)
            if status.severity != previous:
                alerting = ("Suspicious", "Critical")
                if previous is not None and (status.severity in alerting or previous in alerting):
                    add_event(status.tick, f"{status.device_id} is now {status.severity.lower()}. "
                                           f"{status.explanation}")
                ss.last_sev[status.device_id] = status.severity
    del ss.history[:-HISTORY_TICKS * N_DEVICES]


def show_chart(chart: alt.Chart) -> None:
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:  # older Streamlit versions
        st.altair_chart(chart, use_container_width=True)


# --- charts ------------------------------------------------------------------------------------
def trust_chart(hist: pd.DataFrame, selected: str) -> alt.Chart:
    t0, t1 = int(hist["tick"].min()), int(hist["tick"].max())
    bands = pd.DataFrame([
        {"lo": 0, "hi": 35, "label": "Critical", "color": SEVERITY_COLORS["Critical"]},
        {"lo": 35, "hi": 60, "label": "Suspicious", "color": SEVERITY_COLORS["Suspicious"]},
        {"lo": 60, "hi": 80, "label": "Watch", "color": SEVERITY_COLORS["Watch"]},
        {"lo": 80, "hi": 100, "label": "Trusted", "color": SEVERITY_COLORS["Trusted"]},
    ]).assign(x0=t0, x1=max(t1, t0 + 1), mid=lambda d: (d.lo + d.hi) / 2)
    x = alt.X("tick:Q", title="Time (ticks)", scale=alt.Scale(nice=False, zero=False))
    y = alt.Y("trust:Q", title="Trust score", scale=alt.Scale(domain=[0, 100]))
    shade = alt.Chart(bands).mark_rect(opacity=0.10).encode(
        x="x0:Q", x2="x1:Q", y="lo:Q", y2="hi:Q", color=alt.Color("color:N", scale=None))
    names = alt.Chart(bands).mark_text(align="left", dx=6, color=SLATE, fontSize=11).encode(
        x="x0:Q", y="mid:Q", text="label:N")
    others = alt.Chart(hist[hist["device_id"] != selected]).mark_line(
        strokeWidth=1, opacity=0.35, color="#8A979D").encode(x=x, y=y, detail="device_id:N")
    chosen = alt.Chart(hist[hist["device_id"] == selected]).mark_line(
        strokeWidth=2.6, color=INK).encode(x=x, y=y)
    return (shade + names + others + chosen).properties(height=250)


def signal_chart(hist: pd.DataFrame, selected: str) -> alt.Chart:
    sel = hist[hist["device_id"] == selected].tail(200)
    cols = [f"z_{s}" for s in cfg.SIGNALS]
    long = sel.melt(id_vars="tick", value_vars=cols, var_name="signal", value_name="z")
    long["signal"] = long["signal"].str[2:].map(cfg.SIGNAL_NOUN)
    nouns = [cfg.SIGNAL_NOUN[s] for s in cfg.SIGNALS]
    return alt.Chart(long).mark_line(strokeWidth=1.6).encode(
        x=alt.X("tick:Q", title="Time (ticks)", scale=alt.Scale(nice=False, zero=False)),
        y=alt.Y("z:Q", title="Standard deviations from normal", scale=alt.Scale(type="symlog", constant=2)),
        color=alt.Color("signal:N", title=None, scale=alt.Scale(
            domain=nouns, range=[SIGNAL_COLORS[s] for s in cfg.SIGNALS]),
            legend=alt.Legend(orient="top", columns=5, symbolType="stroke")),
    ).properties(height=210)


def reasons_chart(status) -> alt.Chart | None:
    if not status.factors:
        return None
    top = sorted(status.factors, key=lambda f: -abs(f[1]))[:6]
    df = pd.DataFrame({"factor": [feature_label(n) for n, _ in top], "shap": [v for _, v in top]})
    df["direction"] = df["shap"].map(lambda v: "Pushes trust down" if v > 0 else "Supports trust")
    return alt.Chart(df).mark_bar().encode(
        x=alt.X("shap:Q", title="Effect on risk (SHAP, log-odds)"),
        y=alt.Y("factor:N", sort=alt.EncodingSortField("shap", order="descending"), title=None),
        color=alt.Color("direction:N", title=None, scale=alt.Scale(
            domain=["Pushes trust down", "Supports trust"], range=[SEVERITY_COLORS["Suspicious"], SEVERITY_COLORS["Trusted"]])),
    ).properties(height=190)


# --- views -------------------------------------------------------------------------------------
def ledger_html(selected: str) -> str:
    ss = st.session_state
    info = ss.sim.device_info
    rows = []
    for device_id in info:
        s = ss.latest.get(device_id)
        if s is None:
            continue
        color = SEVERITY_COLORS[s.severity]
        cls = "ledger-row selected" if device_id == selected else "ledger-row"
        rows.append(
            f'<div class="{cls}" style="border-left-color:{color}">'
            f'<div class="score" style="color:{color}">{s.trust:.0f}</div>'
            f'<div><div class="name">{device_id}<span class="dtype">{info[device_id].device_type}</span></div>'
            f'<div class="verdict"><b style="color:{color}">{s.severity}.</b> {html.escape(s.explanation)}</div>'
            f'</div></div>')
    return "".join(rows)


def render() -> None:
    ss = st.session_state
    info = ss.sim.device_info
    latest = ss.latest
    attention = [d for d, s in latest.items() if s.severity in ("Suspicious", "Critical")]
    if attention:
        summary = f"{len(attention)} of {len(latest)} devices need attention: {', '.join(attention)}."
    else:
        summary = f"All {len(latest)} devices are behaving normally."
    st.markdown(f'<div class="summary">{summary}</div>', unsafe_allow_html=True)

    left, right = st.columns([5, 7], gap="large")
    with left:
        st.subheader("Devices")
        selected = st.radio("Show details for", list(info), horizontal=True, key="selected",
                            label_visibility="collapsed")
        st.markdown(ledger_html(selected), unsafe_allow_html=True)
        st.subheader("Recent alerts")
        if ss.events:
            st.markdown("".join(
                f'<div class="event"><span class="when">t={e["tick"]}</span>{html.escape(e["text"])}</div>'
                for e in ss.events), unsafe_allow_html=True)
        else:
            st.caption("No alerts yet. Use the sidebar to inject an attack, or wait for a random one.")

    with right:
        status = latest[selected]
        color = SEVERITY_COLORS[status.severity]
        truth = ss.truth.get(selected, "")
        truth_text = ("Simulator ground truth: behaving normally." if not truth else
                      f"Simulator ground truth: {SCENARIO_LABELS[truth].lower()} in progress.")
        st.markdown(
            f'<div class="detail-head"><span class="big" style="color:{color}">{status.trust:.0f}</span>'
            f'<span class="name" style="font-size:1.2rem">{selected}<span class="dtype">'
            f'{info[selected].device_type}</span></span></div>'
            f'<div class="verdict"><b style="color:{color}">{status.severity}.</b> '
            f'{html.escape(status.explanation)}</div><div class="truth">{truth_text}</div>',
            unsafe_allow_html=True)

        hist = pd.DataFrame(ss.history)
        st.markdown("**Trust over time**")
        show_chart(trust_chart(hist, selected))
        st.markdown("**Signals against this device's own baseline**")
        show_chart(signal_chart(hist, selected))
        st.markdown("**What is pulling trust down**")
        chart = reasons_chart(status)
        if chart is None:
            st.caption("Nothing to explain: this device is fully trusted.")
        else:
            show_chart(chart)
            st.caption("Bars to the right push the device towards low trust. "
                       "Values come from SHAP on the XGBoost model.")


# --- page --------------------------------------------------------------------------------------
st.title("MedIoT Shield")
st.caption("Trust scores for a simulated fleet of medical IoT devices, from Isolation Forest, "
           "KL-divergence and CUSUM signals fused by XGBoost.")

for key, default in {"running": True, "speed": 2, "random_attacks": True}.items():
    st.session_state.setdefault(key, default)
if "sim" not in st.session_state:
    new_session(seed=7)

with st.sidebar:
    st.header("Controls")
    st.toggle("Live stream", key="running")
    st.select_slider("Speed (ticks per second)", options=[1, 2, 5, 10], key="speed")
    st.toggle("Random attacks", key="random_attacks",
              help="When off, only attacks you inject will happen.")
    apply_random_attacks(st.session_state.sim, st.session_state.random_attacks)

    st.subheader("Inject an attack")
    target = st.selectbox("Device", list(st.session_state.sim.device_info))
    scenario = st.selectbox("Scenario", list(SCENARIO_LABELS), format_func=SCENARIO_LABELS.get)
    if st.button("Inject now"):
        st.session_state.sim.inject(target, scenario)
        add_event(st.session_state.sim.tick, f"Injected {SCENARIO_LABELS[scenario].lower()} on {target}.")

    st.subheader("Restart")
    seed = st.number_input("Random seed", min_value=0, value=int(st.session_state.seed), step=1)
    if st.button("Restart simulation"):
        new_session(int(seed))

    with st.expander("How the trust score works"):
        st.markdown(
            "Each device first learns its own normal behaviour. After that, three detectors watch "
            "five signals: **Isolation Forest** flags unusual combinations, **KL-divergence** flags a "
            "changed distribution, and **CUSUM** flags small drifts that persist. XGBoost combines "
            "them into a probability of compromise, and trust is 100 minus that. SHAP explains "
            "which detectors drove a low score.")

run_every = 1.0 if st.session_state.running else None


@st.fragment(run_every=run_every)
def live_view() -> None:
    if st.session_state.running:
        advance(st.session_state.speed)
    render()


live_view()
