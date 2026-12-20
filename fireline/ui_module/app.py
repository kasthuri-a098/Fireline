"""MEMBER 3 - FIRELINE dashboard (Streamlit).  Run:  streamlit run ui_module/app.py"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.ndimage import distance_transform_edt
from config import SIM, SIM2, DISRUPT, STEP_MIN, VEG_NAMES, ART_DIR, REAL_DIR, DATA_DIR, MAP_CENTER, resolve_data_dir
from geo import cell_to_latlon, latlon_to_cell, compass
from ml_module.pipeline import load_ml, load_extras, run_ml, get_risk_fn
from sim_module.runner import compare, monte_carlo, compare_disruption, monte_carlo_disruption, pick_ignitions
from sim_module.analytics import analyze, predict_spread
from sim_module.fire_model import FireModel
from ui_module.render import build_base, draw_map
from ui_module import style as sty

st.set_page_config(page_title="FIRELINE · Wildfire Intelligence", page_icon="🔥", layout="wide")
st.markdown(sty.CSS, unsafe_allow_html=True)

if not (ART_DIR / "clean_map.npz").exists():
    with st.spinner("First run: preparing data and training the AI model (about 20 seconds)..."):
        run_ml(verbose=False)
KEY = str((ART_DIR / "clean_map.npz").stat().st_mtime)
STRAT = {"optimized": "AI-Optimised plan", "baseline": "Baseline (nearest fire)", "none": "No firefighting",
         "original": "Original plan (static)", "adaptive": "Adaptive plan (auto-replan)"}
STRAT_ICON = {"optimized": "🟢", "baseline": "🟠", "none": "⚪", "original": "🟠", "adaptive": "🟢"}


# ----------------------------------------------------------------------------- cached data
@st.cache_data(show_spinner="Loading data and AI model...")
def get_ml(key):
    return load_ml()


@st.cache_data(show_spinner=False)
def get_extras(key):
    return load_extras()


@st.cache_resource(show_spinner="Rendering terrain...")
def get_base(key):
    return build_base(get_ml(key)[0])


@st.cache_data(show_spinner="Running simulations...")
def get_sims(key, seed, cfg_items, ign):
    cm, rk, wx, *_ = get_ml(key)
    sett = get_extras(key)[0]
    cfg = dict(cfg_items)
    res = compare(cm, rk, wx, seed, cfg, [tuple(i) for i in ign] if ign else None)
    for r in res.values():
        r["analytics"] = analyze(r, cm, sett, wx, {**SIM, **cfg})
    return res


@st.cache_data(show_spinner="Simulating the 12th-hour disruption (original vs adaptive)...")
def get_sims2(key, seed, cfg_items, dis_items):
    cm, rk, wx, *_ = get_ml(key)
    sett = get_extras(key)[0]
    cfg = dict(cfg_items)
    res = compare_disruption(cm, rk, wx, get_risk_fn(cm), seed, cfg, dict(dis_items))
    for r in res.values():
        r["analytics"] = analyze(r, cm, sett, wx, {**SIM, **SIM2, **cfg})
    return res


CM, RK, WX, PREP, MET = get_ml(KEY)
SETT, META, HOTSPOTS = get_extras(KEY)
BASE = get_base(KEY)
CENTER = tuple(META.get("center", MAP_CENTER))


# ----------------------------------------------------------------------------- helpers
def clock(t):
    ts = WX.timestamp.iloc[0] + pd.Timedelta(minutes=STEP_MIN * int(t))
    return ts.strftime("%d %b, %H:%M")


def head(crumb, title, status_html=""):
    badge = ('<span class="fl-badge real">● REAL DATA</span>' if META["source"] == "real"
             else '<span class="fl-badge syn">● SYNTHETIC DATA</span>')
    st.markdown(f'<div class="fl-crumb">Dashboards / {crumb}</div><div class="fl-top"><div class="fl-h1">{title}{status_html}</div>'
                f'<div>{badge}</div></div>', unsafe_allow_html=True)


def snap_flammable(r, c):
    if CM["fuel"][r, c] > 0:
        return r, c
    idx = distance_transform_edt(CM["fuel"] == 0, return_indices=True)[1]
    return int(idx[0][r, c]), int(idx[1][r, c])


def layer_controls(key, wind=False):
    c = st.columns(6)
    return dict(risk=c[0].checkbox("Risk heatmap", False, key=f"{key}r", help="AI ignition-risk (dark red = most likely to ignite)"),
                spread=c[1].checkbox("Predicted spread (3 h)", False, key=f"{key}s", help="Where the fire is likely to go next if the wind stays the same"),
                contours=c[2].checkbox("Contours", True, key=f"{key}c", help="Elevation lines every 80 m"),
                trails=c[3].checkbox("Unit trails", True, key=f"{key}t"),
                villages=c[4].checkbox("Villages", True, key=f"{key}v"),
                units=c[5].checkbox("Fire units", True, key=f"{key}u"), fire=True)


def frame_img(res, t, layers, risk=None, size=768):
    a = res["analytics"]
    t = min(t, len(res["states"]) - 1)
    state, wet = res["states"][t], res["wet"][t]
    sett = SETT.copy()
    sett["status"] = a["settle_status"][t]
    up = res["unit_pos"]
    units = None
    if up.ndim == 3 and up.shape[1] > 0 and layers.get("units", True):
        k = min(t, len(up) - 1)
        units = dict(pos=up[k], failed=res["unit_failed"][k], water=res["unit_water"][k], hist=up[max(0, k - 12):k + 1])
    arrival = None
    if layers.get("spread"):
        cfg = {**SIM, **SIM2}
        arrival = predict_spread(FireModel, CM, WX, cfg, state, wet, t, res["wind"][min(t, len(res["wind"]) - 1)])
    sec = [s for s in res.get("secondary", [])] if (res.get("disrupt_step") is not None and t >= res["disrupt_step"]) else []
    hs = None
    return draw_map(BASE, CM, state, wet, layers, CENTER, risk=RK if risk is None else risk, arrival=arrival, units=units,
                    settle=sett if layers.get("villages", True) else None, station=SIM["base"], secondary=sec,
                    wind=tuple(res["wind"][min(t, len(res["wind"]) - 1)]) if len(res["wind"]) else None,
                    trails=layers.get("trails", False), out=size)


def danger(v, lo, hi):
    return "#ff4d4f" if v >= hi else ("#ffb300" if v >= lo else "#2ecc71")


def panel_html(res, t):
    a = res["analytics"]
    t = min(t, len(a["area_ha"]) - 1)
    resp = a["response_min"][t]
    cont = a["containment"][t]
    cur = sty.card("Current Simulation", sty.grid([
        sty.tile("Area burned", f'{a["area_ha"][t]:.0f} ha', "#ff4d4f", f'{a["area_ha"][t] * 2.471:.0f} acres'),
        sty.tile("Structures at risk", f'{a["homes_threatened"][t]:.0f}', danger(a["homes_threatened"][t], 1, 50), "homes within 500 m of fire"),
        sty.tile("Rate of spread", f'{a["ros_kmh"][t]:.2f} km/h', "#ff8a3d", "last hour"),
        sty.tile("Containment", f'{cont:.0f}%', "#2ecc71" if cont >= 50 else "#ffb300", "drop in active fire")]))
    env = sty.card("Environmental Conditions", sty.rows([
        ("Temperature", f'{a["temp"][t]:.0f}°C', danger(a["temp"][t], 24, 30)),
        ("Humidity", f'{a["humidity"][t]:.0f}%', "#ff4d4f" if a["humidity"][t] < 30 else "#ffffff"),
        ("Fuel moisture", f'{a["fuel_moisture"][t]:.0f}%', "#ff4d4f" if a["fuel_moisture"][t] < 12 else "#ffffff"),
        ("Wind", f'{a["wind_speed"][t]:.0f} km/h {compass(a["wind_dir"][t])}', danger(a["wind_speed"][t], 15, 25))]))
    n = a["routes_total"]
    imp = sty.card("Projected Impact", sty.rows([
        ("Homes threatened", f'{a["homes_threatened"][t]:.0f}', danger(a["homes_threatened"][t], 1, 50)),
        ("People at risk", f'{a["pop_at_risk"][t]:.0f}', danger(a["pop_at_risk"][t], 1, 200)),
        ("Homes lost", f'{a["homes_lost"][t]:.0f}', "#ff4d4f" if a["homes_lost"][t] > 0 else "#2ecc71"),
        ("Evacuation routes open", f'{a["routes_open"][t]:.0f} of {n}', "#2ecc71" if a["routes_open"][t] == n else "#ffb300"),
        ("Response time", "—" if np.isnan(resp) else f"{resp:.0f} min", "#ffffff")]))
    return cur + env + imp


def story_html(res, t):
    a = res["analytics"]
    t = min(t, len(a["area_ha"]) - 1)
    if a["active"][t] == 0 and t > 0:
        txt = f'🟢 <b>The fire is out.</b> It burned <b>{a["area_ha"][t]:.0f} ha</b> in total and <b>{a["homes_lost"][t]:.0f}</b> homes were lost.'
    elif a["active"][t] == 0:
        txt = "Press <b>▶ Play</b> to start the fire, or drag the time slider."
    else:
        resp = a["response_min"][t]
        resp_txt = "" if np.isnan(resp) else f" The nearest unit can reach the flames in <b>{resp:.0f} min</b>."
        txt = (f'At <b>{clock(t)}</b> the fire covers <b>{a["area_ha"][t]:.0f} ha</b> and is spreading at <b>{a["ros_kmh"][t]:.1f} km/h</b> '
               f'(wind {a["wind_speed"][t]:.0f} km/h from {compass(a["wind_dir"][t])}). <b>{a["homes_threatened"][t]:.0f}</b> homes are within 500 m of the flames.{resp_txt}')
    return f'<div class="fl-story">{txt}</div>'


def player(key, T, render, ctrl, slider_box, start=0):
    """Play / Pause / Reset + speed + time slider. render(t) draws every frame."""
    s = st.session_state
    s.setdefault(f"{key}_t", start)
    s.setdefault(f"{key}_play", False)
    with ctrl:
        c1, c2, c3 = st.columns(3)
        if c1.button("▶ Play", key=f"{key}_b1", type="primary", width="stretch"):
            s[f"{key}_play"] = True
            if s[f"{key}_t"] >= T - 1:
                s[f"{key}_t"] = 0
        if c2.button("⏸ Pause", key=f"{key}_b2", width="stretch"):
            s[f"{key}_play"] = False
        if c3.button("↺ Reset", key=f"{key}_b3", width="stretch"):
            s[f"{key}_play"], s[f"{key}_t"] = False, 0
        speed = st.select_slider("Playback speed", options=[1, 2, 4, 8], value=2, key=f"{key}_sp", format_func=lambda v: f"{v}×")
    t = int(min(s[f"{key}_t"], T - 1))
    with slider_box:
        t = st.slider("Time (drag to scrub)", 0, T - 1, t, format="%d", help="Each step = 10 minutes of simulated time")
    s[f"{key}_t"] = t
    render(t)
    if s[f"{key}_play"]:
        for tt in range(t + 1, T, speed):
            render(tt)
            s[f"{key}_t"] = tt
            time.sleep(0.02)
        render(T - 1)
        s[f"{key}_t"], s[f"{key}_play"] = T - 1, False


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="fl-logo">🔥 FIRE<span>LINE</span></div><div class="fl-crumb">Wildfire simulation & containment intelligence</div>', unsafe_allow_html=True)
    st.write("")
    PAGE = st.radio("Navigate", ["🔥 Fire Simulation", "⚡ Wind Shift (12th hour)", "⚖️ Compare Strategies",
                                 "🗺️ Risk & Terrain", "📊 Data & Model", "❓ How to read this"], label_visibility="collapsed")
    st.divider()
    sim_pages = PAGE in ("🔥 Fire Simulation", "⚖️ Compare Strategies")
    with st.expander("⚙️ Simulation Setup", expanded=sim_pages):
        st.caption("Applies to Fire Simulation and Compare pages")
        seed = st.number_input("Scenario number", 0, 9999, 0, help="Different numbers = different random fires and weather luck")
        ign_mode = st.radio("Ignition point", ["Auto (AI picks a high-risk spot)", "Manual (type lat / lon)"])
        n_ign = st.slider("Number of fires", 1, 4, SIM["n_ignitions"])
        auto_ign = pick_ignitions(CM, RK, int(seed), n_ign)
        d_lat, d_lon = (float(cell_to_latlon(*auto_ign[0], CENTER)[0]), float(cell_to_latlon(*auto_ign[0], CENTER)[1])) if auto_ign else CENTER
        lat = st.number_input("Latitude (°N)", value=round(d_lat, 4), format="%.4f", disabled=ign_mode.startswith("Auto"))
        lon = st.number_input("Longitude (°E)", value=round(d_lon, 4), format="%.4f", disabled=ign_mode.startswith("Auto"))
        hours = st.slider("Simulation duration (hours)", 6, 48, 24)
        n_units = st.slider("Firefighting units", 1, 12, SIM["n_units"])
        water = st.slider("Water drops per tank", 2, 12, SIM["water_cap"])
        speed_u = st.slider("Unit speed (cells / 10 min)", 1.0, 6.0, SIM["unit_speed"], 0.5)
        spotting = st.checkbox("Ember spotting", False, help="Burning cells throw embers a few hundred metres downwind, starting new spot fires")
    st.divider()
    st.caption(f"Map centre {CENTER[0]:.4f}°N, {CENTER[1]:.4f}°E · 6.4 × 6.4 km · 100 m cells · 10 min steps · works offline")

ign = auto_ign
if ign_mode.startswith("Manual"):
    r0, c0 = snap_flammable(*latlon_to_cell(lat, lon, CENTER))
    ign = [(r0, c0)] + [p for p in auto_ign if np.hypot(p[0] - r0, p[1] - c0) > 8][:n_ign - 1]
IGN = tuple((int(a), int(b)) for a, b in ign)
CFG1 = dict(n_units=n_units, water_cap=water, unit_speed=speed_u, n_ignitions=n_ign, max_steps=hours * 6, spotting=spotting)


# ============================================================================= PAGE 1: FIRE SIMULATION
if PAGE == "🔥 Fire Simulation":
    sims = get_sims(KEY, int(seed), tuple(sorted(CFG1.items())), IGN)
    head("Fire Simulation View", "Fire Simulation")
    colL, colR = st.columns([7, 3], gap="medium")
    with colR:
        ctrl = st.container()
        strat = st.selectbox("Firefighting strategy", ["optimized", "baseline", "none"], format_func=lambda k: f"{STRAT_ICON[k]} {STRAT[k]}",
                             help="AI-Optimised uses the risk map and fire forecast. Baseline just sends units to the nearest fire.")
        ph_panel = st.empty()
    res = sims[strat]
    T = len(res["states"])
    with colL:
        ph_story, ph_map = st.empty(), st.empty()
        slider_box = st.container()
        layers = layer_controls("f1")
        st.markdown(sty.LEGEND, unsafe_allow_html=True)

    def render1(t):
        ph_story.markdown(story_html(res, t), unsafe_allow_html=True)
        ph_map.image(frame_img(res, t, layers), width="stretch")
        ph_panel.markdown(panel_html(res, t), unsafe_allow_html=True)

    player("sim1", T, render1, ctrl, slider_box)
    with st.expander("ℹ️ What am I looking at?"):
        st.markdown("""
- **The map** is a 6.4 × 6.4 km area. **Orange glow = fire burning now**, **dark brown = already burnt**, **blue patches = put out by firefighters**.
- **Coloured diamonds (U1, U2…)** are fire units. Dotted lines show where they have just driven. The **white star** is the fire station where they refill water.
- **Squares are villages**: green = safe, amber = fire within 500 m, red = burning or burnt.
- Tick **Risk heatmap** to see where the AI thinks fires start most easily, or **Predicted spread** to see where this fire is heading next.
- Use the **Strategy** menu to switch between the smart plan, the simple plan, and doing nothing.""")


# ============================================================================= PAGE 2: WIND SHIFT
elif PAGE == "⚡ Wind Shift (12th hour)":
    head("12th-Hour Mission", "The Wind Shift", sty.pill("Disruption at hour 12", "red"))
    with st.expander("⚙️ Disruption settings", expanded=False):
        c = st.columns(6)
        seed2 = c[0].number_input("Scenario", 0, 9999, 102, key="seed2", help="102 is a dramatic example")
        hr = c[1].slider("Disruption hour", 4, 20, 12, key="hr")
        mult = c[2].slider("Wind speed ×", 1.0, 2.5, float(DISRUPT["speed_mult"]), 0.1, key="mult")
        nu2 = c[3].slider("Units", 3, 10, SIM2["n_units"], key="nu2")
        fail = c[4].selectbox("Failed unit", ["None"] + [f"U{i + 1}" for i in range(nu2)], index=1, key="fail")
        nsec = c[5].slider("New fires", 0, 3, DISRUPT["n_secondary"], key="nsec")
        rev = st.checkbox("Reverse wind direction (180°)", True, key="rev")
    dis = dict(step=hr * 6, reverse=rev, speed_mult=mult, n_secondary=nsec, fail_unit=None if fail == "None" else int(fail[1:]) - 1)
    res2 = get_sims2(KEY, int(seed2), tuple(sorted(dict(n_units=nu2, spotting=False).items())), tuple(sorted(dis.items())))
    O, A = res2["original"], res2["adaptive"]
    T2 = max(len(O["states"]), len(A["states"]))
    st.markdown('<div class="fl-help">At the disruption time, the <b>same running fire</b> (no restart) suffers: <b>wind reversal + stronger wind</b>, '
                '<b>one unit failing</b> and <b>a brand-new fire</b>. Left: the original plan, which does not notice. '
                'Right: the adaptive plan, which re-runs the AI risk model, re-forecasts the fire and re-assigns the remaining units by itself.</div>', unsafe_allow_html=True)
    ctrl = st.container()
    ph_ev = st.empty()
    cA, cB = st.columns(2, gap="medium")
    with cA:
        st.markdown(f"#### 🟠 {STRAT['original']}")
        ph_mA, ph_sA = st.empty(), st.empty()
    with cB:
        st.markdown(f"#### 🟢 {STRAT['adaptive']}")
        ph_mB, ph_sB = st.empty(), st.empty()
    slider_box = st.container()
    layers2 = layer_controls("w2")
    st.markdown(sty.LEGEND, unsafe_allow_html=True)

    def mini(res, t):
        a = res["analytics"]
        t = min(t, len(a["area_ha"]) - 1)
        return sty.grid([sty.tile("Burned", f'{a["area_ha"][t]:.0f} ha', "#ff4d4f"),
                         sty.tile("Homes threatened", f'{a["homes_threatened"][t]:.0f}', danger(a["homes_threatened"][t], 1, 50)),
                         sty.tile("Homes lost", f'{a["homes_lost"][t]:.0f}', "#ff4d4f" if a["homes_lost"][t] else "#2ecc71"),
                         sty.tile("Routes open", f'{a["routes_open"][t]:.0f} of {a["routes_total"]}', "#ffffff")])

    def render2(t):
        ev = [e for e in A["events"] if t >= e["step"]]
        ph_ev.markdown("".join(f'<div class="fl-banner">⚠ {clock(e["step"])} — {e["text"]}</div>' for e in ev) or
                       '<div class="fl-story">Everything is normal so far. Scrub or press Play to reach the disruption.</div>', unsafe_allow_html=True)
        ph_mA.image(frame_img(O, t, layers2, risk=O["risk_used"], size=640), width="stretch")
        ph_mB.image(frame_img(A, t, layers2, risk=A["risk_used"], size=640), width="stretch")
        ph_sA.markdown(mini(O, t), unsafe_allow_html=True)
        ph_sB.markdown(mini(A, t), unsafe_allow_html=True)

    player("sim2", T2, render2, ctrl, slider_box, start=min(dis["step"], T2 - 1))
    st.markdown("### Post-disruption performance (identical disruption, identical state when it hits)")
    mo, ma = O["metrics"], A["metrics"]
    pct = lambda a_, o_: f"{100 * (a_ / o_ - 1):.0f}%" if o_ else None
    k = st.columns(5)
    k[0].metric("Additional burned (ha)", ma["additional_burned_ha"], pct(ma["additional_burned_ha"], mo["additional_burned_ha"]), delta_color="inverse")
    k[1].metric("Time to contain (h)", f"{ma['containment_after_disruption_min'] / 60:.1f}", pct(ma["containment_after_disruption_min"], mo["containment_after_disruption_min"]), delta_color="inverse")
    k[2].metric("Water drops after", ma["drops_after_disruption"], pct(ma["drops_after_disruption"], mo["drops_after_disruption"]), delta_color="inverse")
    k[3].metric("Re-plan time (ms)", ma["replan_time_ms"] if ma["replan_time_ms"] is not None else "—")
    k[4].metric("Peak simultaneous fires", ma["max_simultaneous_fronts"])
    cols = ["burned_before_disruption_ha", "additional_burned_ha", "containment_after_disruption_min", "contained", "drops_after_disruption",
            "travel_after_disruption_km", "max_simultaneous_fronts", "unit_utilisation_pct", "replan_events", "replan_time_ms",
            "state_integrity_ok", "no_teleport_ok"]
    st.dataframe(pd.DataFrame([r["metrics"] for r in res2.values()]).set_index("strategy")[cols].T.astype(str), width="stretch")
    st.caption("state_integrity_ok = burnt cells never restored · no_teleport_ok = units never moved faster than allowed.")
    st.markdown("### How the AI re-assessed risk after the wind shift")
    R = A["reassess"]
    if R is not None:
        D = dis["step"]
        st.caption("Maps at the moment of disruption. Left pair: AI ignition risk (before / after re-running the model). Right pair: 3-hour fire-spread forecast (old wind / new wind).")
        g = st.columns(4)
        specs = [("Risk BEFORE", dict(risk=True, fire=True, contours=True), O["risk_used"], None),
                 ("Risk AFTER (model re-run)", dict(risk=True, fire=True, contours=True), A["risk_used"], None),
                 ("Spread forecast: OLD wind", dict(spread=True, fire=True, contours=True), None, R["arrival_before"]),
                 ("Spread forecast: NEW wind", dict(spread=True, fire=True, contours=True), None, R["arrival_after"])]
        for col, (title, lay, rk_, arr_) in zip(g, specs):
            col.markdown(f"**{title}**")
            col.image(draw_map(BASE, CM, A["states"][min(D, len(A["states"]) - 1)], A["wet"][min(D, len(A["wet"]) - 1)], lay, CENTER,
                               risk=rk_, arrival=arr_, out=420), width="stretch")
    st.markdown("### Autonomous re-plan log")
    if A["replan_log"]:
        st.dataframe(pd.DataFrame(A["replan_log"]), width="stretch")
    st.markdown("### Robustness over many scenarios")
    n_mc2 = st.slider("Number of scenarios", 5, 40, 15, key="nmc2")
    if st.button("Run Monte-Carlo (wind shift)"):
        with st.spinner("Simulating..."):
            mc2 = monte_carlo_disruption(CM, RK, WX, get_risk_fn(CM), n=n_mc2, cfg=dict(n_units=nu2), disruption=dis)
        st.dataframe(mc2.groupby("strategy")[["additional_burned_ha", "containment_after_disruption_min", "drops_after_disruption", "replan_time_ms"]].agg(["mean", "std"]).round(1))
        st.plotly_chart(px.box(mc2, x="strategy", y="additional_burned_ha", color="strategy", points="all", template="plotly_dark",
                               title="Additional burned area after the disruption (lower is better)"), width="stretch")


# ============================================================================= PAGE 3: COMPARE
elif PAGE == "⚖️ Compare Strategies":
    sims = get_sims(KEY, int(seed), tuple(sorted(CFG1.items())), IGN)
    head("Compare Strategies", "Compare Strategies")
    c = st.columns(2)
    sa = c[0].selectbox("Left map", ["baseline", "optimized", "none"], format_func=lambda k: f"{STRAT_ICON[k]} {STRAT[k]}", index=0)
    sb = c[1].selectbox("Right map", ["optimized", "baseline", "none"], format_func=lambda k: f"{STRAT_ICON[k]} {STRAT[k]}", index=0)
    ma, mb = sims[sa]["metrics"], sims[sb]["metrics"]
    pct = lambda b_, a_: f"{100 * (b_ / a_ - 1):.0f}%" if a_ else None
    k = st.columns(4)
    k[0].metric("Area burned (ha)", mb["burned_area_ha"], pct(mb["burned_area_ha"], ma["burned_area_ha"]), delta_color="inverse")
    k[1].metric("Containment time (h)", f"{mb['containment_time_min'] / 60:.1f}", pct(mb["containment_time_min"], ma["containment_time_min"]), delta_color="inverse")
    k[2].metric("Water drops", mb["water_drops"], pct(mb["water_drops"], ma["water_drops"]), delta_color="inverse")
    k[3].metric("Unit travel (km)", mb["travel_km"], pct(mb["travel_km"], ma["travel_km"]), delta_color="inverse")
    st.caption("Right map compared with left map. Same fires, same weather, same random numbers for every strategy, so differences come from the strategy alone.")
    ctrl = st.container()
    cA, cB = st.columns(2, gap="medium")
    with cA:
        st.markdown(f"#### {STRAT_ICON[sa]} {STRAT[sa]}")
        ph_mA, ph_sA = st.empty(), st.empty()
    with cB:
        st.markdown(f"#### {STRAT_ICON[sb]} {STRAT[sb]}")
        ph_mB, ph_sB = st.empty(), st.empty()
    slider_box = st.container()
    layers3 = layer_controls("c3")
    st.markdown(sty.LEGEND, unsafe_allow_html=True)
    T3 = max(len(sims[sa]["states"]), len(sims[sb]["states"]))

    def mini3(res, t):
        a = res["analytics"]
        t = min(t, len(a["area_ha"]) - 1)
        return sty.grid([sty.tile("Burned", f'{a["area_ha"][t]:.0f} ha', "#ff4d4f"), sty.tile("Active fire", f'{a["active"][t]:.0f} ha', "#ff8a3d"),
                         sty.tile("Homes threatened", f'{a["homes_threatened"][t]:.0f}', danger(a["homes_threatened"][t], 1, 50)),
                         sty.tile("Containment", f'{a["containment"][t]:.0f}%', "#2ecc71")])

    def render3(t):
        ph_mA.image(frame_img(sims[sa], t, layers3, size=640), width="stretch")
        ph_mB.image(frame_img(sims[sb], t, layers3, size=640), width="stretch")
        ph_sA.markdown(mini3(sims[sa], t), unsafe_allow_html=True)
        ph_sB.markdown(mini3(sims[sb], t), unsafe_allow_html=True)

    player("sim3", T3, render3, ctrl, slider_box)
    curve = pd.concat([pd.DataFrame({"hours": np.arange(len(r["states"])) * STEP_MIN / 60, "burned_ha": r["analytics"]["area_ha"],
                                     "active_fire_ha": r["analytics"]["active"], "strategy": STRAT[k_]}) for k_, r in sims.items()])
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.line(curve, x="hours", y="burned_ha", color="strategy", template="plotly_dark", title="Total burned area over time"), width="stretch")
    c2.plotly_chart(px.line(curve, x="hours", y="active_fire_ha", color="strategy", template="plotly_dark", title="Fire burning right now"), width="stretch")
    table = pd.DataFrame([sims[k_]["metrics"] for k_ in ["none", "baseline", "optimized"]]).set_index("strategy")
    st.dataframe(table, width="stretch")
    st.subheader("Is it just luck? Run many random scenarios")
    n_mc = st.slider("Number of scenarios", 5, 40, 15)
    if st.button("Run Monte-Carlo"):
        with st.spinner("Simulating..."):
            mc = monte_carlo(CM, RK, WX, n=n_mc, cfg=CFG1)
        st.dataframe(mc.groupby("strategy")[["burned_area_ha", "containment_time_min", "water_drops", "travel_km"]].agg(["mean", "std"]).round(1))
        st.plotly_chart(px.box(mc, x="strategy", y="burned_area_ha", color="strategy", points="all", template="plotly_dark",
                               title="Burned area distribution (lower is better)"), width="stretch")


# ============================================================================= PAGE 4: RISK & TERRAIN
elif PAGE == "🗺️ Risk & Terrain":
    head("Risk & Terrain", "Risk & Terrain")
    st.markdown('<div class="fl-help">The AI model learned from past fires which conditions make ignition likely: dry fuel, dense vegetation, heat, low humidity, wind, slopes and nearness to roads. '
                '<b>Dark red = high ignition risk.</b> Fire crews should watch these zones first.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([7, 3], gap="medium")
    with c2:
        mode = st.radio("Map layer", ["AI ignition risk", "Terrain only"], horizontal=False)
        show_hs = st.checkbox("Real satellite fire detections (NASA FIRMS)", True, disabled=HOTSPOTS is None,
                              help="Available when you build the real dataset with --firms-csv or --firms-key")
        st.markdown("**🔍 Inspect a location**")
        ilat = st.number_input("Latitude (°N)", value=round(CENTER[0], 4), format="%.4f", key="ilat")
        ilon = st.number_input("Longitude (°E)", value=round(CENTER[1], 4), format="%.4f", key="ilon")
        ir, ic = latlon_to_cell(ilat, ilon, CENTER)
        st.markdown(sty.card("Selected cell", sty.rows([
            ("Elevation", f'{CM["elevation"][ir, ic]:.0f} m', "#fff"), ("Slope", f'{CM["slope"][ir, ic]:.0f}°', "#fff"),
            ("Vegetation", VEG_NAMES[int(CM["veg_type"][ir, ic])], "#fff"), ("Fuel moisture", f'{CM["moisture"][ir, ic] * 100:.0f}%', "#fff"),
            ("Ignition risk", f"{RK[ir, ic]:.0%}", danger(RK[ir, ic], 0.4, 0.7)),
            ("Distance to road", f'{CM["road_dist"][ir, ic]:.0f} m', "#fff")])), unsafe_allow_html=True)
        top = np.dstack(np.unravel_index(np.argsort(RK, axis=None)[::-1][:5], RK.shape))[0]
        st.markdown("**Top 5 highest-risk spots**")
        st.dataframe(pd.DataFrame([dict(lat=round(float(cell_to_latlon(r, c, CENTER)[0]), 4), lon=round(float(cell_to_latlon(r, c, CENTER)[1]), 4),
                                        risk=round(float(RK[r, c]), 2)) for r, c in top]), hide_index=True, width="stretch")
    pts = None
    if HOTSPOTS is not None and show_hs:
        from geo import bbox
        s_, w_, n_, e_ = bbox(CENTER)
        inn = HOTSPOTS[HOTSPOTS.latitude.between(s_, n_) & HOTSPOTS.longitude.between(w_, e_)]
        pts = [latlon_to_cell(a_, b_, CENTER) for a_, b_ in zip(inn.latitude, inn.longitude)]
    sett0 = SETT.copy()
    sett0["status"] = 0
    with c1:
        st.image(draw_map(BASE, CM, np.zeros_like(CM["veg_type"], np.uint8), None, dict(risk=mode.startswith("AI"), fire=False, contours=True),
                          CENTER, risk=RK, settle=sett0, station=SIM["base"], hotspots=pts), width="stretch")
        st.markdown('<div class="fl-legend"><span><i style="background:#ffeda0"></i>Low risk</span><span><i style="background:#bd0026"></i>High risk</span>'
                    '<span><i style="background:#2ecc71"></i>Village</span><span><i style="background:#fff"></i>Station</span></div>', unsafe_allow_html=True)
    fi = pd.Series(MET["feature_importance"]).sort_values()
    nice = {"elevation_m": "Elevation", "slope_deg": "Slope", "veg_code": "Vegetation type", "veg_density": "Vegetation density", "fuel_moisture": "Fuel moisture",
            "road_dist_m": "Distance to road", "temp_c": "Temperature", "humidity_pct": "Humidity", "wind_speed_kmh": "Wind speed"}
    fi.index = [nice.get(i, i) for i in fi.index]
    st.plotly_chart(px.bar(fi, orientation="h", template="plotly_dark", title="What drives the AI's risk estimate?", labels={"value": "importance", "index": ""}).update_layout(showlegend=False), width="stretch")


# ============================================================================= PAGE 5: DATA & MODEL
elif PAGE == "📊 Data & Model":
    head("Data & Model", "Data & Model")
    st.markdown(f'<div class="fl-help">Currently using <b>{META["source"].upper()}</b> data. '
                + ("All three input files were generated by our code (modelled on Nilgiri hills) with deliberate errors to test the cleaning."
                   if META["source"] == "synthetic" else "Terrain, weather, roads and buildings come from real public sources (see attributions below).")
                + "</div>", unsafe_allow_html=True)
    st.subheader("1. Data source")
    d_dir, d_src = resolve_data_dir(META["source"])
    files = []
    for f in ["cells.csv", "weather.csv", "historical_fires.csv", "settlements.csv", "hotspots.csv"]:
        p = d_dir / f if (d_dir / f).exists() else DATA_DIR / f
        if p.exists():
            files.append(dict(file=f, rows=len(pd.read_csv(p)), folder=str(p.parent.relative_to(p.parents[1])) if p.parent != DATA_DIR else "data"))
    st.dataframe(pd.DataFrame(files), hide_index=True, width="stretch")
    opts = ["auto", "synthetic"] + (["real"] if (REAL_DIR / "cells.csv").exists() else [])
    c = st.columns([2, 2, 4])
    choice = c[0].selectbox("Use data source", opts, help="auto = real data if data/real exists, else synthetic")
    if c[1].button("Rebuild with this source"):
        with st.spinner("Cleaning data and retraining the AI model..."):
            run_ml(source=choice, verbose=False)
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    if not (REAL_DIR / "cells.csv").exists():
        st.info("**Want real-world data?** On a computer with internet run once:  `python data_gen/fetch_real_data.py`  "
                "(real elevation, weather, roads, land cover and buildings for Ooty). Then come back here and choose *real*. "
                "Details in README.md and docs/TECHNICAL_DOCUMENTATION.md.")
    for a_ in META.get("attribution", []):
        st.caption("• " + a_)
    st.subheader("2. Cleaning report (what was wrong and what we fixed)")
    rep = {k: v for k, v in PREP.items() if k != "data_source"}
    flat = []
    for k_, v in rep.items():
        flat.append(dict(item=k_.replace("_", " "), value=str(v) if isinstance(v, dict) else v))
    st.dataframe(pd.DataFrame(flat), hide_index=True, width="stretch")
    st.subheader("3. AI model quality")
    sel = MET["selected_model"]
    m = MET[sel]
    k = st.columns(4)
    k[0].metric("Model", sel)
    k[1].metric("ROC-AUC", m["roc_auc"], help="1.0 = perfect, 0.5 = coin flip")
    k[2].metric("Precision-recall AUC", m["pr_auc"])
    k[3].metric("5-fold cross-validation", m["cv_auc_5fold"])
    fv = MET.get("firms_validation")
    if fv:
        st.markdown("**Check against real NASA satellite fire detections**")
        st.json(fv)
    if HOTSPOTS is not None and len(HOTSPOTS):
        hh = HOTSPOTS.copy()
        hh["month"] = pd.to_datetime(hh["acq_date"]).dt.month
        st.plotly_chart(px.bar(hh.groupby("month").size().reset_index(name="detections"), x="month", y="detections", template="plotly_dark",
                               title="Real satellite fire detections by month (regional fire season)"), width="stretch")
    st.subheader("4. Weather used by the simulator (first 24 h)")
    w = WX.copy()
    w["hours"] = np.arange(len(w)) * STEP_MIN / 60
    w = w[w.hours <= 24]
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.line(w, x="hours", y=["temp_c", "humidity_pct"], template="plotly_dark", title="Temperature (°C) and humidity (%)"), width="stretch")
    c2.plotly_chart(px.line(w, x="hours", y=["wind_speed_kmh", "wind_dir_deg"], template="plotly_dark", title="Wind speed (km/h) and direction (° it blows FROM)"), width="stretch")


# ============================================================================= PAGE 6: HELP
else:
    head("Help", "How to read this dashboard")
    st.markdown("""
### In one sentence
FIRELINE predicts **where a wildfire is likely to start**, simulates **how it spreads** hour by hour, and tests **how a limited number of fire units should fight it**.

### Quick start (30 seconds)
1. Open **🔥 Fire Simulation** and press **▶ Play**.
2. Switch **Firefighting strategy** between *AI-Optimised*, *Baseline* and *No firefighting* to see the difference.
3. Open **⚖️ Compare Strategies** to watch two plans side by side with the same fire.
4. Open **⚡ Wind Shift (12th hour)** to see what happens when the wind reverses, a unit fails and a new fire starts, and how the adaptive plan copes.

### Reading the map
| What you see | Meaning |
|---|---|
| Orange glow | Fire burning right now |
| Dark brown area | Already burnt |
| Blue patches | Put out by firefighters |
| Light-blue tint | Doused with water, hard to ignite for 3 hours |
| Coloured diamond **U1, U2…** | Fire units (dotted line = where they just travelled) |
| White star | Fire station (units refill water here) |
| Squares | Villages: **green** safe, **amber** fire within 500 m, **red** burning or burnt |
| Cyan arrow (top-right) | Wind direction and speed |
| Thin lines | Roads (beige) and 80 m elevation contours (dark) |
| Red ring "NEW FIRE" | A second fire started in another place |

### Numbers explained
- **Area burned** – total ground covered by fire so far (1 hectare = one 100 m × 100 m cell).
- **Rate of spread** – how fast the fire's edge moved in the last hour.
- **Containment** – how much the active fire has shrunk compared with its peak (100% = fire out).
- **Structures at risk / homes threatened** – homes within 500 m of active fire.
- **Evacuation routes open** – villages whose access road is not on fire or right next to it.
- **Response time** – minutes for the nearest working unit to reach the fire.

### Glossary
**Fuel moisture** – how wet plants are (dry = burns easily). **Humidity** – dryness of the air. **Ignition risk** – AI estimate (0–1) of how easily a spot catches fire. **Spotting** – burning embers carried by wind that start new fires. **Baseline** – simple strategy: go to the nearest fire. **Adaptive** – strategy that notices changes and re-plans on its own.

### Honest limits
Fire spread is a simplified physical model, not a weather-service forecast. With the built-in demo data the numbers are illustrative; with real data (see *Data & Model*) the terrain and weather are real but the fire-risk labels are still simulated.""")
