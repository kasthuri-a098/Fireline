"""MEMBER 2 entry point: run_scenario() / compare() / monte_carlo()  (+ 12th-hour disruption support)."""
import numpy as np
import pandas as pd
from scipy.ndimage import label, binary_dilation
from config import SIM, SIM2, DISRUPT, STEP_MIN, CELL_M
from sim_module.fire_model import FireModel
from sim_module.agents import (Unit, update_unit, BaselineStrategy, OptimizedStrategy,
                               ProjectionStrategy)


def pick_ignitions(cmap, risk, seed, n):
    """Ignitions are drawn from the high-risk, flammable zone (same for every strategy)."""
    rng = np.random.default_rng(seed)
    cand = np.argwhere((risk > np.percentile(risk[cmap["fuel"] > 0], 90)) & (cmap["fuel"] > 0))
    out = []
    while len(out) < n and len(cand):
        p = tuple(cand[rng.integers(len(cand))])
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) > 8 for q in out):
            out.append(p)
    return out


def pick_secondary(cmap, risk, ignitions, base, seed, n):
    """Ordered list of candidate cells for new ignitions in SEPARATE regions
    (far from initial fires and from the station). Same list for every strategy."""
    rng = np.random.default_rng([seed, 999])
    rr, cc = np.indices(cmap["fuel"].shape)
    ok = (cmap["fuel"] > 0) & (risk > np.percentile(risk[cmap["fuel"] > 0], 60))
    for (r, c) in ignitions:
        ok &= np.hypot(rr - r, cc - c) > 20
    ok &= np.hypot(rr - base[0], cc - base[1]) > 10
    cand = np.argwhere(ok)
    if len(cand) == 0:
        cand = np.argwhere(cmap["fuel"] > 0)
    rng.shuffle(cand)
    return [tuple(x) for x in cand[:max(n * 20, 20)]]


def _fronts(state):
    lab, n = label(binary_dilation(state == 1, iterations=2))
    return n


def run_scenario(cmap, risk, weather, strategy="baseline", seed=0, cfg=None, ignitions=None,
                 disruption=None, risk_fn=None):
    """strategy: 'none' | 'baseline' | 'optimized' | 'original' | 'adaptive'
    disruption: dict like config.DISRUPT (wind reversal, speed-up, unit failure, secondary ignition)
                applied INSIDE the running simulation at disruption['step'] (no restart)."""
    cfg = {**SIM, **(cfg or {})}
    dis = {**DISRUPT, **disruption} if disruption is not None else None
    model = FireModel(cmap, weather, cfg)
    ign = ignitions or pick_ignitions(cmap, risk, seed, cfg["n_ignitions"])
    model.ignite(ign)
    units = [] if strategy == "none" else [Unit(i, cfg["base"], cfg["water_cap"]) for i in range(cfg["n_units"])]
    if strategy == "original":
        strat = ProjectionStrategy("original", False, risk)
    elif strategy == "adaptive":
        strat = ProjectionStrategy("adaptive", True, risk, risk_fn)
    else:
        strat = {"baseline": BaselineStrategy, "optimized": OptimizedStrategy}.get(strategy, lambda: None)()
    sec_list = pick_secondary(cmap, risk, ign, cfg["base"], seed, dis["n_secondary"]) if dis else []

    states, wets = [model.state.copy()], [model.wet_left > 0]
    upos, uwater, ufail, wind = [], [], [], []
    ever = model.state > 0
    t_out, events, secondary_cells = None, [], []
    snap = None                      # resource/burn counters right before the disruption
    reassess = None
    busy_steps = alive_steps = 0
    peak_fronts = 0
    max_step_move = 0
    T = cfg["max_steps"]
    for t in range(T):
        disrupted = dis is not None and t >= dis["step"]
        if model.n_burning() == 0 and (dis is None or t > dis["step"]):   # disruption may still re-ignite
            t_out = t * STEP_MIN
            break
        if dis is not None and t == dis["step"]:
            snap = dict(burned=int(ever.sum()), drops=sum(u.drops for u in units),
                        travel=sum(u.dist_km for u in units), water=sum(u.water for u in units))
            model.apply_weather_disruption(t, dis["reverse"], dis["speed_mult"])
            events.append(dict(step=t, type="wind_shift",
                               text=f"Wind {'reversed' if dis['reverse'] else 'changed'}, speed x{dis['speed_mult']}"))
            if units and dis["fail_unit"] is not None and dis["fail_unit"] < len(units):
                units[dis["fail_unit"]].failed = True
                events.append(dict(step=t, type="unit_failure", unit=dis["fail_unit"],
                                   text=f"Unit U{dis['fail_unit'] + 1} failed"))
            for cell in sec_list:
                if len(secondary_cells) >= dis["n_secondary"]:
                    break
                if model.state[cell] == 0:
                    model.ignite([cell])
                    secondary_cells.append(cell)
                    events.append(dict(step=t, type="secondary_ignition", cell=cell,
                                       text=f"New ignition at {cell}"))
            ever |= model.state > 0
            # revised vulnerability maps (what the system believes before / after the disruption)
            obs = model.weather_at(t)
            reassess = dict(
                arrival_before=model.project(lambda k: model.weather_at(t + k, "forecast"), 18),
                arrival_after=model.project(lambda k: obs, 18))
        upos.append([(u.r, u.c) for u in units]); uwater.append([u.water for u in units])
        ufail.append([u.failed for u in units])
        w_now = model.weather_at(t)
        wind.append((float(w_now["wind_speed_kmh"]), float(w_now["wind_dir_deg"])))
        if disrupted:
            peak_fronts = max(peak_fronts, _fronts(model.state))
        if units:
            for u, tg in zip(units, strat.assign(units, model, risk, t)):
                before = (u.r, u.c, u.water, u.refill_left)
                update_unit(u, tg, model, cfg)
                if disrupted and not u.failed:
                    alive_steps += 1
                    busy_steps += int((u.r, u.c) != before[:2] or u.water != before[2]
                                      or u.refill_left > 0 or before[3] > 0)
                max_step_move = max(max_step_move, max(abs(u.r - before[0]), abs(u.c - before[1])))
        u_rand = np.random.default_rng([seed, t]).random(model.shape)   # common random numbers
        spot = np.random.default_rng([seed, t, 7]).random(model.shape + (4,)) if cfg.get("spotting") else None
        model.step(t, u_rand, spot)
        ever |= model.state > 0
        states.append(model.state.copy()); wets.append(model.wet_left > 0)
    upos.append([(u.r, u.c) for u in units]); uwater.append([u.water for u in units])
    ufail.append([u.failed for u in units])
    states = np.array(states)
    contained = t_out is not None
    # --- integrity checks: burnt area never restored, no teleporting, state continuous ---
    burnt_ok = all(np.all(states[i + 1][states[i] == 2] == 2) and np.all(states[i + 1][states[i] == 3] == 3)
                   for i in range(len(states) - 1))
    metrics = dict(
        strategy=strategy, seed=seed, contained=contained,
        burned_area_ha=int(ever.sum() * (CELL_M ** 2) / 10000),
        containment_time_min=t_out if contained else T * STEP_MIN,
        water_drops=int(sum(u.drops for u in units)),
        travel_km=round(sum(u.dist_km for u in units), 1),
        peak_burning_cells=int(max((s == 1).sum() for s in states)),
    )
    if dis is not None and snap is not None:
        end_t = t_out if contained else T * STEP_MIN
        metrics.update(
            burned_before_disruption_ha=snap["burned"],
            additional_burned_ha=metrics["burned_area_ha"] - snap["burned"],
            containment_after_disruption_min=max(end_t - dis["step"] * STEP_MIN, 0),
            drops_after_disruption=metrics["water_drops"] - snap["drops"],
            travel_after_disruption_km=round(metrics["travel_km"] - snap["travel"], 1),
            max_simultaneous_fronts=int(peak_fronts),
            unit_utilisation_pct=round(100 * busy_steps / max(alive_steps, 1), 1),
            replan_events=len(getattr(strat, "log", []) or []),
            replan_time_ms=(strat.log[0]["replan_ms"] if getattr(strat, "log", None) else None),
            state_integrity_ok=bool(burnt_ok),
            no_teleport_ok=bool(max_step_move <= int(cfg["unit_speed"])),
        )
    return dict(states=states, wet=np.array(wets), unit_pos=np.array(upos), unit_water=np.array(uwater),
                unit_failed=np.array(ufail), wind=np.array(wind), metrics=metrics, ignitions=ign,
                events=events, secondary=secondary_cells, reassess=reassess,
                replan_log=getattr(strat, "log", []), disrupt_step=(dis or {}).get("step"),
                risk_used=getattr(strat, "risk", risk))


def compare(cmap, risk, weather, seed=0, cfg=None, ignitions=None):
    """Mission 1: no-intervention vs baseline vs optimised."""
    return {s: run_scenario(cmap, risk, weather, s, seed, cfg, ignitions=ignitions)
            for s in ["none", "baseline", "optimized"]}


def compare_disruption(cmap, risk, weather, risk_fn, seed=0, cfg=None, disruption=None):
    """Mission 2: identical disruption for every strategy; 'original' never adapts, 'adaptive' does."""
    cfg = {**SIM2, **(cfg or {})}
    dis = {**DISRUPT, **(disruption or {})}
    return {s: run_scenario(cmap, risk, weather, s, seed, cfg, disruption=dis, risk_fn=risk_fn)
            for s in ["none", "baseline", "original", "adaptive"]}


def monte_carlo(cmap, risk, weather, n=20, cfg=None, seed0=100):
    rows = []
    for s in range(seed0, seed0 + n):
        for strat in ["none", "baseline", "optimized"]:
            rows.append(run_scenario(cmap, risk, weather, strat, s, cfg)["metrics"])
    return pd.DataFrame(rows)


def monte_carlo_disruption(cmap, risk, weather, risk_fn, n=20, cfg=None, disruption=None, seed0=100):
    cfg = {**SIM2, **(cfg or {})}
    dis = {**DISRUPT, **(disruption or {})}
    rows = []
    for s in range(seed0, seed0 + n):
        for strat in ["none", "baseline", "original", "adaptive"]:
            rows.append(run_scenario(cmap, risk, weather, strat, s, cfg, disruption=dis, risk_fn=risk_fn)["metrics"])
    return pd.DataFrame(rows)
