"""MEMBER 2 - Turns raw simulation output into the numbers a human cares about:
area burned, rate of spread, containment, homes/people threatened, evacuation routes, response time.
analyze() is computed once per scenario; the dashboard just indexes the arrays by time step."""
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation
from config import CELL_M, STEP_MIN, THREAT_RADIUS


def analyze(res, cmap, settl, weather, cfg):
    S = res["states"]
    T = len(S)
    burning, ever = S == 1, S > 0
    area = ever.sum((1, 2)).astype(float)                       # hectares (1 cell = 1 ha)
    active = burning.sum((1, 2)).astype(float)
    peak = np.maximum.accumulate(active)
    containment = np.where(peak > 0, 100 * (1 - active / np.maximum(peak, 1)), 0.0)
    rad = np.sqrt(area / np.pi)
    ros = np.zeros(T)                                           # km/h: growth of the fire's equivalent radius
    for t in range(1, T):
        t0 = max(0, t - 6)
        ros[t] = (rad[t] - rad[t0]) * CELL_M / 1000 / ((t - t0) * STEP_MIN / 60)
    n = len(settl)
    sr, sc = (settl.row.to_numpy(int), settl.col.to_numpy(int)) if n else (np.array([], int),) * 2
    homes = settl.homes.to_numpy(float) if n else np.array([])
    pop = settl.population.to_numpy(float) if n else np.array([])
    # access road cell of each settlement (nearest road cell)
    road = cmap["road"]
    if n and road.any():
        _, idx = distance_transform_edt(~road, return_indices=True)
        ar, ac = idx[0][sr, sc], idx[1][sr, sc]
    else:
        ar, ac = sr, sc
    thr_h, thr_p, lost_h, routes, resp = (np.zeros(T) for _ in range(5))
    status = np.zeros((T, n), np.int8)                          # 0 safe, 1 threatened, 2 burning/burnt
    up, uf = res["unit_pos"], res["unit_failed"]
    for t in range(T):
        b = burning[t]
        if b.any():
            dist = distance_transform_edt(~b)
            blocked = binary_dilation(b, iterations=1)
        else:
            dist, blocked = np.full(b.shape, np.inf), np.zeros_like(b)
        if n:
            lost = np.isin(S[t][sr, sc], (1, 2))
            thr = (dist[sr, sc] <= THREAT_RADIUS) & ~lost
            status[t] = np.where(lost, 2, np.where(thr, 1, 0))
            thr_h[t], thr_p[t] = homes[thr].sum(), pop[thr].sum()
            lost_h[t] = homes[lost].sum()
            routes[t] = n - int(blocked[ar, ac].sum())
        if b.any() and t < len(up) and up.shape[1] > 0:
            alive = ~uf[t].astype(bool)
            if alive.any():
                d = dist[up[t][alive, 0], up[t][alive, 1]]
                resp[t] = d.min() / cfg["unit_speed"] * STEP_MIN
            else:
                resp[t] = np.nan
        else:
            resp[t] = np.nan
    wi = np.minimum(np.arange(T), len(weather) - 1)
    temp = weather.temp_c.to_numpy()[wi]
    hum = weather.humidity_pct.to_numpy()[wi]
    fuel_m = np.clip(cmap["moisture"][cmap["fuel"] > 0].mean() + 0.002 * (50 - hum), 0.02, 0.45) * 100
    wind = np.array(res["wind"])
    if len(wind) < T:
        wind = np.vstack([wind, np.repeat(wind[-1:], T - len(wind), 0)]) if len(wind) else np.zeros((T, 2))
    return dict(area_ha=area, active=active, containment=containment, ros_kmh=ros,
                homes_threatened=thr_h, pop_at_risk=thr_p, homes_lost=lost_h, routes_open=routes,
                routes_total=n, response_min=resp, temp=temp, humidity=hum, fuel_moisture=fuel_m,
                wind_speed=wind[:T, 0], wind_dir=wind[:T, 1], settle_status=status,
                total_homes=float(homes.sum()) if n else 0.0)


def predict_spread(model_cls, cmap, weather, cfg, state, wet, t, wind_now, horizon=18):
    """'Vulnerable regions': probability that each unburned cell ignites within `horizon` steps
    if today's observed wind persists. model_cls = FireModel."""
    m = model_cls(cmap, weather, cfg)
    m.state = state.copy()
    m.wet_left = np.where(wet, cfg["wet_duration"] // 2, 0).astype(np.int16)
    base = m.weather_at(t)
    obs = dict(base, wind_speed_kmh=float(wind_now[0]), wind_dir_deg=float(wind_now[1]))
    return m.project(lambda k: obs, horizon)
