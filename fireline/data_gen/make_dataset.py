"""
Synthetic-but-realistic dataset generator (Nilgiri-hills style terrain).
Produces 3 deliberately MESSY files so the preprocessing pipeline has real work to do:
  data/cells.csv             - 64x64 terrain/vegetation/moisture grid
  data/weather.csv           - hourly weather for 72 h
  data/historical_fires.csv  - past ignition observations (training set for the ML model)
Messiness injected: missing values, duplicates, sentinel -9999, mixed units
(% vs fraction, m/s vs km/h), inconsistent text labels, impossible sensor values.

On the day of the hackathon, replace these files with the organisers' datasets and edit
ml_module/preprocess.py (column-name mapping) - nothing else changes.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import GRID as G, DATA_DIR, CELL_M


def field(rng, sigma):
    n = gaussian_filter(rng.normal(size=(G, G)), sigma, mode="reflect")
    return (n - n.min()) / (n.max() - n.min())


def build_terrain(seed=7):
    rng = np.random.default_rng(seed)
    elev = 1800 + 700 * (0.65 * field(rng, 9) + 0.35 * field(rng, 3.5))
    vn, pn = field(rng, 5), field(rng, 6)
    vtype = np.full((G, G), 3)
    vtype[vn < 0.50] = 2
    vtype[vn < 0.33] = 1
    vtype[(pn > 0.68) & (vn >= 0.5)] = 4
    vtype[elev < np.percentile(elev, 3)] = 0          # lakes / rock
    density = np.clip(0.25 + 0.75 * field(rng, 4), 0.1, 1.0)
    moist = 0.07 + 0.25 * field(rng, 7) + 0.05 * (vtype == 3)
    moist = np.clip(moist, 0.04, 0.40)
    moist[vtype == 0] = 0.40
    road = np.zeros((G, G), bool)
    for _ in range(3):
        (r0, c0), (r1, c1) = rng.integers(0, G, (2, 2))
        n = 200
        rr = np.linspace(r0, r1, n).round().astype(int)
        cc = np.linspace(c0, c1, n).round().astype(int)
        road[rr, cc] = True
    road_dist = distance_transform_edt(~road) * CELL_M
    gy, gx = np.gradient(elev, CELL_M)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    return dict(elev=elev, vtype=vtype, density=density, moist=moist,
                road_dist=road_dist, slope=slope_deg)


LABELS = {0: ["Rock/Water", "rock/water", "WATER"], 1: ["Grassland", "grassland ", "GRASSLAND"],
          2: ["Scrub", "scrub", "Shrub"], 3: ["Shola Forest", "shola forest", "Forest "],
          4: ["Plantation", "plantation", "PLANTATION"]}


def make_cells(T, rng):
    rr, cc = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    df = pd.DataFrame(dict(row=rr.ravel(), col=cc.ravel(),
                           elevation_m=T["elev"].ravel().round(1),
                           veg_type=[LABELS[v][rng.integers(0, 3)] for v in T["vtype"].ravel()],
                           veg_density=T["density"].ravel().round(3),
                           fuel_moisture=T["moist"].ravel().round(3),
                           road_dist_m=T["road_dist"].ravel().round(0)))
    n = len(df)
    df.loc[rng.choice(n, int(.015 * n), replace=False), "elevation_m"] = -9999     # sentinel
    df.loc[rng.choice(n, int(.03 * n), replace=False), "veg_density"] = np.nan
    df.loc[rng.choice(n, int(.03 * n), replace=False), "fuel_moisture"] = np.nan
    pct = rng.choice(n, int(.04 * n), replace=False)
    df.loc[pct, "fuel_moisture"] = df.loc[pct, "fuel_moisture"] * 100                 # % instead of fraction
    df.loc[rng.choice(n, int(.01 * n), replace=False), "veg_type"] = None
    df = pd.concat([df, df.sample(int(.02 * n), random_state=1)])                   # duplicates
    return df.sample(frac=1, random_state=3).reset_index(drop=True)


def make_weather(rng, hours=72):
    ts = pd.date_range("2026-03-14 10:00", periods=hours, freq="h")
    h = np.arange(hours)
    hod = (ts.hour.values + ts.minute.values / 60)
    temp = 22 + 7 * np.sin((hod - 9) / 24 * 2 * np.pi) + rng.normal(0, .6, hours)
    hum = 45 - 22 * np.sin((hod - 9) / 24 * 2 * np.pi) + rng.normal(0, 2, hours)
    wind = 14 + 8 * np.sin((hod - 10) / 24 * 2 * np.pi) + rng.normal(0, 2, hours)
    wdir = np.where(h < 10, 250, 320) + rng.normal(0, 6, hours)       # wind shift at hour 10
    wdir = np.where((h >= 8) & (h < 10), 285, wdir)
    rain = np.zeros(hours)
    rain[48:51] = [0.8, 1.5, 0.5]
    df = pd.DataFrame(dict(timestamp=ts.astype(str), temp_c=temp.round(1),
                           humidity_pct=np.clip(hum, 8, 98).round(1),
                           wind_speed=np.clip(wind, 2, None).round(1), wind_unit="kmh",
                           wind_dir_deg=(wdir % 360).round(0), rain_mm=rain))
    ms = rng.choice(hours, 4, replace=False)
    df.loc[ms, "wind_speed"] = (df.loc[ms, "wind_speed"] / 3.6).round(1)
    df.loc[ms, "wind_unit"] = "ms"
    for col in ["temp_c", "humidity_pct", "wind_speed", "wind_dir_deg"]:
        df.loc[rng.choice(hours, 3, replace=False), col] = np.nan
    df.loc[rng.choice(hours, 2, replace=False), "humidity_pct"] = 999       # faulty sensor
    return pd.concat([df, df.sample(4, random_state=2)]).sample(frac=1, random_state=5).reset_index(drop=True)


def make_history(T, rng, n=15000):
    idx = rng.integers(0, G * G, n)
    f = lambda a: a.ravel()[idx]
    temp = np.clip(rng.normal(22, 6, n), 4, 40)
    hum = np.clip(75 - 1.2 * (temp - 20) + rng.normal(0, 15, n), 8, 98)
    wind = rng.gamma(3.0, 5.0, n).clip(1, 60)
    fuelf = np.array([0, 1.0, .85, .6, 1.1])[f(T["vtype"])] * (0.4 + 0.6 * f(T["density"]))
    logit = (-4.6 + 2.4 * fuelf - 9 * f(T["moist"]) + 0.10 * (temp - 20) - 0.04 * (hum - 50)
             + 0.05 * wind + 0.05 * f(T["slope"]) + 1.3 * np.exp(-f(T["road_dist"]) / 800)
             + rng.normal(0, .5, n))
    p = 1 / (1 + np.exp(-logit)); p[f(T["vtype"]) == 0] = 0
    df = pd.DataFrame(dict(
        date=pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 1000, n), "D"),
        row=idx // G, col=idx % G, elevation_m=f(T["elev"]).round(1),
        slope_deg=f(T["slope"]).round(2),
        veg_type=[LABELS[v][0] for v in f(T["vtype"])],
        veg_density=f(T["density"]).round(3), fuel_moisture=f(T["moist"]).round(3),
        road_dist_m=f(T["road_dist"]).round(0), temp_c=temp.round(1),
        humidity_pct=hum.round(1), wind_speed_kmh=wind.round(1),
        ignited=(rng.random(n) < p).astype(int)))
    for col in ["veg_density", "fuel_moisture", "temp_c", "humidity_pct", "wind_speed_kmh"]:
        df.loc[rng.choice(n, int(.03 * n), replace=False), col] = np.nan
    return pd.concat([df, df.sample(int(.01 * n), random_state=4)]).reset_index(drop=True)


def make_settlements(T, seed=7, n=8):
    """Synthetic villages placed next to roads (separate RNG so other datasets are unchanged)."""
    rng = np.random.default_rng(seed + 1000)
    road = np.argwhere(T["road_dist"] < 1)
    rows, tries = [], 0
    while len(rows) < n and tries < 5000 and len(road):
        tries += 1
        r, c = road[rng.integers(len(road))] + rng.integers(-2, 3, 2)
        r, c = int(np.clip(r, 0, G - 1)), int(np.clip(c, 0, G - 1))
        if T["vtype"][r, c] == 0 or np.hypot(r - 6, c - 6) < 12:
            continue
        if any(np.hypot(r - a, c - b) < 10 for a, b, *_ in rows):
            continue
        homes = int(np.clip(rng.lognormal(4.3, 0.7), 20, 450))
        rows.append((r, c, homes))
    return pd.DataFrame([dict(name=f"Village {chr(65 + i)}", row=r, col=c, homes=h, population=int(h * 4))
                         for i, (r, c, h) in enumerate(rows)])


def main(seed=7):
    DATA_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    T = build_terrain(seed)
    make_cells(T, rng).to_csv(DATA_DIR / "cells.csv", index=False)
    make_weather(rng).to_csv(DATA_DIR / "weather.csv", index=False)
    h = make_history(T, rng)
    h.to_csv(DATA_DIR / "historical_fires.csv", index=False)
    make_settlements(T, seed).to_csv(DATA_DIR / "settlements.csv", index=False)
    print(f"[data] wrote cells.csv, weather.csv, historical_fires.csv  (ignition rate {h.ignited.mean():.1%})")


if __name__ == "__main__":
    main()
