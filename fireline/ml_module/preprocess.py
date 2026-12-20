"""MEMBER 1 - Data cleaning & feature engineering."""
import re
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, distance_transform_edt
from config import GRID as G, CELL_M, FUEL_FACTOR


def veg_code(s):
    """Map messy text labels ('GRASSLAND ', 'Shola forest', None...) to integer codes."""
    if not isinstance(s, str):
        return np.nan
    s = re.sub(r"[^a-z/]", "", s.lower())
    for key, code in [("rock", 0), ("water", 0), ("grass", 1), ("scrub", 2), ("shrub", 2),
                      ("shola", 3), ("forest", 3), ("plant", 4)]:
        if s.startswith(key):
            return code
    return np.nan


def fill_spatial(a, categorical=False):
    """Fill NaNs from spatial neighbours (nearest for categories, smoothed average for numbers)."""
    a = a.astype(float).copy()
    mask = np.isnan(a)
    if not mask.any():
        return a
    if mask.all():
        return np.zeros_like(a)
    if categorical:
        idx = distance_transform_edt(mask, return_distances=False, return_indices=True)
        return a[tuple(idx)]
    for sigma in (1.5, 3, 6, 12):
        valid = (~np.isnan(a)).astype(float)
        num = gaussian_filter(np.nan_to_num(a), sigma)
        den = gaussian_filter(valid, sigma)
        filled = np.where(den > 1e-3, num / np.maximum(den, 1e-3), np.nan)
        a = np.where(np.isnan(a), filled, a)
        if not np.isnan(a).any():
            break
    return np.where(np.isnan(a), np.nanmedian(a), a)


def clean_cells(df, report):
    df = df.copy()
    report["cells_rows_raw"] = len(df)
    df = df.drop_duplicates(subset=["row", "col"], keep="first")
    report["cells_duplicates_removed"] = report["cells_rows_raw"] - len(df)
    df["elevation_m"] = df["elevation_m"].where(df["elevation_m"] > -500)          # -9999 sentinel
    pct = df["fuel_moisture"] > 1.0
    report["moisture_percent_fixed"] = int(pct.sum())
    df.loc[pct, "fuel_moisture"] /= 100.0
    df["veg_code"] = df["veg_type"].map(veg_code)
    report["cells_missing_before"] = {c: int(df[c].isna().sum()) for c in
                                      ["elevation_m", "veg_code", "veg_density", "fuel_moisture"]}
    grids = {}
    for col, name, cat in [("elevation_m", "elevation", False), ("veg_code", "veg_type", True),
                           ("veg_density", "veg_density", False), ("fuel_moisture", "moisture", False),
                           ("road_dist_m", "road_dist", False)]:
        g = np.full((G, G), np.nan)
        g[df["row"].clip(0, G - 1).values, df["col"].clip(0, G - 1).values] = df[col].values
        grids[name] = fill_spatial(g, cat)
    grids["veg_type"] = grids["veg_type"].round().astype(int)
    grids["veg_density"] = np.clip(grids["veg_density"], 0.05, 1.0)
    grids["moisture"] = np.clip(grids["moisture"], 0.03, 0.45)
    # --- feature engineering ---
    gy, gx = np.gradient(grids["elevation"], CELL_M)
    grids["slope"] = np.degrees(np.arctan(np.hypot(gx, gy)))
    grids["aspect"] = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360
    grids["road"] = grids["road_dist"] < 50                         # cells that contain a road
    ff = np.vectorize(FUEL_FACTOR.get)(grids["veg_type"])
    grids["fuel"] = ff * (0.4 + 0.6 * grids["veg_density"])         # 0 = cannot burn
    return grids


def clean_weather(df, report, step_min=10):
    df = df.copy()
    report["weather_rows_raw"] = len(df)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").set_index("timestamp")
    report["weather_duplicates_removed"] = report["weather_rows_raw"] - len(df)
    ms = df["wind_unit"].str.lower().eq("ms")
    df.loc[ms, "wind_speed"] *= 3.6                                 # m/s -> km/h
    report["wind_unit_converted"] = int(ms.sum())
    bad = (df["humidity_pct"] > 100) | (df["humidity_pct"] < 0)
    report["weather_impossible_values"] = int(bad.sum())
    df.loc[bad, "humidity_pct"] = np.nan
    df = df.rename(columns={"wind_speed": "wind_speed_kmh"})
    cols = ["temp_c", "humidity_pct", "wind_speed_kmh"]
    # circular interpolation for direction
    rad = np.radians(df["wind_dir_deg"])
    s, c = np.sin(rad).interpolate(limit_direction="both"), np.cos(rad).interpolate(limit_direction="both")
    out = df[cols + ["rain_mm"]].copy()
    out["wind_dir_deg"] = (np.degrees(np.arctan2(s, c)) + 360) % 360
    report["weather_missing_before"] = {k: int(df[k].isna().sum()) for k in cols + ["wind_dir_deg"]}
    out[cols] = out[cols].interpolate(limit_direction="both")
    out["rain_mm"] = out["rain_mm"].fillna(0)
    # resample hourly -> 10-minute simulation step
    idx = pd.date_range(out.index[0], out.index[-1], freq=f"{step_min}min")
    rs = out.reindex(out.index.union(idx))
    rs[cols] = rs[cols].interpolate("time")
    sw, cw = (np.sin(np.radians(rs["wind_dir_deg"])).interpolate("time"),
              np.cos(np.radians(rs["wind_dir_deg"])).interpolate("time"))
    rs["wind_dir_deg"] = (np.degrees(np.arctan2(sw, cw)) + 360) % 360
    rs["rain_mm"] = rs["rain_mm"].ffill() / (60 / step_min)          # mm per step
    return rs.loc[idx].reset_index(names="timestamp")


def clean_history(df, report):
    df = df.drop_duplicates().copy()
    df["veg_code"] = df["veg_type"].map(veg_code)
    pct = df["fuel_moisture"] > 1
    df.loc[pct, "fuel_moisture"] /= 100
    num = ["veg_density", "fuel_moisture", "temp_c", "humidity_pct", "wind_speed_kmh"]
    report["history_missing_before"] = {c: int(df[c].isna().sum()) for c in num}
    for c in num + ["veg_code", "elevation_m", "slope_deg", "road_dist_m"]:
        df[c] = df[c].fillna(df[c].median())
    return df
