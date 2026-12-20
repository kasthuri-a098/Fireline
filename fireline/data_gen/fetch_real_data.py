"""
REAL-WORLD DATA IMPORTER  (run ONCE on a computer with internet; the project then works offline)

    python data_gen/fetch_real_data.py                       # real data for Ooty (default map centre)
    python data_gen/fetch_real_data.py --lat 11.41 --lon 76.70 --firms-csv my_firms.csv
    python data_gen/fetch_real_data.py --firms-key YOUR_FREE_MAP_KEY

What it downloads (all free, no account needed except optional NASA FIRMS):
  * ELEVATION   Open-Meteo Elevation API (Copernicus 90 m DEM)            -> terrain
  * WEATHER     Open-Meteo Historical Weather API (ERA5 reanalysis)       -> 72 h of the most fire-dangerous
                weather in the period + daily history for model training
  * LAND COVER, ROADS, BUILDINGS   OpenStreetMap via the Overpass API     -> vegetation, roads, villages/homes
  * FIRE HOTSPOTS (optional)   NASA FIRMS satellite detections (CSV file or free MAP_KEY)

Output goes to data/real/ with EXACTLY the same column names as the synthetic data, so the rest of the
project needs no changes.  Then:  python run_pipeline.py --data real   or choose "real" in the dashboard.

Honest notes:
  * Fuel moisture is a PROXY (no free global product): derived from humidity, elevation and land cover.
  * Historical ignition LABELS are still simulated (real terrain + real weather days, simulated outcome),
    because a few km^2 contain far too few real fires to train a model. Real NASA hotspots, when given,
    are used to VALIDATE the model instead.
  * OSM coverage varies. Unmapped land is filled from slope (flat = grass, steep = scrub).
"""
import argparse
import datetime as dt
import io
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, distance_transform_edt, binary_dilation, label

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import GRID as G, CELL_M, MAP_CENTER, REAL_DIR, PEOPLE_PER_HOME
from geo import cell_to_latlon, bbox, cell_deg
from data_gen.make_dataset import LABELS

ELEV_URL = "https://api.open-meteo.com/v1/elevation"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{src}/{w},{s},{e},{n}/5/{date}"
VEG_LABEL = {0: "Rock/Water", 1: "Grassland", 2: "Scrub", 3: "Shola Forest", 4: "Plantation"}
VEG_DENSITY = {0: 0.10, 1: 0.55, 2: 0.60, 3: 0.85, 4: 0.80}
SS = 4   # supersampling when rasterising OSM polygons


def http_json(url, params=None, data=None, retries=4, timeout=180):
    """GET/POST returning JSON (Overpass is rate-limited, so retry with back-off)."""
    last = None
    for i in range(retries):
        try:
            r = (requests.post(url, data=data, timeout=timeout) if data is not None
                 else requests.get(url, params=params, timeout=timeout))
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(4 * (i + 1))
    raise RuntimeError(f"request failed: {url} ({last})")


def http_text(url, retries=3, timeout=120):
    for i in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r.text
        except Exception:
            time.sleep(3 * (i + 1))
    return ""


# ------------------------------------------------------------------------------ 1. elevation
def fetch_elevation(center):
    lat, lon = cell_to_latlon(*np.indices((G, G)), center)
    lat, lon = lat.ravel(), lon.ravel()
    out = []
    for i in range(0, len(lat), 100):                          # API limit: 100 coordinates per call
        js = http_json(ELEV_URL, params={"latitude": ",".join(f"{v:.5f}" for v in lat[i:i + 100]),
                                         "longitude": ",".join(f"{v:.5f}" for v in lon[i:i + 100])})
        out += [np.nan if v is None else v for v in js["elevation"]]
        time.sleep(0.25)
        print(f"\r  elevation {min(i + 100, len(lat))}/{len(lat)}", end="")
    print()
    return np.array(out, float).reshape(G, G)


# ------------------------------------------------------------------------------ 2. weather
def fetch_weather(center, start, end):
    js = http_json(ARCHIVE_URL, params=dict(
        latitude=center[0], longitude=center[1], start_date=start, end_date=end, wind_speed_unit="kmh",
        timezone="Asia/Kolkata", hourly="temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation"))
    h = js["hourly"]
    df = pd.DataFrame({"timestamp": pd.to_datetime(h["time"]), "temp_c": h["temperature_2m"],
                       "humidity_pct": h["relative_humidity_2m"], "wind_speed": h["wind_speed_10m"],
                       "wind_dir_deg": h["wind_direction_10m"], "rain_mm": h["precipitation"]})
    df["wind_unit"] = "kmh"
    return df.dropna(subset=["temp_c", "humidity_pct", "wind_speed"]).reset_index(drop=True)


def pick_dangerous_window(df, hours=72):
    """The 72 h with the hottest, driest, windiest weather = the most realistic fire scenario."""
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    danger = z(df.temp_c) - z(df.humidity_pct) + z(df.wind_speed) - 2 * (df.rain_mm > 0.2)
    score = danger.rolling(hours).mean()
    end = int(score.idxmax()) if score.notna().any() else len(df) - 1
    return df.iloc[max(end - hours + 1, 0):end + 1].copy()


def daily_summary(df):
    d = df.set_index("timestamp").resample("D").agg({"temp_c": "max", "humidity_pct": "min", "wind_speed": "max", "rain_mm": "sum"})
    return d.dropna().reset_index().rename(columns={"wind_speed": "wind_speed_kmh"})


# ------------------------------------------------------------------------------ 3. OpenStreetMap
def overpass(q):
    return http_json(OVERPASS_URL, data={"data": q})["elements"]


def fetch_osm(center):
    s, w, n, e = bbox(center)
    hdr = f"[out:json][timeout:180][bbox:{s:.6f},{w:.6f},{n:.6f},{e:.6f}];"
    q_geo = hdr + ('(way["highway"];way["natural"~"^(wood|scrub|grassland|water|bare_rock|heath|wetland|scree)$"];'
                   'way["landuse"~"^(forest|meadow|grass|farmland|orchard|plantation|residential|industrial|commercial|reservoir|farmyard|allotments)$"];'
                   'way["waterway"="riverbank"];);out geom;')
    q_bld = hdr + '(way["building"];);out center;'
    q_pl = hdr + 'node["place"~"^(city|town|village|hamlet|suburb|locality)$"];out;'
    geo = overpass(q_geo)
    time.sleep(3)
    bld = overpass(q_bld)
    time.sleep(3)
    places = overpass(q_pl)
    return geo, bld, places


def classify(tags):
    hw = tags.get("highway")
    if hw and hw not in ("footway", "path", "steps", "cycleway", "pedestrian", "bridleway"):
        return "road", None
    nat, lu = tags.get("natural"), tags.get("landuse")
    if nat in ("water", "bare_rock", "scree") or tags.get("waterway") == "riverbank" or lu in ("reservoir", "residential", "industrial", "commercial"):
        return "veg", 0
    if nat == "wood" or lu == "forest":
        return "veg", 3
    if lu in ("plantation", "orchard"):
        return "veg", 4
    if nat in ("scrub", "heath"):
        return "veg", 2
    if nat in ("grassland", "wetland") or lu in ("meadow", "grass", "farmland", "farmyard", "allotments"):
        return "veg", 1
    return None, None


def _to_px(center):
    dlat, dlon = cell_deg(center[0])
    h = (G - 1) / 2
    return lambda lat, lon: (((lon - center[1]) / dlon + h + 0.5) * SS, ((center[0] - lat) / dlat + h + 0.5) * SS)


def rasterise(geo, center):
    px = _to_px(center)
    veg = Image.new("L", (G * SS, G * SS), 255)
    road = Image.new("L", (G * SS, G * SS), 0)
    dv, dr = ImageDraw.Draw(veg), ImageDraw.Draw(road)
    items = []
    for el in geo:
        if el.get("type") != "way" or "geometry" not in el:
            continue
        kind, code = classify(el.get("tags", {}))
        pts = [px(p["lat"], p["lon"]) for p in el["geometry"]]
        if kind == "road" and len(pts) > 1:
            dr.line(pts, fill=255, width=3)
        elif kind == "veg" and len(pts) > 2:
            items.append((code, pts))
    for prio in (1, 2, 3, 4, 0):                                # water / built-up drawn last (on top)
        for code, pts in items:
            if code == prio:
                dv.polygon(pts, fill=code)
    a = np.asarray(veg).reshape(G, SS, G, SS)
    counts = np.stack([(a == k).sum((1, 3)) for k in range(5)], -1)
    mapped = counts.sum(-1)
    vegc = np.where(mapped >= SS * SS / 4, counts.argmax(-1), -1)
    roadm = np.asarray(road).reshape(G, SS, G, SS).max((1, 3)) > 0
    return vegc, roadm


def settlements_from(bld, places, center):
    px = _to_px(center)
    dlat, dlon = cell_deg(center[0])
    h = (G - 1) / 2
    cnt = np.zeros((G, G))
    for el in bld:
        c = el.get("center") or ({"lat": el.get("lat"), "lon": el.get("lon")} if "lat" in el else None)
        if not c or c.get("lat") is None:
            continue
        col = int(round((c["lon"] - center[1]) / dlon + h))
        row = int(round((center[0] - c["lat"]) / dlat + h))
        if 0 <= row < G and 0 <= col < G:
            cnt[row, col] += 1
    lab, n = label(binary_dilation(cnt > 0, iterations=2))
    pl = [(p["tags"].get("name"), (center[0] - p["lat"]) / dlat + h, (p["lon"] - center[1]) / dlon + h)
          for p in places if p.get("tags", {}).get("name")]
    rows = []
    for k in range(1, n + 1):
        m = lab == k
        homes = int(cnt[m].sum())
        if homes < 5:
            continue
        rr, cc = np.nonzero(m)
        w = cnt[rr, cc] + 1e-9
        r0, c0 = float((rr * w).sum() / w.sum()), float((cc * w).sum() / w.sum())
        name = None
        if pl:
            dist = [np.hypot(r0 - a, c0 - b) for _, a, b in pl]
            if min(dist) < 8:
                name = pl[int(np.argmin(dist))][0]
        rows.append(dict(name=name or f"Settlement {k}", row=int(round(r0)), col=int(round(c0)), homes=homes,
                         population=int(homes * PEOPLE_PER_HOME)))
    rows.sort(key=lambda d: -d["homes"])
    return pd.DataFrame(rows[:12], columns=["name", "row", "col", "homes", "population"])


# ------------------------------------------------------------------------------ 4. FIRMS hotspots
def load_firms(csv_paths, key, source, days, center, end_date, buffer_deg=0.25):
    s, w, n, e = bbox(center)
    s, w, n, e = s - buffer_deg, w - buffer_deg, n + buffer_deg, e + buffer_deg
    frames = []
    for p in csv_paths or []:
        frames.append(pd.read_csv(p))
    if key:
        d = pd.Timestamp(end_date)
        for i in range(0, days, 5):                               # API returns at most 5 days per request
            t = http_text(FIRMS_URL.format(key=key, src=source, w=w, s=s, e=e, n=n, date=(d - pd.Timedelta(days=i + 5)).strftime("%Y-%m-%d")))
            if t.startswith("latitude"):
                frames.append(pd.read_csv(io.StringIO(t)))
            time.sleep(0.3)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df = df[(df.latitude.between(s, n)) & (df.longitude.between(w, e))]
    keep = [c for c in ["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "satellite"] if c in df.columns]
    return df[keep].drop_duplicates().reset_index(drop=True)


# ------------------------------------------------------------------------------ 5. assemble
def smooth_noise(rng, sigma):
    n = gaussian_filter(rng.normal(size=(G, G)), sigma)
    return (n - n.mean()) / (n.std() + 1e-9)


def build_grids(elev, vegc, road, mean_hum, rng):
    e = np.where(np.isnan(elev), np.nanmean(elev), elev)
    gy, gx = np.gradient(e, CELL_M)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    veg = vegc.copy()
    unmapped = veg < 0
    veg[unmapped] = np.where(slope[unmapped] < 6, 1, 2)          # unmapped land: flat -> grass, steep -> scrub
    dens = np.clip(np.vectorize(VEG_DENSITY.get)(veg) + 0.12 * smooth_noise(rng, 4), 0.1, 1.0)
    moist = np.clip(0.05 + 0.003 * (mean_hum - 30) + 0.00004 * (e - 1800) + 0.04 * (veg == 3) + 0.03 * smooth_noise(rng, 6), 0.04, 0.40)
    moist[veg == 0] = 0.40
    rd = distance_transform_edt(~road) * CELL_M if road.any() else np.full((G, G), 3000.0)
    return dict(elev=e, vtype=veg, density=dens, moist=moist, road_dist=rd, slope=slope), elev


def make_history_real(T, daily, rng, n=15000):
    idx = rng.integers(0, G * G, n)
    f = lambda a: a.ravel()[idx]
    day = daily.iloc[rng.integers(0, len(daily), n)].reset_index(drop=True)
    fuelf = np.array([0, 1.0, .85, .6, 1.1])[f(T["vtype"])] * (0.4 + 0.6 * f(T["density"]))
    temp, hum, wind = day.temp_c.to_numpy(), day.humidity_pct.to_numpy(), day.wind_speed_kmh.to_numpy()
    logit = (-4.6 + 2.4 * fuelf - 9 * f(T["moist"]) + 0.10 * (temp - 20) - 0.04 * (hum - 50) + 0.05 * wind
             + 0.05 * f(T["slope"]) + 1.3 * np.exp(-f(T["road_dist"]) / 800) + rng.normal(0, .5, n))
    p = 1 / (1 + np.exp(-logit))
    p[f(T["vtype"]) == 0] = 0
    return pd.DataFrame(dict(
        date=pd.to_datetime(day.timestamp).dt.strftime("%Y-%m-%d"), row=idx // G, col=idx % G, elevation_m=f(T["elev"]).round(1),
        slope_deg=f(T["slope"]).round(2), veg_type=[VEG_LABEL[v] for v in f(T["vtype"])], veg_density=f(T["density"]).round(3),
        fuel_moisture=f(T["moist"]).round(3), road_dist_m=f(T["road_dist"]).round(0), temp_c=temp.round(1),
        humidity_pct=hum.round(1), wind_speed_kmh=wind.round(1), ignited=(rng.random(n) < p).astype(int)))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download real-world data for the FIRELINE project")
    ap.add_argument("--lat", type=float, default=MAP_CENTER[0])
    ap.add_argument("--lon", type=float, default=MAP_CENTER[1])
    ap.add_argument("--end", default=(dt.date.today() - dt.timedelta(days=7)).isoformat(), help="last weather day (archive lags ~5 days)")
    ap.add_argument("--days", type=int, default=730, help="how many days of weather history to fetch")
    ap.add_argument("--out", default=str(REAL_DIR))
    ap.add_argument("--skip-osm", action="store_true", help="skip OpenStreetMap (then vegetation is derived from slope only)")
    ap.add_argument("--firms-csv", nargs="*", help="NASA FIRMS CSV file(s) downloaded from firms.modaps.eosdis.nasa.gov/download")
    ap.add_argument("--firms-key", help="free NASA FIRMS MAP_KEY (fetches via API, 5 days per request)")
    ap.add_argument("--firms-source", default="VIIRS_SNPP_SP")
    ap.add_argument("--firms-days", type=int, default=365)
    a = ap.parse_args(argv)
    center = (a.lat, a.lon)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    attr = []

    print("[1/5] elevation (Open-Meteo / Copernicus DEM)")
    elev = fetch_elevation(center)
    attr.append("Elevation: Copernicus DEM GLO-90 via Open-Meteo Elevation API (CC BY 4.0)")

    print("[2/5] weather history (Open-Meteo / ERA5)")
    start = (pd.Timestamp(a.end) - pd.Timedelta(days=a.days)).strftime("%Y-%m-%d")
    wx = fetch_weather(center, start, a.end)
    win = pick_dangerous_window(wx)
    daily = daily_summary(wx)
    out_w = win.copy()
    out_w["timestamp"] = out_w.timestamp.astype(str)
    out_w[["timestamp", "temp_c", "humidity_pct", "wind_speed", "wind_unit", "wind_dir_deg", "rain_mm"]].to_csv(out / "weather.csv", index=False)
    daily.to_csv(out / "weather_daily.csv", index=False)
    attr.append("Weather: ERA5 reanalysis via Open-Meteo Historical Weather API (CC BY 4.0)")
    print(f"      scenario weather = most fire-dangerous 72 h: {win.timestamp.iloc[0]} -> {win.timestamp.iloc[-1]}")

    vegc, road = np.full((G, G), -1), np.zeros((G, G), bool)
    sett = pd.DataFrame(columns=["name", "row", "col", "homes", "population"])
    if not a.skip_osm:
        print("[3/5] land cover, roads and buildings (OpenStreetMap / Overpass)")
        try:
            geo, bld, places = fetch_osm(center)
            vegc, road = rasterise(geo, center)
            sett = settlements_from(bld, places, center)
            attr.append("Land cover, roads, buildings: © OpenStreetMap contributors (ODbL)")
            print(f"      mapped land cover on {(vegc >= 0).mean():.0%} of cells, {int(road.sum())} road cells, {len(sett)} settlements")
        except Exception as e:
            print("      WARNING: OpenStreetMap step failed, continuing without it:", e)
    else:
        print("[3/5] skipped OpenStreetMap")

    print("[4/5] assembling the 64x64 grid")
    T, raw_elev = build_grids(elev, vegc, road, float(wx.humidity_pct.mean()), rng)
    cells = pd.DataFrame(dict(
        row=np.repeat(np.arange(G), G), col=np.tile(np.arange(G), G), elevation_m=raw_elev.ravel().round(1),
        veg_type=[VEG_LABEL[v] for v in T["vtype"].ravel()], veg_density=T["density"].ravel().round(3),
        fuel_moisture=T["moist"].ravel().round(3), road_dist_m=T["road_dist"].ravel().round(0)))
    cells.to_csv(out / "cells.csv", index=False)
    sett.to_csv(out / "settlements.csv", index=False)
    make_history_real(T, daily, rng).to_csv(out / "historical_fires.csv", index=False)
    attr.append("Fuel moisture is a proxy (humidity + elevation + land cover); ignition labels in historical_fires.csv are simulated on real terrain/weather.")

    print("[5/5] NASA FIRMS fire hotspots (optional)")
    hs = load_firms(a.firms_csv, a.firms_key, a.firms_source, a.firms_days, center, a.end)
    if hs is not None and len(hs):
        hs.to_csv(out / "hotspots.csv", index=False)
        attr.append("Fire hotspots: NASA FIRMS (VIIRS/MODIS active fire detections)")
        print(f"      {len(hs)} detections in the wider region")
    else:
        print("      none provided (use --firms-csv or --firms-key to add real hotspots)")
    meta = dict(source="real", center=list(center), attribution=attr, created=dt.datetime.now().isoformat(timespec="seconds"),
                weather_window=[str(win.timestamp.iloc[0]), str(win.timestamp.iloc[-1])], labels_simulated=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nDone. Real dataset written to {out}\nNext:  python run_pipeline.py --data real     (or pick 'real' in the dashboard > Data & Model)")


if __name__ == "__main__":
    main()
