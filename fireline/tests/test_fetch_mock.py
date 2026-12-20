"""Offline test of data_gen/fetch_real_data.py using fake servers that mimic the documented API formats."""
import sys, re, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import data_gen.fetch_real_data as F
from config import MAP_CENTER, GRID as G
from geo import cell_to_latlon

rng = np.random.default_rng(5)

def fake_http_json(url, params=None, data=None, **kw):
    if url == F.ELEV_URL:
        la = [float(x) for x in params["latitude"].split(",")]; lo = [float(x) for x in params["longitude"].split(",")]
        assert len(la) <= 100
        return {"elevation": [2200 + 250 * np.sin(a * 300) + 200 * np.cos(b * 250) for a, b in zip(la, lo)]}
    if url == F.ARCHIVE_URL:
        n = (pd.Timestamp(params["end_date"]) - pd.Timestamp(params["start_date"])).days * 24
        t = pd.date_range(params["start_date"], periods=n, freq="h"); h = t.hour.values
        return {"hourly": {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in t],
                           "temperature_2m": list(18 + 7 * np.sin((h - 9) / 24 * 6.28) + rng.normal(0, 1, n)),
                           "relative_humidity_2m": list(np.clip(55 - 25 * np.sin((h - 9) / 24 * 6.28) + rng.normal(0, 6, n), 8, 99)),
                           "wind_speed_10m": list(np.clip(10 + 6 * rng.random(n), 1, None)),
                           "wind_direction_10m": list(rng.uniform(0, 360, n)),
                           "precipitation": list((rng.random(n) < 0.03) * rng.random(n) * 3)}}
    if url == F.OVERPASS_URL:
        q = data["data"]
        ll = lambda r, c: {"lat": float(cell_to_latlon(r, c, MAP_CENTER)[0]), "lon": float(cell_to_latlon(r, c, MAP_CENTER)[1])}
        poly = lambda pts: [ll(r, c) for r, c in pts]
        if '"building"' in q:
            els = []
            for cr, cc in [(20, 15), (45, 50)]:
                for _ in range(150):
                    r, c = np.clip(rng.normal([cr, cc], 1.5), 0, 63)
                    els.append({"type": "way", "center": ll(r, c), "tags": {"building": "yes"}})
            return {"elements": els}
        if 'node["place"' in q:
            return {"elements": [{"type": "node", **ll(20, 15), "tags": {"place": "village", "name": "Testpur"}}]}
        return {"elements": [
            {"type": "way", "tags": {"natural": "wood"}, "geometry": poly([(0, 0), (0, 30), (63, 30), (63, 0), (0, 0)])},
            {"type": "way", "tags": {"landuse": "meadow"}, "geometry": poly([(0, 40), (0, 63), (30, 63), (30, 40), (0, 40)])},
            {"type": "way", "tags": {"natural": "water"}, "geometry": poly([(40, 35), (40, 42), (46, 42), (46, 35), (40, 35)])},
            {"type": "way", "tags": {"highway": "primary"}, "geometry": [ll(r, 10 + r * 0.6) for r in range(0, 64, 4)]},
            {"type": "way", "tags": {"highway": "footway"}, "geometry": [ll(5, 5), ll(9, 9)]}]}
    raise AssertionError("unexpected url " + url)

F.http_json = fake_http_json
csv = Path("/tmp/firms_fake.csv")
s, w, n, e = F.bbox(MAP_CENTER)
rows = [dict(latitude=s + (n - s) * rng.random(), longitude=w + (e - w) * rng.random(), bright_ti4=330, scan=.4, track=.4,
             acq_date=f"2025-0{rng.integers(1, 4)}-1{rng.integers(0, 9)}", acq_time=800, satellite="N", instrument="VIIRS", confidence="n", frp=3.2, daynight="D") for _ in range(6)]
rows += [dict(latitude=MAP_CENTER[0] + 0.15 * rng.random(), longitude=MAP_CENTER[1] + 0.15 * rng.random(), bright_ti4=330, scan=.4, track=.4,
              acq_date="2025-02-10", acq_time=900, satellite="N", instrument="VIIRS", confidence="h", frp=5, daynight="D") for _ in range(40)]
pd.DataFrame(rows).to_csv(csv, index=False)
OUT = "/tmp/fireline_real_test"
F.main(["--days", "200", "--end", "2025-06-30", "--firms-csv", str(csv), "--out", OUT])
print("OK files:", sorted(p.name for p in Path(OUT).iterdir()))
