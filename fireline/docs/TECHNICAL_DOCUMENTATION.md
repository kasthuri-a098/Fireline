# FIRELINE: Technical Documentation
Methodology, assumptions and limitations (a required deliverable of the problem statement).

## 1. Architecture
```
 data/ (synthetic)  or  data/real/ (fetch_real_data.py)
        |
  ml_module  : clean -> features -> Random Forest/XGBoost -> 64x64 risk heatmap (0..1)
        |            artifacts/clean_map.npz, risk_heatmap.npy, weather_clean.csv, settlements.csv
  sim_module : physics fire spread + units + strategies + analytics -> fire grids, unit (x,y), metrics
        |
  ui_module  : Streamlit dashboard (map, KPIs, comparisons, replay), fully offline
```
Grid 64 x 64, 100 m cells (1 cell = 1 ha), 10-minute steps, as required. Only open-source Python libraries; no internet needed at run time.

## 2. Data
| File | Content | Required columns |
|---|---|---|
| cells.csv | terrain/vegetation grid | row, col, elevation_m, veg_type, veg_density, fuel_moisture, road_dist_m |
| weather.csv | hourly weather (72 h) | timestamp, temp_c, humidity_pct, wind_speed, wind_unit, wind_dir_deg, rain_mm |
| historical_fires.csv | past ignition observations | date, row, col, terrain/fuel features, temp_c, humidity_pct, wind_speed_kmh, ignited |
| settlements.csv | villages | name, row, col, homes, population |
| hotspots.csv (optional) | NASA FIRMS detections | latitude, longitude, acq_date, ... |

**Synthetic data** (`data_gen/make_dataset.py`): Nilgiri-style hills (1800-2500 m), vegetation, roads, 72 h weather with a gentle wind shift at hour 10, 15,000 historical records (4.4 % fires), 8 villages. Deliberate defects: duplicates, -9999 sentinels, moisture in % instead of fraction, m/s vs km/h, impossible humidity (999), missing values, inconsistent text labels.

**Real data** (`data_gen/fetch_real_data.py`, run once with internet): Open-Meteo Elevation API (Copernicus 90 m DEM), Open-Meteo Historical Weather API (ERA5), OpenStreetMap Overpass (land cover, roads, buildings -> villages), optional NASA FIRMS. The 72 h scenario weather is the **most fire-dangerous 72 h window** (hot, dry, windy, no rain) of the fetched period. Output uses the same columns, so nothing else changes.

**Cleaning** (`ml_module/preprocess.py`): de-duplication, sentinel removal, unit harmonisation, impossible-value removal, spatial neighbour imputation (smoothed average for numbers, nearest neighbour for categories), circular interpolation of wind direction, hourly -> 10-minute resampling, feature engineering (slope, aspect, fuel factor, road mask). Every fix is counted in `artifacts/preprocess_report.json`.

## 3. Predictive model (`ml_module/train.py`)
Binary classifier of ignition. Features: elevation, slope, vegetation type, density, fuel moisture, distance to road, temperature, humidity, wind speed. Random Forest (300 trees, depth 12, balanced class weights) and XGBoost (if installed) are compared on a stratified 25 % hold-out (ROC-AUC, PR-AUC, Brier) plus 5-fold CV; the best is kept. Prediction for the whole map under the scenario's starting weather, lightly smoothed and min-max scaled gives the **risk heatmap**. When real FIRMS hotspots exist, the heatmap is validated against them (`roc_auc_risk_vs_real_hotspots`).

## 4. Fire physics (`sim_module/fire_model.py`)
Stochastic cellular automaton. Cell states: 0 unburned, 1 burning, 2 burnt, 3 extinguished. Each step every unburned cell ignites with probability `1 - prod(1 - p_n)` over its 8 burning neighbours, where
`p_n = 0.14 * fuel * dryness * exp(2.5*slope) * exp(0.045*wind_kmh*cos(theta)) / distance` x damping (rain 0.3, recently doused 0.05).
`dryness = clip(1 - m_eff/0.38) * (1 + 0.01*(T-25))`, `m_eff = moisture + 0.002*(50 - humidity)`. A cell burns for `3 + 8*fuel` steps. Optional **ember spotting** throws embers 2-4 cells downwind with probability growing with wind speed. `project()` is a mean-field forecast of P(cell ignites within N steps) used for planning and for the "Predicted spread" layer.

## 5. Firefighting units and strategies (`sim_module/agents.py`)
Constraints enforced for every strategy: slope-dependent movement budget, 6 drops per tank, 3-step refill at the station, 1-step cooldown, no teleporting. A drop extinguishes burning cells in a 3x3 patch and douses unburned ones for 3 h.
* **Baseline**: each unit goes to the nearest burning cell.
* **Optimised**: value map = burning cells weighted by ML risk + forecast ignition pressure; drop-patch score; separated candidates; Hungarian assignment minus travel penalty.
* **Fairness**: identical ignitions, weather and per-step random numbers (common random numbers) for all strategies.

## 6. Mission 2: The Wind Shift
At step 72 the SAME running model receives: real future weather rewritten (wind +180 deg, speed x1.7), one unit permanently failed, a secondary ignition in a far region. The **original** strategy keeps the old forecast/risk map. The **adaptive** strategy triggers on (wind direction mismatch > 45 deg, wind speed +30 %, unit failure, isolated new fire), re-runs the ML model with the new weather, re-projects spread under observed wind, labels separate fronts, guarantees a unit for the new fire and re-assigns remaining units. Both behave identically until the disruption. Integrity checks: `state_integrity_ok`, `no_teleport_ok`; replan time logged.

## 7. Dashboard numbers (`sim_module/analytics.py`)
Area burned = cells ever burning (ha). Rate of spread = growth of equivalent radius over the last hour (km/h). Containment = 100 x (1 - active fire / peak active fire). Homes threatened = homes in settlements within 500 m of active fire; homes lost = settlement cell burning/burnt. Evacuation routes open = settlements whose nearest road cell is not burning or adjacent to fire. Response time = distance from nearest working unit to nearest burning cell / unit speed.

## 8. Reproducibility
`python run_pipeline.py --data synthetic|real|auto --mc 20` reproduces all tables (fixed seeds). `python tests/test_fetch_mock.py` tests the real-data importer offline with mock API servers.

## 9. Assumptions and limitations
* Demo data is synthetic. In real mode terrain, weather, roads, buildings are real, but **fuel moisture is a proxy** and **historical ignition labels are simulated** (a few km2 hold too few real fires). Real FIRMS data is used for validation only.
* Cellular automaton approximates standard fire-behaviour models; no crown fire, no fuel-type-specific spread rates, no terrain-driven wind. Spotting is short range.
* Units travel in straight lines (no road network routing); single water refill station; one unit type.
* 'Homes' in real mode are OpenStreetMap building counts (includes sheds); 4 people per home is an assumption.
* The importer was verified against mock servers in the documented API formats; live API behaviour (rate limits, schema changes) may need small adjustments.

## 10. Data sources and attribution
Open-Meteo (Elevation API, Historical Weather API; CC BY 4.0; Copernicus DEM, ERA5), (c) OpenStreetMap contributors (ODbL), NASA FIRMS (VIIRS/MODIS active fire data).
