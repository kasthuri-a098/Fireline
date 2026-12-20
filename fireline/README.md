# 🔥 THE FIRELINE: Autonomous Wildfire Simulation & Containment Intelligence
Ooty Hacks 2026 · Mission 01 + 12th-Hour Mission "The Wind Shift". 100 % offline at run time, software only.

## Run (4 commands)
```bash
python -m venv venv && venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
cd fireline            # only if your terminal is in the parent folder
streamlit run ui_module/app.py                        # opens http://localhost:8501
```
First start trains the AI model (about 20 s). Terminal-only report: `python run_pipeline.py --mc 20`.

## Dashboard pages (left menu)
| Page | What it shows |
|---|---|
| 🔥 Fire Simulation | Satellite-style map, live stats (area burned, rate of spread, containment, homes at risk, evacuation routes, response time), plain-English narration, Play/Pause/Reset, strategy switch, risk and predicted-spread layers, manual ignition lat/lon, ember spotting |
| ⚡ Wind Shift (12th hour) | Original vs Adaptive plan under wind reversal + unit failure + new fire, revised risk and spread forecasts, replan log, Monte-Carlo |
| ⚖️ Compare Strategies | Any two strategies side by side, KPI deltas, curves, Monte-Carlo |
| 🗺️ Risk & Terrain | AI risk heatmap, inspect any lat/lon, top-5 risk spots, risk drivers, real NASA hotspots (if loaded) |
| 📊 Data & Model | Data source, cleaning report, model quality, weather, rebuild with real data |
| ❓ How to read this | Plain-language guide and glossary |

## Real-world data (optional, one command with internet)
```bash
python data_gen/fetch_real_data.py                         # real elevation + weather + OpenStreetMap roads/land cover/buildings for Ooty
python data_gen/fetch_real_data.py --firms-csv my.csv      # + real NASA FIRMS hotspots (download CSV from firms.modaps.eosdis.nasa.gov/download)
python data_gen/fetch_real_data.py --firms-key YOUR_KEY    # or fetch hotspots with a free MAP_KEY
python run_pipeline.py --data real                         # or pick "real" in the dashboard > Data & Model
```
It writes `data/real/` with the same column names as the synthetic data; `auto` mode then uses it automatically.
See `docs/TECHNICAL_DOCUMENTATION.md` for exactly what is real and what is simulated.

## Architecture / ownership
| Module | Owner | Input | Processing | Output |
|---|---|---|---|---|
| `ml_module/` | Member 1 | cells.csv, weather.csv, historical_fires.csv | cleaning, feature engineering, Random Forest / XGBoost | `clean_map.npz` (64x64 layers) + `risk_heatmap.npy` (0..1) + cleaned weather |
| `sim_module/` | Member 2 | clean map + risk + weather | stochastic physics fire spread, unit mechanics, Baseline vs Optimised agents | state grids, unit (x,y), metrics |
| `ui_module/` | Member 3 | sim history + metrics | Streamlit/Plotly dashboard | interactive app, KPI charts |
`config.py` is the shared contract (grid size, units, vegetation codes, unit parameters).

## Using the organisers' real dataset
Edit ONLY `ml_module/preprocess.py`: map their column names to `row, col, elevation_m, veg_type, veg_density,
fuel_moisture, road_dist_m` (cells), `timestamp, temp_c, humidity_pct, wind_speed, wind_unit, wind_dir_deg, rain_mm`
(weather) and the historical-fire columns listed in `ml_module/train.py::FEATURES`. If they give extra columns
(e.g. NDVI, aspect), add them to FEATURES and `predict_risk`. Keep the output contract (64x64 arrays) unchanged.

## Method summary
* Preprocessing: de-duplication, sentinel (-9999) removal, % vs fraction fix, m/s -> km/h, impossible-value removal,
  spatial neighbour imputation, circular interpolation of wind direction, 1h -> 10min resampling.
* ML: ignition probability from terrain+fuel+weather; RF (and XGBoost if installed) compared on ROC-AUC/PR-AUC/CV.
* Physics: per-neighbour ignition probability = base x fuel x dryness x exp(2.5·slope) x exp(0.045·wind·cosθ);
  rain / doused cells damp spread; burn duration depends on fuel; wind shifts during the run.
* Agents: speed (slope-dependent), tank capacity, refill time at station, cooldown between drops.
  - Baseline: each unit goes to nearest burning cell.
  - Optimised: value map (burning cells x ML risk + forecast ignition pressure now & +30 min), 3x3 drop-patch scoring,
    separated candidate points, Hungarian assignment with travel penalty.
* Fair evaluation: identical ignition points, weather and per-step random numbers (common random numbers) for all strategies.

## Limitations (mention in the pitch!)
Cellular-automaton approximation of Rothermel (not full PDE); synthetic data; one-step ignition forecast for
dispatch; no spotting (embers jumping); unit routing ignores roads.


---
# 12th-HOUR MISSION: THE WIND SHIFT (integrated)
Run: `streamlit run ui_module/app.py` -> tab **"⚡ 12th Hour: Wind Shift"**  (or `python run_pipeline.py` for the printed report).

## How each requirement is met
| Requirement | Where / how |
|---|---|
| Dynamic simulation adaptation, **no restart** | `sim_module/runner.py` injects the disruption at step 72 (hour 12) into the SAME `FireModel` object. `fire_model.apply_weather_disruption()` rewrites only the future weather; fire state, burn timers, unit water/positions are untouched. |
| Predictive reassessment | `agents.ProjectionStrategy` re-runs the ML model with the new weather (`ml_module.pipeline.get_risk_fn`) and re-projects fire spread with `FireModel.project()` (mean-field forecast of P(ignite within N steps) under the new wind). |
| Autonomous resource reallocation | Hungarian assignment over the REMAINING units. Movement/capacity/cooldown are enforced inside `update_unit`, so no teleporting or rule bypass. |
| Multi-fire management | Fire is segmented into fronts (connected components); every new isolated ignition becomes a *priority front* that is guaranteed a unit. |
| Dynamic strategy optimisation | Triggers: wind direction mismatch (>45°), wind speed +30 %, unit failure, secondary ignition. Replans only on change, and logs time taken (`replan_ms`). |
| Real-time visualisation | Wind compass arrow, red X failed unit, "NEW FIRE" marker, banner, revised risk / spread-forecast heatmaps, replan log, play button. |
| Performance comparison | `original` (frozen forecast + old risk map) vs `adaptive` under identical ignitions, weather, disruption and random numbers. Before the disruption both behave identically, so they start the disruption from the SAME state. |

## Operational constraints -> proof
* Burned area never restored & state continuous -> `state_integrity_ok` metric.
* Failed unit never reused -> `Unit.failed` blocks all actions; it is excluded from assignment.
* No extra resources -> unit count fixed; water already used stays used (`water_drops` accumulates).
* No teleporting -> `no_teleport_ok` metric (max cells moved per step <= unit speed).

## Metrics reported (match the judges' table)
additional_burned_ha (containment effectiveness) · replan_time_ms (replanning efficiency) · unit_utilisation_pct and drops_after_disruption
(resource efficiency) · max_simultaneous_fronts (coordination) · state_integrity_ok (resilience) · containment_after_disruption_min.

## Honest notes for the pitch
* The adaptive gain is about 10-30 % on average and varies by seed (some seeds show almost none because the fire is already small); see the Monte-Carlo box plot.
* The "known" forecast wind shift in the dataset (hour 10) is part of the forecast, so it is NOT treated as a surprise; the hour-12 reversal is.
* The ML model uses wind SPEED but not direction; direction is handled by the physics projection.
* When the organisers hand over data, nothing in this mission needs changing except the data loaders.
