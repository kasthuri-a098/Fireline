"""One command to run everything headless:  python run_pipeline.py [--mc 20]"""
import argparse, json
import pandas as pd
from config import ART_DIR
from data_gen.make_dataset import main as gen_data
from ml_module.pipeline import run_ml
from sim_module.runner import compare, monte_carlo, compare_disruption, monte_carlo_disruption
from ml_module.pipeline import get_risk_fn

ap = argparse.ArgumentParser()
ap.add_argument("--mc", type=int, default=20, help="Monte-Carlo runs (different ignition + random seeds)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--regen-data", action="store_true")
ap.add_argument("--data", default="auto", choices=["auto", "synthetic", "real"], help="data source (auto = real if data/real exists)")
a = ap.parse_args()

if a.regen_data:
    gen_data()
cmap, risk, weather, report, metrics = run_ml(source=a.data)
res = compare(cmap, risk, weather, seed=a.seed)
tab = pd.DataFrame([r["metrics"] for r in res.values()]).set_index("strategy")
print("\n=== Single scenario (seed %d), identical initial conditions ===" % a.seed)
print(tab.to_string())
mc = monte_carlo(cmap, risk, weather, n=a.mc)
summ = mc.groupby("strategy")[["burned_area_ha", "containment_time_min", "water_drops", "travel_km"]].agg(["mean", "std"]).round(1)
print(f"\n=== Monte-Carlo over {a.mc} scenarios ===")
print(summ.to_string())
b, o = mc[mc.strategy == "baseline"], mc[mc.strategy == "optimized"]
imp = {k: round(100 * (1 - o[k].mean() / b[k].mean()), 1) for k in ["burned_area_ha", "containment_time_min", "travel_km"]}
print("\nOptimised vs Baseline improvement (%):", imp)
mc.to_csv(ART_DIR / "monte_carlo_results.csv", index=False)
tab.to_csv(ART_DIR / "single_run_metrics.csv")
(ART_DIR / "improvement.json").write_text(json.dumps(imp, indent=2))

# ============================ 12th-HOUR MISSION: THE WIND SHIFT ============================
risk_fn = get_risk_fn(cmap)
dres = compare_disruption(cmap, risk, weather, risk_fn, seed=a.seed)
cols = ["burned_before_disruption_ha", "additional_burned_ha", "containment_after_disruption_min",
        "drops_after_disruption", "travel_after_disruption_km", "max_simultaneous_fronts",
        "unit_utilisation_pct", "replan_events", "replan_time_ms", "state_integrity_ok", "no_teleport_ok"]
dtab = pd.DataFrame([r["metrics"] for r in dres.values()]).set_index("strategy")[cols]
print("\n=== 12th-HOUR: Wind reversal + speed x1.7 + unit failure + secondary ignition at hour 12 (seed %d) ===" % a.seed)
print(dtab.T.to_string())
print("Replan log (adaptive):", dres["adaptive"]["replan_log"])
dmc = monte_carlo_disruption(cmap, risk, weather, risk_fn, n=a.mc)
g = dmc.groupby("strategy")[["additional_burned_ha", "containment_after_disruption_min", "drops_after_disruption", "replan_time_ms"]].mean().round(1)
print(f"\n=== 12th-HOUR Monte-Carlo over {a.mc} scenarios (mean) ===")
print(g.to_string())
o, ad = dmc[dmc.strategy == "original"], dmc[dmc.strategy == "adaptive"]
imp2 = {k: round(100 * (1 - ad[k].mean() / o[k].mean()), 1) for k in ["additional_burned_ha", "containment_after_disruption_min"]}
print("Adaptive vs Original improvement (%):", imp2)
dmc.to_csv(ART_DIR / "monte_carlo_wind_shift.csv", index=False)
dtab.to_csv(ART_DIR / "wind_shift_single_run.csv")
(ART_DIR / "improvement_wind_shift.json").write_text(json.dumps(imp2, indent=2))
