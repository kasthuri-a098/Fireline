"""MEMBER 1 entry point.  run_ml() -> (clean_map dict, risk heatmap 64x64, weather DataFrame, reports)

Data source:  synthetic (data/)  or  real (data/real/, built by data_gen/fetch_real_data.py).
The cleaning code is identical for both: real data simply uses the same column names."""
import json
import shutil
import numpy as np
import pandas as pd
from config import DATA_DIR, ART_DIR, MAP_CENTER, resolve_data_dir
from ml_module.preprocess import clean_cells, clean_weather, clean_history
from ml_module.train import train_model, predict_risk


def _pick(data_dir, name):
    """File from the chosen folder, else fall back to the synthetic folder."""
    return data_dir / name if (data_dir / name).exists() else DATA_DIR / name


def run_ml(verbose=True, source=None):
    ART_DIR.mkdir(exist_ok=True)
    if not (DATA_DIR / "cells.csv").exists():
        from data_gen.make_dataset import main as gen
        gen()
    data_dir, src = resolve_data_dir(source)
    report = {"data_source": src}
    cmap = clean_cells(pd.read_csv(data_dir / "cells.csv"), report)
    weather = clean_weather(pd.read_csv(data_dir / "weather.csv"), report)
    hist = clean_history(pd.read_csv(_pick(data_dir, "historical_fires.csv")), report)
    model, metrics = train_model(hist, ART_DIR)
    first6h = weather.iloc[:36]
    wx0 = dict(temp_c=first6h.temp_c.mean(), humidity_pct=first6h.humidity_pct.mean(),
               wind_speed_kmh=first6h.wind_speed_kmh.mean())
    risk = predict_risk(model, cmap, wx0)
    # hand-off contract to sim_module: 64x64 clean map + 64x64 risk heatmap in [0,1]
    np.savez_compressed(ART_DIR / "clean_map.npz", **cmap)
    np.save(ART_DIR / "risk_heatmap.npy", risk)
    weather.to_csv(ART_DIR / "weather_clean.csv", index=False)
    # settlements (homes / people) + optional real hotspots + metadata for the dashboard
    sett = pd.read_csv(_pick(data_dir, "settlements.csv"))
    sett.to_csv(ART_DIR / "settlements.csv", index=False)
    meta = {"source": src, "center": list(MAP_CENTER), "attribution": []}
    mfile = data_dir / "meta.json"
    if mfile.exists():
        meta.update(json.loads(mfile.read_text()))
    meta["source"] = src
    hs = data_dir / "hotspots.csv"
    if hs.exists():
        shutil.copy(hs, ART_DIR / "hotspots.csv")
        metrics["firms_validation"] = validate_with_hotspots(pd.read_csv(hs), risk, meta["center"])
    elif (ART_DIR / "hotspots.csv").exists():
        (ART_DIR / "hotspots.csv").unlink()
    (ART_DIR / "data_meta.json").write_text(json.dumps(meta, indent=2))
    (ART_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    (ART_DIR / "preprocess_report.json").write_text(json.dumps(report, indent=2))
    if verbose:
        print(f"[ml] data source: {src} | best model: {metrics['selected_model']}  "
              f"AUC={metrics[metrics['selected_model']]['roc_auc']}  risk map {risk.shape} in [{risk.min():.1f},{risk.max():.1f}]")
    return cmap, risk, weather, report, metrics


def validate_with_hotspots(hs, risk, center):
    """Do real satellite fire detections fall in cells our model rated high-risk?"""
    from geo import latlon_to_cell
    from sklearn.metrics import roc_auc_score
    mask = np.zeros(risk.shape, bool)
    s, w, n, e = __import__("geo").bbox(tuple(center))
    inside = hs[(hs.latitude.between(s, n)) & (hs.longitude.between(w, e))]
    for lat, lon in zip(inside.latitude, inside.longitude):
        mask[latlon_to_cell(lat, lon, tuple(center))] = True
    out = {"regional_detections": int(len(hs)), "detections_in_study_area": int(len(inside)),
           "cells_with_detection": int(mask.sum())}
    if mask.sum() >= 3:
        out["roc_auc_risk_vs_real_hotspots"] = round(float(roc_auc_score(mask.ravel(), risk.ravel())), 3)
    else:
        out["note"] = "fewer than 3 hotspot cells inside the 6.4 km study area: not enough for a validation score"
    return out


def load_ml():
    """Load previously saved outputs (used by the UI)."""
    if not (ART_DIR / "clean_map.npz").exists():
        return run_ml(verbose=False)
    cmap = dict(np.load(ART_DIR / "clean_map.npz"))
    if "road" not in cmap:                                  # artifacts from an older version
        return run_ml(verbose=False)
    risk = np.load(ART_DIR / "risk_heatmap.npy")
    weather = pd.read_csv(ART_DIR / "weather_clean.csv", parse_dates=["timestamp"])
    report = json.loads((ART_DIR / "preprocess_report.json").read_text())
    metrics = json.loads((ART_DIR / "model_metrics.json").read_text())
    return cmap, risk, weather, report, metrics


def load_extras():
    """Settlements table, metadata and (optional) real hotspots for the dashboard."""
    if not (ART_DIR / "settlements.csv").exists():
        run_ml(verbose=False)
    sett = pd.read_csv(ART_DIR / "settlements.csv")
    meta = json.loads((ART_DIR / "data_meta.json").read_text())
    hs = pd.read_csv(ART_DIR / "hotspots.csv") if (ART_DIR / "hotspots.csv").exists() else None
    return sett, meta, hs


def get_risk_fn(cmap):
    """Returns f(weather_dict) -> fresh 64x64 risk map. Used for PREDICTIVE REASSESSMENT
    when the weather changes mid-simulation (12th-hour mission).
    If the saved model was made with a different scikit-learn version (or is unreadable),
    it is automatically retrained on this machine."""
    import warnings
    import joblib
    path = ART_DIR / "risk_model.joblib"
    model = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")          # version-mismatch warning -> treat as failure
            model = joblib.load(path)
    except Exception:
        model = None
    if model is None:
        print("[ml] saved model not compatible with installed scikit-learn -> retraining...")
        run_ml(verbose=False)                       # retrain + re-save with the local version
        model = joblib.load(path)
    return lambda wx: predict_risk(model, cmap, wx)
