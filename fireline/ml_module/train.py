"""MEMBER 1 - Predictive model: ignition probability -> 64x64 risk heatmap."""
import json
import joblib
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split, cross_val_score

FEATURES = ["elevation_m", "slope_deg", "veg_code", "veg_density", "fuel_moisture",
            "road_dist_m", "temp_c", "humidity_pct", "wind_speed_kmh"]


def train_model(hist, art_dir):
    X, y = hist[FEATURES], hist["ignited"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    models = {"RandomForest": RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=5, class_weight="balanced_subsample",
        n_jobs=-1, random_state=42)}
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=(ytr == 0).sum() / max((ytr == 1).sum(), 1), eval_metric="logloss",
            n_jobs=-1, random_state=42)
    except Exception:
        pass
    metrics, best, best_auc = {}, None, -1
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        auc = roc_auc_score(yte, p)
        metrics[name] = dict(roc_auc=round(auc, 4), pr_auc=round(average_precision_score(yte, p), 4),
                             brier=round(brier_score_loss(yte, p), 4),
                             cv_auc_5fold=round(cross_val_score(m, X, y, cv=5, scoring="roc_auc").mean(), 4))
        if auc > best_auc:
            best, best_auc, best_name = m, auc, name
    imp = dict(zip(FEATURES, [round(float(v), 4) for v in best.feature_importances_]))
    metrics["selected_model"] = best_name
    metrics["feature_importance"] = imp
    metrics["train_rows"], metrics["test_rows"] = len(Xtr), len(Xte)
    joblib.dump(best, art_dir / "risk_model.joblib")
    (art_dir / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    return best, metrics


def predict_risk(model, cmap, wx):
    """wx: dict(temp_c, humidity_pct, wind_speed_kmh). Returns 64x64 array in [0,1]."""
    shp = cmap["elevation"].shape
    cols = {"elevation_m": cmap["elevation"], "slope_deg": cmap["slope"], "veg_code": cmap["veg_type"],
            "veg_density": cmap["veg_density"], "fuel_moisture": cmap["moisture"],
            "road_dist_m": cmap["road_dist"], "temp_c": np.full(shp, wx["temp_c"]),
            "humidity_pct": np.full(shp, wx["humidity_pct"]),
            "wind_speed_kmh": np.full(shp, wx["wind_speed_kmh"])}
    import pandas as pd
    X = pd.DataFrame({k: v.ravel() for k, v in cols.items()})[FEATURES]
    p = model.predict_proba(X)[:, 1].reshape(shp)
    p = gaussian_filter(p, 1.0)
    p[cmap["fuel"] == 0] = 0
    return (p - p.min()) / (p.max() - p.min() + 1e-9)
