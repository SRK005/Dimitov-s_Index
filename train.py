from __future__ import annotations

import json
from pathlib import Path
import glob
import pandas as pd
import numpy as np
from joblib import dump
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from src.pose_features import extract_video_features, fuse_views, FEATURE_COLUMNS, heuristic_risk

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
OUT.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)


def public_dataset_summary() -> dict:
    files = glob.glob(str(ROOT / "data/public/andydata/labels/**/*.csv"), recursive=True)
    counts = {}
    for f in files:
        d = pd.read_csv(f, usecols=["general_posture_Annotator1"])
        for value, n in d.iloc[:, 0].value_counts().items():
            counts[str(value)] = counts.get(str(value), 0) + int(n)
    return {"files": len(files), "posture_counts": counts, "source": "AndyData-lab-onePerson labels_csv"}


def main():
    v1 = extract_video_features(ROOT / "video_1_60.mp4")
    v2 = extract_video_features(ROOT / "video_2_90.mp4")
    features = fuse_views(v1, v2)
    features["risk_target"] = heuristic_risk(features)
    features.to_csv(OUT / "extracted_features.csv", index=False)

    X = features[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = features["risk_target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=250, min_samples_leaf=4, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = np.clip(model.predict(X_test), 0, 100)
    metrics = {"MAE": float(mean_absolute_error(y_test, pred)), "R2": float(r2_score(y_test, pred)),
               "train_rows": len(X_train), "test_rows": len(X_test), "feature_columns": FEATURE_COLUMNS}
    dump({"model": model, "features": FEATURE_COLUMNS, "metrics": metrics}, MODEL_DIR / "fatigue_risk_model.joblib")
    features["predicted_risk"] = np.clip(model.predict(X), 0, 100)
    features.to_csv(OUT / "predictions.csv", index=False)
    manifest = {"model_type": "RandomForestRegressor", "label_type": "proxy posture-exposure risk",
                "public_dataset": public_dataset_summary(), "emg_status": "reserved for synchronized calibration",
                "video_inputs": ["video_1_60.mp4", "video_2_90.mp4"], "metrics": metrics}
    (OUT / "training_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
