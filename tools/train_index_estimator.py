"""Train an experimental camera-only FI5 estimator using assumed end alignment.

The supplied files do not establish synchronization. Results are exploratory.
"""
from pathlib import Path
import json

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from src.pose_features import FEATURE_COLUMNS, extract_video_features

ROOT = Path(__file__).resolve().parents[1]
CAMERA_FEATURES = [c for c in FEATURE_COLUMNS if c not in ("movement_speed", "static_duration")]
TARGETS = ["emg1_relative", "emg3_relative"]


def main():
    indices = pd.read_csv(ROOT / "outputs/emg_dimitrov_indices.csv")
    end = float(indices.elapsed_seconds.iloc[-1] + 2)
    rows = []
    for name in ("video_1_60.mp4", "video_2_90.mp4"):
        path = ROOT / name
        cap = cv2.VideoCapture(str(path))
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
        cap.release()
        features = extract_video_features(path, model_path=ROOT / "models/pose_landmarker_full.task")
        # Assume the final retained EMG window ends at the end of each video.
        features["emg_elapsed"] = features.timestamp - duration + end
        for idx, target in indices.iterrows():
            part = features[(features.emg_elapsed >= target.elapsed_seconds) &
                            (features.emg_elapsed < target.elapsed_seconds + 2)]
            if len(part) < 3:
                continue
            row = part[CAMERA_FEATURES].mean().to_dict()
            row.update({c: float(target[c]) for c in TARGETS})
            row.update(window=int(idx), view=name)
            rows.append(row)
    data = pd.DataFrame(rows).dropna()
    windows = sorted(data.window.unique())
    if len(windows) < 12:
        raise RuntimeError("Too few overlapping windows for exploratory training")
    cutoff = windows[int(len(windows) * 0.75)]
    train, holdout = data[data.window < cutoff], data[data.window >= cutoff]
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1)
    model.fit(train[CAMERA_FEATURES], train[TARGETS])
    error = mean_absolute_error(holdout[TARGETS], model.predict(holdout[CAMERA_FEATURES]), multioutput="raw_values")
    manifest = {
        "status": "experimental",
        "alignment": "Assumed end of each video aligns with end of last retained EMG window; unverified.",
        "validation": "Chronological holdout within the same recording, grouped by EMG window across views.",
        "limitations": "One session, unknown synchronization and subject correspondence. Not a measured FI5 or validated fatigue predictor.",
        "train_rows": len(train), "holdout_rows": len(holdout),
        "holdout_mae_relative": dict(zip(TARGETS, map(float, error))),
        "features": CAMERA_FEATURES, "targets": TARGETS,
    }
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": CAMERA_FEATURES, "targets": TARGETS},
                ROOT / "models/dimitrov_camera_estimator.joblib")
    (ROOT / "outputs/dimitrov_camera_manifest.json").write_text(json.dumps(manifest, indent=2))
    data.to_csv(ROOT / "outputs/dimitrov_camera_training.csv", index=False)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
