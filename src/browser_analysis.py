"""Process sampled browser webcam frames in a per-session analyzer."""
import base64
from collections import deque
import time

import cv2
import numpy as np
import pandas as pd

from src.pose_features import FEATURE_COLUMNS, frame_features_and_overlay


class BrowserAnalyzer:
    def __init__(self, landmarker, model, index_bundle):
        self.landmarker = landmarker
        self.model = model
        self.index_bundle = index_bundle
        self.last_timestamp = 0
        self.previous = None
        self.static_since = None
        self.samples = deque()
        self.history = deque(maxlen=12000)
        self.metrics = {}
        self.pose = None
        self.jpeg = None

    def process(self, image):
        payload = base64.b64decode(image.split(",", 1)[1], validate=True)
        frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid webcam frame.")
        now = time.monotonic()
        self.last_timestamp = max(int(now * 1000), self.last_timestamp + 1)
        overlay, row, self.pose = frame_features_and_overlay(frame, self.landmarker, self.last_timestamp, include_pose=True)
        ok, encoded = cv2.imencode(".jpg", overlay)
        self.jpeg = encoded.tobytes() if ok else None
        if row is None:
            self.previous = self.static_since = None
            self.samples.clear()
            self.history.clear()
            self.metrics = {}
            return
        angles = np.array([row["trunk_angle"], row["neck_angle"]])
        speed = float(np.linalg.norm(angles - self.previous)) if self.previous is not None else 0.0
        if self.static_since is None or speed >= 0.8:
            self.static_since = now
        row["movement_speed"] = speed
        row["static_duration"] = now - self.static_since
        risk = float(np.clip(self.model.predict(pd.DataFrame([row])[FEATURE_COLUMNS].fillna(0))[0], 0, 100))
        self.metrics = dict(row, risk=risk)
        self.history.append((now, risk))
        self.previous = angles
        if self.index_bundle is not None:
            features = self.index_bundle["features"]
            self.samples.append((now, [row.get(c, np.nan) for c in features]))
            while self.samples and self.samples[0][0] < now - 2.5:
                self.samples.popleft()
            if len(self.samples) >= 2 and now - self.samples[0][0] >= 1.5:
                values = np.mean([sample[1] for sample in self.samples], axis=0)
                if np.isfinite(values).all():
                    prediction = self.index_bundle["model"].predict(pd.DataFrame([values], columns=features))[0]
                    self.metrics["dimitrov_relative_estimate"] = list(map(float, prediction))

    def close(self):
        self.landmarker.close()
