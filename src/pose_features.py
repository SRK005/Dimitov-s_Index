from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


FEATURE_COLUMNS = [
    "neck_angle", "trunk_angle", "left_shoulder_angle", "right_shoulder_angle",
    "left_elbow_angle", "right_elbow_angle", "left_hip_angle", "right_hip_angle",
    "left_knee_angle", "right_knee_angle", "movement_speed", "static_duration",
    "pose_confidence",
]


def _angle(a, b, c) -> float:
    a, b, c = np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(c, dtype=float)
    ba, bc = a - b, c - b
    den = np.linalg.norm(ba) * np.linalg.norm(bc)
    if den < 1e-8:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / den, -1, 1))))


def _point(lm, idx):
    return np.array([lm[idx].x, lm[idx].y, lm[idx].z], dtype=float)


def _frame_features(lm, visibility) -> Dict[str, float]:
    # MediaPipe Pose landmark indices.
    nose, ls, rs = _point(lm, 0), _point(lm, 11), _point(lm, 12)
    le, re, lw, rw = _point(lm, 13), _point(lm, 14), _point(lm, 15), _point(lm, 16)
    lh, rh, lk, rk = _point(lm, 23), _point(lm, 24), _point(lm, 25), _point(lm, 26)
    la, ra = _point(lm, 27), _point(lm, 28)
    shoulder_mid, hip_mid = (ls + rs) / 2, (lh + rh) / 2
    neck_angle = _angle(nose, shoulder_mid, hip_mid)
    trunk_angle = float(np.degrees(np.arctan2(abs(shoulder_mid[0] - hip_mid[0]), abs(shoulder_mid[1] - hip_mid[1]) + 1e-8)))
    return {
        "neck_angle": neck_angle,
        "trunk_angle": trunk_angle,
        "left_shoulder_angle": _angle(ls, le, lw),
        "right_shoulder_angle": _angle(rs, re, rw),
        "left_elbow_angle": _angle(ls, le, lw),
        "right_elbow_angle": _angle(rs, re, rw),
        "left_hip_angle": _angle(ls, lh, lk),
        "right_hip_angle": _angle(rs, rh, rk),
        "left_knee_angle": _angle(lh, lk, la),
        "right_knee_angle": _angle(rh, rk, ra),
        "pose_confidence": float(np.mean(visibility)),
    }


def extract_video_features(video_path: str | Path, sample_fps: float = 5.0, model_path: str | Path = "models/pose_landmarker_full.task") -> pd.DataFrame:
    """Extract a compact, timestamped feature table from one video."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / sample_fps))
    rows: List[Dict[str, float]] = []
    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    with vision.PoseLandmarker.create_from_options(options) as pose:
        i = 0
        prev = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step:
                i += 1
                continue
            ts = i / fps
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = pose.detect_for_video(image, int(ts * 1000))
            if result.pose_landmarks:
                lm = result.pose_landmarks[0]
                visibility = [getattr(x, "visibility", 1.0) for x in lm]
                row = _frame_features(lm, visibility)
                pts = np.array([[x.x, x.y, x.z] for x in lm])
                speed = float(np.linalg.norm(pts - prev)) if prev is not None else 0.0
                prev = pts
                row["movement_speed"] = speed * sample_fps
            else:
                row = {c: np.nan for c in FEATURE_COLUMNS}
                row["movement_speed"] = np.nan
            row["timestamp"] = ts
            rows.append(row)
            i += 1
    cap.release()
    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError(f"No pose frames detected in {video_path}")
    base_columns = [c for c in FEATURE_COLUMNS if c != "static_duration"]
    out[base_columns] = out[base_columns].interpolate().bfill().ffill()
    static = (out["movement_speed"].rolling(5, min_periods=1).mean() < 0.035)
    groups = static.ne(static.shift()).cumsum()
    out["static_duration"] = static.groupby(groups).cumcount().add(1).where(static, 0) / sample_fps
    out["source_video"] = str(video_path)
    return out


def fuse_views(view_a: pd.DataFrame, view_b: pd.DataFrame) -> pd.DataFrame:
    a = view_a.sort_values("timestamp").copy()
    b = view_b.sort_values("timestamp").copy()
    merged = pd.merge_asof(a, b, on="timestamp", direction="nearest", suffixes=("_60", "_90"))
    for c in FEATURE_COLUMNS:
        cols = [f"{c}_60", f"{c}_90"]
        merged[c] = merged[cols].mean(axis=1)
        merged[f"{c}_60"] = merged[cols[0]]
        merged[f"{c}_90"] = merged[cols[1]]
    return merged


def frame_features_and_overlay(frame, landmarker, timestamp_ms: int, include_pose=False):
    """Run one live frame through the pose model and return an overlay plus features."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, timestamp_ms)
    output = frame.copy()
    if not result.pose_landmarks:
        return (output, None, None) if include_pose else (output, None)
    lm = result.pose_landmarks[0]
    visibility = [getattr(x, "visibility", 1.0) for x in lm]
    row = _frame_features(lm, visibility)
    points = [(int(x.x * frame.shape[1]), int(x.y * frame.shape[0])) for x in lm]
    connections = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
                   (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
                   (24, 26), (26, 28)]
    for a, b in connections:
        cv2.line(output, points[a], points[b], (20, 184, 166), 3, cv2.LINE_AA)
    for p in points:
        cv2.circle(output, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
    if include_pose:
        world = result.pose_world_landmarks[0] if result.pose_world_landmarks else []
        pose = {
            "image": [[float(p.x), float(p.y), float(v)] for p, v in zip(lm, visibility)],
            "world": [[float(p.x), float(p.y), float(p.z), float(v)]
                      for p, v in zip(world, visibility)],
        }
        return output, row, pose
    return output, row


def looks_like_droidcam_test_pattern(frame) -> bool:
    """Detect the repeated horizontal green/black pattern returned by a failed stream."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    row_mean = gray.mean(axis=1)
    stripe_score = float(np.abs(np.diff(row_mean)).mean())
    row_variation = float(row_mean.std())
    return stripe_score > 5.0 and row_variation < 15.0


def heuristic_risk(df: pd.DataFrame) -> pd.Series:
    """Transparent baseline target used until synchronized EMG labels are aligned."""
    awkward = (
        (df["trunk_angle"] > 25).astype(float) * 0.35
        + ((df["neck_angle"] < 145) | (df["neck_angle"] > 190)).astype(float) * 0.15
        + ((df["left_elbow_angle"] < 55) | (df["right_elbow_angle"] < 55)).astype(float) * 0.15
    )
    exposure = np.clip(df["static_duration"] / 60.0, 0, 1) * 0.35
    return np.clip((awkward + exposure) * 100, 0, 100)
