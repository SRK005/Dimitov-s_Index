"""Visual posture cues and a self-contained downloadable session report."""
import base64
from html import escape

import cv2
import numpy as np


def posture_cues(row):
    if not row:
        return []
    cues = []
    if row.get("trunk_angle", 0) > 25:
        cues.append(("Trunk lean", [11, 12, 23, 24], "Bring your torso closer to upright and adjust your chair or work surface."))
    if row.get("neck_angle", 180) < 145:
        cues.append(("Neck angle", [0, 7, 8, 11, 12], "Bring the task closer to eye level and relax your neck."))
    for side, shoulder, elbow, wrist in (("Left", 11, 13, 15), ("Right", 12, 14, 16)):
        if row.get(side.lower() + "_elbow_angle", 180) < 55:
            cues.append((side + " elbow", [shoulder, elbow, wrist], "Adjust the work height and allow a comfortable elbow bend."))
    return cues


def skeleton_image(pose, cues):
    canvas = np.full((480, 420, 3), (43, 33, 23), dtype=np.uint8)
    if not pose or not pose.get("world"):
        return canvas
    world = np.asarray(pose["world"], dtype=float)
    if world.ndim != 2 or len(world) < 29:
        return canvas
    points = [(int(210 + p[0] * 190), int(260 + p[1] * 190)) for p in world]
    marked = {i for _, indices, _ in cues for i in indices}
    edges = [(0, 7), (0, 8), (7, 11), (8, 12), (11, 12), (11, 13),
             (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
             (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]
    for a, b in edges:
        if min(world[a, 3], world[b, 3]) >= 0.4:
            color = (65, 65, 245) if a in marked or b in marked else (190, 190, 45)
            cv2.line(canvas, points[a], points[b], color, 5, cv2.LINE_AA)
    for i, point in enumerate(points):
        if world[i, 3] >= 0.4:
            cv2.circle(canvas, point, 5, (65, 65, 245) if i in marked else (230, 230, 230), -1)
    return canvas


def report_html(duration, risk, views):
    sections = []
    for name, pose, row, jpeg in views:
        cues = posture_cues(row)
        ok, encoded = cv2.imencode(".jpg", skeleton_image(pose, cues))
        images = []
        if jpeg:
            images.append(base64.b64encode(jpeg).decode("ascii"))
        if ok:
            images.append(base64.b64encode(encoded.tobytes()).decode("ascii"))
        pictures = "".join(f'<img style="max-width:320px;width:100%" src="data:image/jpeg;base64,{img}">' for img in images)
        notes = "".join(f"<li><b>{escape(label)}</b> {escape(advice)}</li>" for label, _, advice in cues)
        sections.append(f"<h2>{escape(name)}</h2>{pictures}<ul>{notes or '<li>No configured angle warning in the latest pose.</li>'}</ul>")
    return ("<!doctype html><html><meta charset=utf-8><title>Posture report</title>"
            "<body style='font:16px system-ui;max-width:850px;margin:32px auto'>"
            f"<h1>Posture correction report</h1><p>Working duration {duration}</p>"
            f"<p>Mean of available views' latest posture-risk scores {risk:.1f}%</p>"
            "<p>Red indicates joints associated with an angle warning. These heuristic cues do not measure muscle tension or diagnose fatigue. Images represent the latest available poses.</p>"
            + "".join(sections) + "</body></html>").encode("utf-8")
