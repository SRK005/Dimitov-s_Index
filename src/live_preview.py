"""Local continuous MJPEG preview with background pose analysis."""
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pandas as pd

from src.live_stream import open_stream
from src.pose_features import FEATURE_COLUMNS, frame_features_and_overlay, looks_like_droidcam_test_pattern


class LivePreview:
    def __init__(self, source, landmarker, model, index_bundle=None):
        self.cap = open_stream(source)
        opened = self.cap.is_opened() if hasattr(self.cap, 'is_opened') else self.cap.isOpened()
        if not opened:
            self.cap.release()
            raise RuntimeError('Could not open camera. Check camera permissions and source.')
        self.landmarker = landmarker
        self.model = model
        self.index_bundle = index_bundle
        if self.index_bundle is not None:
            self.index_bundle["model"].n_jobs = 1
        self.condition = threading.Condition()
        self.jpeg = None
        self.sequence = 0
        self.metrics = {}
        self.pose = None
        self.risk_history = deque(maxlen=12000)
        self.error = None
        self.last_frame_time = None
        self.running = True
        preview = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != '/video':
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                sequence = -1
                try:
                    while preview.running:
                        with preview.condition:
                            preview.condition.wait_for(lambda: preview.sequence != sequence or not preview.running, timeout=2)
                            sequence = preview.sequence
                            jpeg = preview.jpeg
                        if jpeg and preview.running:
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.url = f'http://127.0.0.1:{self.server.server_port}/video'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        threading.Thread(target=self._capture, daemon=True).start()

    def _capture(self):
        previous = None
        static_since = None
        last_timestamp = 0
        index_samples = deque()
        index_estimate = None
        last_index_time = 0.0
        try:
            while self.running:
                ok, frame = self.cap.read()
                if not ok:
                    raise RuntimeError('Camera returned no frame.')
                if looks_like_droidcam_test_pattern(frame):
                    raise RuntimeError('DroidCam returned a test pattern.')
                now = time.monotonic()
                last_timestamp = max(int(now * 1000), last_timestamp + 1)
                overlay, row, pose = frame_features_and_overlay(frame, self.landmarker, last_timestamp, include_pose=True)
                metrics = {}
                if row is not None:
                    angles = np.array([row['trunk_angle'], row['neck_angle']])
                    speed = float(np.linalg.norm(angles - previous)) if previous is not None else 0.0
                    if previous is None or speed >= 0.8 or static_since is None:
                        static_since = now
                    row['movement_speed'] = speed
                    row['static_duration'] = now - static_since
                    risk = float(np.clip(self.model.predict(pd.DataFrame([row])[FEATURE_COLUMNS].fillna(0))[0], 0, 100))
                    metrics = dict(row, risk=risk)
                    if self.index_bundle is not None:
                        features = self.index_bundle["features"]
                        index_samples.append((now, [row.get(c, np.nan) for c in features]))
                        while index_samples and index_samples[0][0] < now - 2:
                            index_samples.popleft()
                        if len(index_samples) >= 3 and now - index_samples[0][0] >= 1.5 and now - last_index_time >= 1:
                            values = np.mean([sample[1] for sample in index_samples], axis=0)
                            if np.isfinite(values).all():
                                frame_input = pd.DataFrame([values], columns=features)
                                index_estimate = self.index_bundle["model"].predict(frame_input)[0]
                                last_index_time = now
                            else:
                                index_estimate = None
                        if index_estimate is not None:
                            metrics["dimitrov_relative_estimate"] = list(map(float, index_estimate))
                    previous = angles
                else:
                    previous = static_since = None
                    index_samples.clear()
                    index_estimate = None
                ok, encoded = cv2.imencode('.jpg', overlay)
                if ok:
                    with self.condition:
                        self.jpeg = encoded.tobytes()
                        self.last_frame_time = now
                        self.pose = pose
                        self.metrics = metrics
                        if metrics:
                            self.risk_history.append((now, metrics['risk']))
                        else:
                            self.risk_history.clear()
                        self.sequence += 1
                        self.condition.notify_all()
                time.sleep(0.03)
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.running = False
            self.cap.release()
            self.landmarker.close()
            with self.condition:
                self.condition.notify_all()

    def close(self):
        self.running = False
        with self.condition:
            self.condition.notify_all()
        self.server.shutdown()
        self.server.server_close()
