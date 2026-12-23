from __future__ import annotations

from pathlib import Path
import json
import time
import cv2
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from src.pose_features import extract_video_features, FEATURE_COLUMNS, frame_features_and_overlay, heuristic_risk, looks_like_droidcam_test_pattern
from src.live_stream import open_stream
from src.live_preview import LivePreview
from src.browser_analysis import BrowserAnalyzer

ROOT = Path(__file__).resolve().parent
browser_camera = components.declare_component("browser_camera", path=str(ROOT / "src/browser_camera"))
st.set_page_config(page_title="FatigueScope", page_icon="◉", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.block-container { padding-top: 1.5rem; max-width: 1500px; }
.hero { padding: 1.4rem 1.6rem; border-radius: 22px; background: linear-gradient(120deg,#11233f 0%,#1d4e89 56%,#20b2aa 100%); color: white; margin-bottom: 1.1rem; }
.hero h1 { margin:0; font-size:2.2rem; letter-spacing:-.04em; }
.hero p { margin:.35rem 0 0; color:#dbeafe; }
.metric-card { background:#f8fafc; border:1px solid #e2e8f0; border-radius:16px; padding:1rem 1.1rem; }
.small { color:#64748b; font-size:.82rem; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>FatigueScope</h1><p>Two-camera posture intelligence for live fatigue-risk monitoring</p></div>', unsafe_allow_html=True)

model_path = ROOT / "models/fatigue_risk_model.joblib"
pred_path = ROOT / "outputs/predictions.csv"
manifest_path = ROOT / "outputs/training_manifest.json"
if not model_path.exists() or not pred_path.exists():
    st.error("Train the baseline first: `.venv/bin/python train.py`")
    st.stop()

bundle = joblib.load(model_path)
index_model_path = ROOT / "models/dimitrov_camera_estimator.joblib"
index_bundle = joblib.load(index_model_path) if index_model_path.exists() else None
bundle["model"].n_jobs = 1
if index_bundle is not None:
    index_bundle["model"].n_jobs = 1
pred = pd.read_csv(pred_path)
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

with st.sidebar:
    st.markdown("### Control panel")
    source = st.selectbox("View", ["Trained session", "Live camera", "Video and EMG analysis"], index=1)
    window = st.slider("Trend window (seconds)", 10, 120, 60)
    threshold = st.slider("Alert threshold", 0, 100, 70)
    st.divider()
    st.markdown("### Model health")
    st.write(f"Rows: {manifest.get('metrics', {}).get('train_rows', '—'):,}")
    st.write(f"Test MAE: {manifest.get('metrics', {}).get('MAE', 0):.2f}")
    st.caption("Camera-only deployment. EMG is used for offline calibration only.")


def live_landmarker():
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(ROOT / "models/pose_landmarker_full.task")),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _request_live_start():
    """Record the start action before the fragment reruns."""
    st.session_state["live_start_requested"] = True


def _request_live_stop():
    """Record the stop action before the fragment reruns."""
    st.session_state["live_stop_requested"] = True


def render_live_camera():
    st.subheader("Live camera input")
    input_type = st.radio("Camera input", ["Webcam", "DroidCam URL"], horizontal=True, index=0)
    if input_type == "Webcam":
        old = st.session_state.pop("live_preview", None)
        if old is not None:
            old.close()
            st.session_state["live_running"] = False
        render_browser_camera()
        return
    close_browser_analyzer()
    st.info("DroidCam URL must be reachable from the app server. Private Wi-Fi addresses generally work only with a locally running app.")
    url = st.text_input("DroidCam stream URL", value=st.session_state.get("droidcam_url", "http://192.168.1.100:4747/video"), help="Example: http://192.168.1.40:4747/video")
    st.session_state["droidcam_url"] = url
    source_value = url.strip()
    a, b, c = st.columns([1, 1, 2])
    a.button(
        "Start live analysis",
        type="primary",
        use_container_width=True,
        key="start_live_button",
        on_click=_request_live_start,
    )
    b.button("Stop", use_container_width=True, key="stop_live_button", on_click=_request_live_stop)
    start = st.session_state.pop("live_start_requested", False)
    stop = st.session_state.pop("live_stop_requested", False)
    if start:
        old = st.session_state.pop("live_preview", None)
        if old is not None:
            old.close()
        try:
            preview = LivePreview(source_value, live_landmarker(), bundle["model"], index_bundle)
        except Exception as exc:
            st.session_state["live_running"] = False
            st.error(f"Could not start camera: {exc}")
            return
        st.session_state["live_preview"] = preview
        st.session_state["live_running"] = True
        st.session_state["live_history"] = []
        st.session_state["live_clock"] = 0
    if stop:
        preview = st.session_state.pop("live_preview", None)
        if preview is not None:
            preview.close()
        st.session_state["live_running"] = False
    if "live_history" not in st.session_state:
        st.session_state["live_history"] = []
    if not st.session_state.get("live_running"):
        st.markdown("### Setup checklist")
        st.markdown("1. Install and open DroidCam on Android.\n2. Select Wi-Fi mode and note the phone IP and port.\n3. Test `http://PHONE_IP:PORT/video` from the app server's network.\n4. Paste that URL above and press **Start live analysis**.")
        st.caption("For two angles, use two camera inputs and fuse the streams in the next iteration. One live source is active in this version.")
        return
    preview = st.session_state.get("live_preview")
    if preview is None:
        st.session_state["live_running"] = False
        st.rerun()
    st.html(f'<img src="{preview.url}" alt="Live camera preview" style="display:block;width:100%;max-width:960px;border-radius:12px;">')
    render_live_status()


def close_browser_analyzer():
    analyzer = st.session_state.pop("browser_analyzer", None)
    if analyzer is not None:
        analyzer.close()


@st.fragment(run_every=0.5)
def render_browser_camera():
    st.info("Your browser requests camera permission. Sampled frames are sent to the app server for analysis.")
    analyzer = st.session_state.get("browser_analyzer")
    value = browser_camera(pose=analyzer.pose if analyzer else None, key="browser_webcam", default=None)
    if value:
        token = f"{value.get('session')}:{value.get('sequence')}"
        if token != st.session_state.get("browser_ack"):
            st.session_state["browser_ack"] = token
            if value.get("state") == "stopped":
                close_browser_analyzer()
                st.session_state.pop("browser_error", None)
            elif value.get("state") == "frame":
                try:
                    if "browser_analyzer" not in st.session_state:
                        st.session_state["browser_analyzer"] = BrowserAnalyzer(live_landmarker(), bundle["model"], index_bundle)
                    st.session_state["browser_analyzer"].process(value["image"])
                    st.session_state.pop("browser_error", None)
                except Exception as exc:
                    st.session_state["browser_error"] = str(exc)
    if st.session_state.get("browser_error"):
        st.error(st.session_state["browser_error"])
        return
    analyzer = st.session_state.get("browser_analyzer")
    if analyzer is not None:
        if analyzer.metrics:
            render_metrics(analyzer.metrics, list(analyzer.history))
        else:
            st.caption("Waiting for a detectable pose. Keep your upper body visible.")


@st.fragment(run_every=0.5)
def render_live_status():
    preview = st.session_state.get("live_preview")
    if preview is None:
        return
    if preview.error:
        st.error(preview.error)
        return
    with preview.condition:
        row = preview.metrics.copy()
        history = list(preview.risk_history)
    render_metrics(row, history)


def render_metrics(row, history):
    if not row:
        st.caption("Waiting for a detectable pose.")
        return
    risk = row["risk"]
    risk_col, status_col, static_col = st.columns(3)
    risk_col.metric("Fatigue risk estimate", f"{risk:.0f}/100")
    status_col.metric("Status", "High attention" if risk >= threshold else "Within range")
    static_col.metric("Static posture", f"{row['static_duration']:.1f}s")
    st.markdown("### Estimated Dimitrov index")
    estimate = row.get("dimitrov_relative_estimate")
    if estimate is not None:
        combined = float(np.mean(estimate))
        st.metric("Dimitrov index estimate", f"{combined:.2f}×")
        st.caption("Equal-weight average of the two estimated relative FI5 channels.")
    elif index_bundle is None:
        st.warning("Camera index model is missing. Run the index training script.")
    else:
        st.caption("Collecting approximately 2 seconds of visible posture.")
    st.caption("Experimental camera-only estimates relative to the training EMG baseline. "
               "Video–EMG alignment was assumed and remains unverified. "
               "These are not measured EMG values or validated fatigue indicators.")
    time_col = st.container()
    forecast = "Insufficient trend"
    if risk >= threshold:
        forecast = "Threshold reached"
    elif history:
        samples = np.asarray(history, dtype=float)
        samples = samples[samples[:, 0] >= samples[-1, 0] - window]
        if len(samples) >= 3 and samples[-1, 0] - samples[0, 0] >= 10:
            elapsed = samples[:, 0] - samples[0, 0]
            slope = float(np.polyfit(elapsed, samples[:, 1], 1)[0])
            if slope > 0.001:
                seconds = (threshold - risk) / slope
                forecast = f"{seconds:.0f}s" if seconds <= 600 else "Beyond 10 min"
            else:
                forecast = "No rising trend"
    time_col.metric("Time to risk threshold", forecast)
    time_col.caption("Linear trend estimate after 10 seconds of observation. Unvalidated for fatigue onset.")
    st.caption(f"Trunk angle {row['trunk_angle']:.1f}° · Neck angle {row['neck_angle']:.1f}° · Pose confidence {row['pose_confidence']:.0%}")


def render_live_frame():
    video_slot = st.empty()
    info_slot = st.empty()
    cap = st.session_state.get("live_cap")
    ok, frame = cap.read() if cap else (False, None)
    if not ok:
        st.error("The stream stopped or returned no frame. Check DroidCam, Wi-Fi and the URL.")
        st.session_state["live_running"] = False
        if cap is not None:
            cap.release()
        st.session_state.pop("live_cap", None)
        st.rerun()
        return
    if looks_like_droidcam_test_pattern(frame):
        video_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        info_slot.error("DroidCam is returning a green test pattern, not camera video. Open DroidCam on the phone, allow camera permission, select the rear camera, set Video Quality to Normal and restart the stream.")
        return
    # MediaPipe VIDEO mode requires timestamps that are strictly increasing
    # across Streamlit reruns and across reconnects to the cached landmarker.
    now_ms = int(time.monotonic() * 1000)
    last_ms = int(st.session_state.get("live_last_timestamp_ms", 0))
    timestamp_ms = max(now_ms, last_ms + 1)
    st.session_state["live_last_timestamp_ms"] = timestamp_ms
    overlay, row = frame_features_and_overlay(frame, live_landmarker(), timestamp_ms)
    if row is not None:
        hist = st.session_state["live_history"]
        now = time.monotonic()
        dt = max(now - hist[-1]["t"], 0.001) if hist else 0.0
        prev_speed = float(np.linalg.norm(np.array([row.get("trunk_angle", 0), row.get("neck_angle", 0)]) - np.array(hist[-1]["angles"]))) if hist else 0.0
        row["movement_speed"] = prev_speed
        row["static_duration"] = (hist[-1]["static_duration"] + dt) if hist and prev_speed < 0.8 else 0.0
        risk_input = pd.DataFrame([row])
        risk = float(np.clip(bundle["model"].predict(risk_input[FEATURE_COLUMNS].fillna(0))[0], 0, 100))
        hist.append({"t": now, "risk": risk, "angles": [row["trunk_angle"], row["neck_angle"]], "static_duration": row["static_duration"]})
        st.session_state["live_history"] = hist[-300:]
        rgb_overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        video_slot.image(rgb_overlay, channels="RGB", width="stretch")
        risk_col, status_col, static_col = info_slot.columns(3)
        risk_col.metric("Live risk", f"{risk:.0f}/100")
        status_col.metric("Status", "High attention" if risk >= threshold else "Within range")
        static_col.metric("Static posture", f"{row['static_duration']:.1f}s")
        st.caption(f"Trunk angle {row['trunk_angle']:.1f}° · Neck angle {row['neck_angle']:.1f}° · Pose confidence {row['pose_confidence']:.0%}")
    else:
        video_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
        info_slot.warning("No person detected in this frame.")
    return


if source == "Video and EMG analysis":
    st.subheader("Recorded video and EMG index")
    index_path = ROOT / "outputs/emg_dimitrov_indices.csv"
    if not index_path.exists():
        st.error("Calculate the EMG indices with tools/calculate_emg_index.py first.")
        st.stop()
    indices = pd.read_csv(index_path)
    video_name = st.selectbox("Recorded camera", ["video_1_60.mp4", "video_2_90.mp4"])
    st.caption("The recorded EMG index is calculated separately. Video alignment requires a known time offset.")
    aligned = st.checkbox("I know the video to sensor time offset")
    if aligned:
        offset = st.number_input("Sensor timestamp at video start (seconds)",
                                 value=float(indices.sensor_time.iloc[0]), format="%.4f")
        indices = indices.copy()
        indices["video_seconds"] = indices.sensor_time - offset
        cap = cv2.VideoCapture(str(ROOT / video_name))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps if fps > 0 else 0
        cap.release()
        display = indices[(indices.video_seconds >= 0) & (indices.video_seconds < duration)].copy()
        xcol = "video_seconds"
    else:
        display = indices.copy()
        xcol = "elapsed_seconds"
    if display.empty:
        st.video(str(ROOT / video_name))
        st.info("No EMG windows overlap the selected video start.")
        st.stop()
    selected = st.slider("EMG window", 0, len(display) - 1, 0)
    row = display.iloc[selected]
    st.video(str(ROOT / video_name), start_time=int(row.video_seconds) if aligned else 0)
    a, b, c = st.columns(3)
    a.metric("EMG1 relative index", f"{row.emg1_relative:.2f}×")
    b.metric("EMG3 relative index", f"{row.emg3_relative:.2f}×")
    c.metric("Sensor elapsed", f"{row.elapsed_seconds:.1f}s")
    fig = go.Figure()
    for channel in ("emg1", "emg3"):
        fig.add_trace(go.Scatter(x=display[xcol], y=display[channel + "_relative"],
                                 mode="lines+markers", name=channel.upper()))
    fig.add_hline(y=1, line_dash="dot", annotation_text="Initial baseline")
    fig.add_vline(x=float(row[xcol]), line_dash="dash")
    fig.update_layout(xaxis_title="Video time (s)" if aligned else "EMG elapsed time (s)",
                      yaxis_title="FI5 / initial baseline")
    st.plotly_chart(fig, use_container_width=True)
    if aligned:
        st.caption(f"Selected EMG window corresponds to video time {row.video_seconds:.1f}s using your offset.")
    st.dataframe(display, hide_index=True)
    st.download_button("Download EMG indices", display.to_csv(index=False), "emg_dimitrov_indices.csv", "text/csv")
    st.caption("Relative index uses the median of the first five EMG windows as baseline. A ratio above 1 indicates an increase from that baseline.")
    st.stop()

if source == "Live camera":
    render_live_camera()
    st.stop()

latest = float(pred["predicted_risk"].iloc[-1])
mean_risk = float(pred["predicted_risk"].tail(max(1, int(window * 5))).mean())
peak = float(pred["predicted_risk"].max())
status = "High attention" if latest >= threshold else "Within monitored range"

c1,c2,c3,c4 = st.columns(4)
c1.metric("Current risk", f"{latest:.0f}/100", status)
c2.metric("Window average", f"{mean_risk:.0f}/100")
c3.metric("Peak risk", f"{peak:.0f}/100")
c4.metric("Session length", f"{pred.timestamp.max()/60:.1f} min")

left, right = st.columns([1.65, 1])
with left:
    st.subheader("Fatigue-risk timeline")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pred.timestamp, y=pred.predicted_risk, mode="lines", name="Risk", line=dict(color="#14b8a6", width=3), fill="tozeroy", fillcolor="rgba(20,184,166,.12)"))
    fig.add_hline(y=threshold, line_dash="dot", line_color="#f97316", annotation_text="alert threshold")
    fig.update_layout(height=360, margin=dict(l=10,r=10,t=10,b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(248,250,252,1)", yaxis=dict(range=[0,100], title="Risk score"), xaxis_title="Time (seconds)")
    st.plotly_chart(fig, use_container_width=True)
with right:
    st.subheader("Current assessment")
    st.markdown(f"**Status:** {status}")
    st.progress(int(latest))
    st.markdown("**Main signals**")
    latest_row = pred.iloc[-1]
    signal_df = pd.DataFrame({"Signal": ["Trunk bend", "Neck angle", "Static exposure", "Movement speed", "Pose confidence"], "Value": [f"{latest_row.trunk_angle:.1f}°", f"{latest_row.neck_angle:.1f}°", f"{latest_row.static_duration:.1f}s", f"{latest_row.movement_speed:.3f}", f"{latest_row.pose_confidence:.0%}"]})
    st.dataframe(signal_df, hide_index=True, use_container_width=True)

st.subheader("Posture and movement detail")
cols = st.columns(3)
for col, name, label in zip(cols, ["trunk_angle", "movement_speed", "static_duration"], ["Trunk angle", "Movement speed", "Static duration"]):
    f = go.Figure(go.Scatter(x=pred.timestamp, y=pred[name], mode="lines", line=dict(color="#1d4e89", width=2)))
    f.update_layout(height=220, margin=dict(l=0,r=0,t=25,b=0), title=label, paper_bgcolor="rgba(0,0,0,0)")
    col.plotly_chart(f, use_container_width=True)

st.subheader("Live evidence and audit trail")
e1,e2 = st.columns(2)
e1.image(str(ROOT / "project_screenshots/video_1_60/t0080.0s.jpg"), caption="Camera 1, representative frame", use_container_width=True)
e2.image(str(ROOT / "project_screenshots/video_2_90/t0080.0s.jpg"), caption="Camera 2, representative frame", use_container_width=True)

events = pred[pred.predicted_risk >= threshold][["timestamp", "predicted_risk", "trunk_angle", "static_duration"]].tail(20).copy()
events.columns = ["Time (s)", "Risk", "Trunk angle", "Static duration"]
st.dataframe(events, hide_index=True, use_container_width=True)
st.download_button("Download session CSV", pred.to_csv(index=False), "fatiguescope_session.csv", "text/csv")
st.caption("This is a research prototype and estimates posture-related fatigue risk; it is not a medical diagnosis.")
