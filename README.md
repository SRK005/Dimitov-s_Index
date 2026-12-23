# FatigueScope

## Recorded EMG index

Run `.venv/bin/python tools/calculate_emg_index.py` to extract the supplied
DOCX sensor readings and write `outputs/emg_dimitrov_indices.csv`.
The script uses 2 second windows, a 30–450 Hz band, and Welch spectra
with 0.5 second overlap between 0.5 second segments. It calculates
the spectral ratio M(-1)/M(5) separately for EMG1 and EMG3.
Relative values divide each channel by the median of its first five windows.
That initial segment is a reference for comparison and has no confirmed rested label.

Select **Video and EMG analysis** in the dashboard to view either recorded
camera, the index curves and the downloadable values. Enable the offset
control only when the sensor timestamp at video start is known. Selecting
an aligned window starts playback near its corresponding video time.
The supplied files have no confirmed synchronization. These values are
calculated from the recorded EMG and are unavailable from a camera alone.
## Automatic camera index estimate

Live camera analysis automatically displays two estimated relative FI5 values.
No EMG upload or window selection is required. After approximately two seconds
of visible posture, estimates update about once per second.

The experimental Random Forest uses two-second averages of pose features.
Training assumes the ends of both videos align with the end of the last retained
EMG window. Neither synchronization nor subject correspondence has been
confirmed. The estimates cannot establish actual muscle fatigue. The live risk
score and time-to-threshold remain separate posture-based indicators.

The chronological holdout is from the same recording. Relative FI5 mean
absolute errors were approximately 0.79× and 0.50× for channels 1 and 3.
These results do not establish performance on new people or sessions.
See `outputs/dimitrov_camera_manifest.json` for details.

To regenerate the estimator from the supplied files

```bash
.venv/bin/python tools/calculate_emg_index.py
PYTHONPATH=. .venv/bin/python tools/train_index_estimator.py
```

Confirmed synchronized recordings from multiple people and sessions are needed
for meaningful validation.

Two-camera, vision-based posture fatigue-risk prototype.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python train.py
.venv/bin/streamlit run dashboard.py
```

The baseline extracts MediaPipe pose features from `video_1_60.mp4` and `video_2_90.mp4`, fuses the views by timestamp, and trains a Random Forest regressor. The current target is a transparent posture-exposure risk proxy. Replace that target with synchronized EMG-derived Dimitrov labels after the video–EMG offset is confirmed.

The live DroidCam path uses a frame-by-frame MJPEG parser in `src/live_stream.py` so multipart JPEG frames are decoded independently instead of relying on OpenCV's stream decoder.

For a built-in or USB webcam, select **Webcam** in Live camera input and press
**Start camera and analysis**. Grant camera permission in the browser.
The browser displays the live video and sends sampled JPEG frames to the
Streamlit server approximately once per second for analysis. Use HTTPS on
hosted deployments or localhost for local development. Physical browser camera
capture requires permission and remains dependent on the viewer's device.

DroidCam URL mode connects from the app server. A phone's private Wi-Fi
address generally requires running the app on the same local network.

## Evidence archive

Training and inference screenshots belong in `project_screenshots/`. The dashboard also displays the representative camera frames stored there.
