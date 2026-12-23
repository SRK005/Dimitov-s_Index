from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import joblib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "project_screenshots/training"
OUT.mkdir(parents=True, exist_ok=True)
pred = pd.read_csv(ROOT / "outputs/predictions.csv")
bundle = joblib.load(ROOT / "models/fatigue_risk_model.joblib")
manifest = json.loads((ROOT / "outputs/training_manifest.json").read_text())

plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(13, 7), dpi=160)
fig.patch.set_facecolor("#f8fafc")
ax.set_facecolor("#f8fafc")
ax.plot(pred.timestamp, pred.risk_target, color="#94a3b8", lw=2, label="Target: posture-exposure proxy")
ax.plot(pred.timestamp, pred.predicted_risk, color="#14b8a6", lw=3, label="Random Forest prediction")
ax.axhline(70, color="#f97316", ls="--", lw=1.5, label="Alert threshold")
ax.set_title("FatigueScope training result", loc="left", fontsize=20, fontweight="bold", color="#11233f")
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Fatigue-risk score (0–100)")
ax.set_ylim(0, 100)
ax.legend(loc="upper left", frameon=False)
text = f"Random Forest regression\nTrain rows: {manifest['metrics']['train_rows']}\nTest rows: {manifest['metrics']['test_rows']}\nTest MAE: {manifest['metrics']['MAE']:.2f}\nR²: {manifest['metrics']['R2']:.3f}\nPublic posture labels: {manifest['public_dataset']['files']} files"
ax.text(0.985, 0.95, text, transform=ax.transAxes, va="top", ha="right", fontsize=10, color="#334155",
        bbox=dict(boxstyle="round,pad=0.7", facecolor="white", edgecolor="#cbd5e1"))
fig.tight_layout()
fig.savefig(OUT / "training_result_timeline.png", bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 6), dpi=160)
fig.patch.set_facecolor("#f8fafc")
names = bundle["features"]
values = bundle["model"].feature_importances_
order = values.argsort()
ax.barh([names[i].replace("_", " ").title() for i in order], values[order], color="#1d4e89")
ax.set_title("Feature importance used by the fatigue-risk model", loc="left", fontsize=18, fontweight="bold", color="#11233f")
ax.set_xlabel("Relative importance")
fig.tight_layout()
fig.savefig(OUT / "feature_importance.png", bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(14, 8), dpi=160)
fig.patch.set_facecolor("#f8fafc")
ax.axis("off")
ax.add_patch(FancyBboxPatch((0.02,0.72),0.30,0.20,boxstyle="round,pad=0.02",fc="#11233f",ec="none"))
ax.text(0.05,0.82,"FATIGUESCOPE",color="white",fontsize=22,fontweight="bold")
ax.text(0.05,0.77,"Two-camera posture intelligence dashboard",color="#dbeafe",fontsize=11)
cards=[("CURRENT RISK",f"{pred.predicted_risk.iloc[-1]:.0f}/100"),("WINDOW AVERAGE",f"{pred.predicted_risk.tail(300).mean():.0f}/100"),("PEAK RISK",f"{pred.predicted_risk.max():.0f}/100")]
for i,(label,val) in enumerate(cards):
    x=.38+i*.20
    ax.add_patch(FancyBboxPatch((x,.75),.17,.14,boxstyle="round,pad=0.02",fc="white",ec="#e2e8f0"))
    ax.text(x+.02,.84,label,fontsize=8,color="#64748b")
    ax.text(x+.02,.785,val,fontsize=18,fontweight="bold",color="#11233f")
ax.text(.03,.64,"Fatigue-risk timeline",fontsize=16,fontweight="bold",color="#11233f")
chart = fig.add_axes([.06,.22,.88,.34])
chart.plot(pred.timestamp, pred.predicted_risk, color="#14b8a6", lw=2.5)
chart.fill_between(pred.timestamp, pred.predicted_risk, 0, color="#14b8a6", alpha=.10)
chart.axhline(70, color="#f97316", ls="--", lw=1)
chart.set_ylim(0,100); chart.set_ylabel("Risk"); chart.set_xlabel("Time (s)")
chart.set_facecolor("white")
ax.text(.03,.10,"Posture signals: trunk angle  •  static duration  •  movement speed  •  pose confidence",fontsize=11,color="#475569")
ax.text(.03,.05,"Camera-only deployment | EMG reserved for offline calibration",fontsize=10,color="#94a3b8")
fig.savefig(ROOT / "project_screenshots/dashboard/dashboard_summary.png", bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 7), dpi=160)
fig.patch.set_facecolor("#f8fafc"); ax.axis("off")
ax.text(.05,.9,"DroidCam live-input setup",fontsize=24,fontweight="bold",color="#11233f")
steps=[
    ("1", "Install and open DroidCam on Android"),
    ("2", "Connect the phone and computer to the same Wi-Fi"),
    ("3", "Copy the Browser IP Cam Access address"),
    ("4", "Use http://PHONE_IP:PORT/video in FatigueScope"),
    ("5", "Press Start live analysis and verify the pose overlay"),
]
for i,(n,text) in enumerate(steps):
    y=.75-i*.13
    ax.add_patch(FancyBboxPatch((.06,y-.035),.06,.07,boxstyle="round,pad=.02",fc="#14b8a6",ec="none"))
    ax.text(.09,y,n,ha="center",va="center",color="white",fontsize=16,fontweight="bold")
    ax.text(.16,y,text,va="center",fontsize=14,color="#334155")
ax.text(.06,.08,"DroidCam exposes the camera through an HTTP/MJPEG stream such as /video. The application reads the stream with OpenCV.",fontsize=10,color="#64748b")
fig.savefig(ROOT / "project_screenshots/dashboard/droidcam_setup.png", bbox_inches="tight")
plt.close(fig)
