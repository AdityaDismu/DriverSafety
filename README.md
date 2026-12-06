<h1 align="center">AWAREX</h1>
<p align="center"><strong>Driver Monitoring & Risk Awareness</strong><br>
An experimental computer-vision project for monitoring driver attention and highlighting potentially unsafe behaviours.</p>

<p align="center">
  <img alt="Python 3.10–3.12" src="https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/Vision-OpenCV-5C3EE8?logo=opencv&logoColor=white">
  <img alt="MediaPipe" src="https://img.shields.io/badge/Face%20landmarks-MediaPipe-4285F4?logo=google&logoColor=white">
  <img alt="ONNX Runtime" src="https://img.shields.io/badge/Object%20detection-ONNX%20Runtime-005CED?logo=onnx&logoColor=white">
</p>

<p align="center">
  <img src="docs/assets/awarex-hero.jpg" alt="AWAREX — recorded driver monitoring sample analysis" width="100%">
</p>

## See AWAREX in action

<table>
  <tr>
    <th>Annotated video · auto-playing loop</th>
    <th>Risk history · graph preview</th>
  </tr>
  <tr>
    <td width="58%"><img src="docs/assets/awarex-demo-loop.gif" alt="Annotated AWAREX sample video playing in a loop" width="100%"></td>
    <td width="42%"><img src="docs/assets/awarex-risk-history.png" alt="AWAREX risk history graph with LOW, MODERATE, HIGH, and CRITICAL zones" width="100%"></td>
  </tr>
</table>
<p align="center"><em>The preview loops automatically (silent GIF). <a href="docs/assets/awarex-demo.mp4">Open the optimized MP4 video</a>.</em></p>
<p><strong>Sample alignment:</strong> The supplied video is 6 seconds long, while the supplied risk-history screenshot shows a 17-second timeline. They are presented together to show the video and the risk-history feature; the graph is not claimed to be synchronized with this exact clip.</p>

> **Project scope:** AWAREX is a prototype for demonstration and experimentation. It is not a certified vehicle safety system and must not be used as a substitute for attentive driving.

## What it does

AWAREX analyzes a recorded clip, a webcam, or a phone camera paired with the laptop. It combines visual cues into a time-smoothed driver risk score, displays the contributing signals, and can issue escalating alerts. Recorded sessions can produce annotated video and session reports. Gemini analysis is an optional, explicit post-session action.

- Monitors eye closure, yawning, distraction, drowsiness, and phone use.
- Combines detections into a 0–100 score and LOW, MODERATE, HIGH, or CRITICAL level.
- Shows a changing risk history and the events that contributed to it.
- Uses visual, spoken, and alarm warnings based on severity, with cooldown behavior.
- Supports recorded video, a laptop webcam, and a phone browser camera connected over the local network.
- Can request a Gemini-written session analysis from structured session data after monitoring is complete.

## System architecture

```mermaid
flowchart TD
    V[Recorded video] --> IN[FastAPI session and frame input]
    W[Laptop webcam] --> IN
    P[Phone browser camera<br/>HTTPS + WebSocket] --> IN
    IN --> F[Frame handling and preprocessing]
    F --> FM[MediaPipe face landmarks]
    F --> OD[ONNX phone object detector]
    FM --> SIG[Eye closure · yawning · distraction · drowsiness]
    OD --> SIG
    SIG --> TEMP[Temporal state and behavior durations]
    TEMP --> RISK[Driver risk engine<br/>score 0–100]
    RISK --> LEVEL[LOW · MODERATE · HIGH · CRITICAL]
    LEVEL --> UI[Browser dashboard<br/>video · indicators · risk history]
    LEVEL --> ALERT[Adaptive audio and visual alerts]
    IN --> REC[Recorded video output and session artifacts]
    TEMP --> JSON[Structured session summary]
    RISK --> JSON
    JSON -->|Optional user request| GEM[Gemini API analysis]
    GEM --> REPORT[Readable safety analysis]
```

## How a monitoring session works

1. **Choose a source.** The dashboard can receive a video file, the computer's webcam, or a phone camera. Phone pairing uses a QR code and requires HTTPS because mobile browsers restrict camera access on ordinary network HTTP pages.
2. **Process frames.** OpenCV handles video and frame operations. MediaPipe face landmarks provide facial measurements. The ONNX detector checks frames for phone use.
3. **Interpret behavior over time.** Detection signals are tracked across frames so the system can consider duration and combinations of behaviors instead of treating every single detection as an emergency.
4. **Show risk and respond.** The risk score, level, factors, and history appear in the interface. The alert manager selects visual, voice, or alarm output and applies cooldown/recovery behavior.
5. **Review the session.** Video analysis writes artifacts to the selected output folder. For an optional Gemini report, the app sends structured session metrics and event history after the user requests analysis; Gemini is not on the live detection path.

## Technology

| Area | Technology | Role |
|---|---|---|
| Application and computer vision | Python, OpenCV, MediaPipe | Reads frames and derives face/eye/mouth signals |
| Phone detection | ONNX Runtime | Runs the local phone object detector |
| Web server | FastAPI, Uvicorn, WebSockets | Serves the dashboard and live camera streams |
| Browser interface | HTML, CSS, JavaScript | Camera selection, annotated stream, risk panels and session actions |
| Command line | Typer | Starts the server and runs recorded-video analysis |
| Configuration | YAML | Runtime, detector, and alert settings |
| Optional AI report | Gemini API | Summarizes structured completed-session data when requested |

Python support is declared as `>=3.10,<3.13` in `pyproject.toml`. Use Python 3.12 on Windows for the instructions below. The optional dependency group named `all` includes the app's optional runtime features.

## Run on Windows

These commands are for PowerShell in the project root. They install Python packages; model files are a separate requirement described below.

### 1. Install the prerequisites

- Install 64-bit Python 3.12 and ensure the Python launcher (`py`) is available.
- Install Git only if you are cloning the repository.
- Use VS Code's integrated **PowerShell** terminal, or open PowerShell separately.

### 2. Create the environment and install Python dependencies

```powershell
cd C:\path\to\ai-driver-safety
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
```

If PowerShell blocks environment activation, open a PowerShell terminal where script activation is permitted, or run the environment's Python directly as `python` at `\.venv\Scripts\python.exe` (for example, `\.venv\Scripts\python.exe -m pip install -e ".[all]"`).

### 3. Prepare the model files

Model weights are intentionally not included in this repository. The runtime configuration refers to local files under `models/`; install/setup scripts in the repository describe how they were prepared. Review those scripts and the configuration, then obtain or export the required files manually before starting detection. **Do not run a model setup/download script unless you intend to fetch those resources.** The default configuration expects `models/yolo11s.onnx` and `models/driver-objects.labels`; the phone demo profile refers to `models/driver-objects.onnx` and the labels file. Face landmark processing also needs `models/face_landmarker.task`. A missing model can prevent the corresponding detector from initializing.

### 4. Start the web application

```powershell
ai-driver-safety serve --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Keep the server terminal open while using the dashboard. If the command is not found after installation, confirm `.venv` is active and use:

```powershell
python -m driver_safety.cli serve --host 127.0.0.1 --port 8000
```

### Analyze a recorded video from the CLI

Put a clip somewhere convenient (for example, `data\input\drive.mp4`) and run:

```powershell
ai-driver-safety analyze --video "data\input\drive.mp4" --config "configs\default.yaml" --out "runs\drive-analysis"
```

The output directory is created as needed and contains the artifacts configured by the application, such as annotated video and session/report data.

### Live webcam and phone camera

The dashboard's live mode uses the server and browser interface above. The CLI also exposes a direct webcam mode:

```powershell
ai-driver-safety run --source webcam --config "configs\default.yaml"
```

For phone-camera pairing, follow [Phone camera setup](docs/PHONE_CAMERA_SETUP.md). It requires the laptop and phone on the same Wi-Fi network, a certificate trusted by the phone, and an HTTPS server address reachable from the phone. `localhost` is only the laptop itself; use the laptop's Wi-Fi IPv4 address on the phone.

## Models, audio, and optional Gemini setup

- **Face landmarks:** `models/face_landmarker.task` is the local MediaPipe face-landmarker model referenced by the application.
- **Phone detection:** an ONNX model and its labels are read from paths set in YAML. The expected filename depends on the selected profile, as described above.
- **Alerts:** pre-generated alert audio belongs in the repository's `audio/` directory; the alert manager selects messages based on detected state and severity.
- **Gemini:** configure `GEMINI_API_KEY` in a local environment file only if you want optional AI analysis. Keep secrets out of Git. Without a valid key/network access, local monitoring and immediate alerts should remain separate from Gemini; the report request can fail independently.
- **Network:** only the optional Gemini report needs an external AI service. Phone pairing needs local Wi-Fi and HTTPS. Local inference uses model files on the computer.

## Repository map

```text
driver_safety/       Python application package
  cli.py             CLI entry points
  server.py          FastAPI routes, live sessions, and WebSocket endpoints
  runtime/           Video/webcam session orchestration
  vision/            Face and object detection plus behavior/risk logic
  io/                Video, overlay, and report output helpers
  web/               Browser interface and phone-camera page
configs/             YAML profiles and runtime settings
models/              Local model files (not committed)
audio/               Pre-generated alert audio
data/input/          Your source clips (local/ignored data)
runs/                Analysis outputs (local/ignored data)
scripts/             Model/resource preparation utilities; inspect before use
docs/                Setup notes, project guide, and README media
legacy/              Archived/older implementation material
```

Useful references: [Phone camera setup](docs/PHONE_CAMERA_SETUP.md) · [Vercel deployment notes](docs/VERCEL_DEPLOYMENT.md) · [Driver safety guide](docs/DRIVER_SAFETY_JUDGE_GUIDE.md) · [Project configuration](pyproject.toml) · [Default settings](configs/default.yaml)

## Notes and limitations

- Camera placement, lighting, occlusion, device performance, and model quality affect detection results.
- A detected behavior is an estimate from visual signals, not a medical diagnosis or proof of intent.
- Risk and alert thresholds are engineering choices and should be evaluated carefully before any real-world use.
- The sample hero art is illustrative; the clickable demo is an annotated sample output, not a benchmark or guarantee of detection accuracy.
