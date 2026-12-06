# AI Driver Safety

A local Python driver-monitoring application for recorded video, a connected webcam, and an optional browser dashboard. It estimates eye closure, yawning, distraction, phone use, and drowsiness, then combines those signals into a smoothed 0–100 driver risk indicator with LOW, MODERATE, HIGH, and CRITICAL levels. Analysis runs can export an annotated MP4, event JSON, summary JSON, CSV, and HTML report.

This is research and demo software, not certified automotive safety software.

## Project layout

```text
driver_safety/       Application package
  core/              Event models, smoothing, alerts, and risk scoring
  io/                Video and webcam inputs, annotated video overlay
  reporting/          Run recording and report exports
  runtime/            Video-analysis and webcam loops
  vision/             Face landmarks, object detection, frame pipeline
    assets/           Haar XML files used by the fallback detector
configs/              YAML runtime profiles
data/input/            Local input videos (kept out of version control)
models/                Optional local inference model files (kept out of version control)
scripts/               Explicit model and demo-asset utilities
tests/                 Automated tests
legacy/                Earlier standalone experiments and their resources
runs/                  Generated analysis results (kept out of version control)
```

The old standalone experiments remain under `legacy/`; the current application code is under `driver_safety/`.

## Requirements

- Windows, macOS, or Linux
- Python 3.10, 3.11, or 3.12
- A webcam for live monitoring, or a readable video file for offline analysis

The `models/` directory is optional for installation but the configured MediaPipe and ONNX model files are needed for those detection paths. Haar face detection is the fallback when the MediaPipe model cannot be opened; its approximate landmarks do not provide reliable eye-closure or yawning measurements. Phone detection requires the ONNX Runtime package and a compatible ONNX model plus labels file.

## Install on Windows

Open PowerShell in this project directory (`ai-driver-safety`) and run:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
```

The `all` extra includes development tools, MediaPipe, ONNX Runtime, FastAPI, and Uvicorn. These commands install packages only; the project does not automatically download model files.

## Analyze a video

```powershell
ai-driver-safety analyze --video data\input\vid2.mp4 --config configs\default.yaml --out runs\vid2
```

Outputs are written to `runs\vid2`. Open `runs\vid2\report.html` in a browser to view the report.

## Monitor a webcam

```powershell
ai-driver-safety run --source webcam --config configs\default.yaml
```

The live annotated view opens in an OpenCV window. Press **Q** to stop.
The siren loops if yawning or looking away remains detected for six seconds, and stops when that condition clears. Change `runtime.alarm_delay_seconds` in the selected YAML profile to adjust the delay.

## Use the browser application

```powershell
ai-driver-safety serve --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The landing page opens a workspace with two modes: upload video for analysis and reports, or start the live webcam. Choose a detection profile in the workspace. Live mode starts with phone detection off for a smoother feed; enable it when needed, with some added processing time. Adaptive sound and voice alerts can be muted while visual warnings remain active. Webcam images and video uploads are processed locally; uploaded source clips are removed after analysis.

## Optional Gemini safety analysis

After recorded analysis completes or a live webcam session ends, the dashboard can send a compact JSON summary to Gemini for a session-specific safety analysis. The request includes risk samples, level changes, detection counts, event timestamps, and overlapping behaviours. It does not include the video, webcam frames, facial landmarks, or source file path. Gemini requires an internet connection; the key stays on the local Python server.

Copy `.env.example` to `.env`, replace `GEMINI_API_KEY` with your key, then restart the web server. The optional `GEMINI_MODEL` setting defaults to `gemini-3.8-flash`. The Gemini request uses Python's standard library, so it does not add a package installation requirement. If no key is configured, camera and video analysis still work and the dashboard explains how to configure Gemini.

## Configuration and detector models

- `configs/default.yaml` is used by default.
- `configs/edge-cpu.yaml`, `configs/night-driving.yaml`, and `configs/phone-demo.yaml` are alternate profiles.
- The face model path is configured as `models/face_landmarker.task`.
- The default phone detector uses `models/yolo11s.onnx` and `models/driver-objects.labels`.
- The optional download/export utility is `scripts/download_models.py`. It is not needed when the required local model files are already present.

## CLI commands

- `ai-driver-safety analyze` processes a video and writes reports.
- `ai-driver-safety run` shows real-time webcam monitoring.
- `ai-driver-safety serve` starts the browser-based webcam dashboard.
- `ai-driver-safety report` regenerates HTML and CSV exports from an existing run folder.

Use this project for research and demonstrations only; do not rely on it as the sole safety layer in a vehicle.
