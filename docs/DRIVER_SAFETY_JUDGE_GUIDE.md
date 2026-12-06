# AI Driver Safety Project Guide

## Project explanation and presentation guide

This guide explains the current AI Driver Safety application in plain language. It is based on the maintained source code and configuration in `driver_safety/`, `configs/`, and `pyproject.toml`. The old experiments in `legacy/` are described separately because they are not the active application. The guide also includes a short presentation script, a demo sequence, Windows setup instructions, and honest limitations to help answer judges' questions.

## 1. The project in one minute

I built a local driver-monitoring prototype that uses a webcam or an existing video to look for signs of unsafe driver behavior. It checks eye closure, drowsiness, yawning, looking away, and phone use. It combines those signals into a smoothed risk score from 0 to 100, displays the changing score and its contributing factors, and can give visual, voice, or siren warnings. For a completed session, the application can also send a structured summary to Gemini to create a written safety analysis.

The application processes camera images on the local computer. The optional Gemini feature receives session measurements and event summaries, not the video or webcam frames. This is a research and demonstration prototype, not certified vehicle safety equipment.

## 2. The problem and the goal

Driver fatigue and inattention can appear as a pattern of small behaviors: long eye closure, repeated yawning, looking away from the road, or using a phone. A person reviewing a recording may miss when those behaviors started, how long they lasted, or whether several signals appeared together.

This project aims to make those behaviors easier to see during a live session and easier to review afterward. It turns camera observations into named signals and events, shows how overall risk changes with time, and provides warnings when configured conditions persist. It is intended to support a demonstration or further research. It does not take control of a vehicle or replace a driver's judgment.

## 3. What a user can do

The browser application has two input modes:

1. **Recorded video:** choose a local clip, send it to the local Python server, and receive an annotated video plus session reports.
2. **Live webcam:** connect a camera to the local server and see an annotated live feed, current signals, risk score, risk history, and warnings.

The command-line interface provides corresponding video-analysis and webcam-monitoring commands. The web application also supports an optional post-session Gemini analysis when a key and internet connection are available.

## 4. How the complete system works

```text
Webcam or selected video
          ↓
OpenCV reads and prepares frames
          ↓
MediaPipe finds facial landmarks ─── ONNX model looks for a phone
          ↓                                         ↓
Eye, mouth, head-pose and gaze signals       Phone-use signal
                    ↓
          Temporal signal smoothing
                    ↓
     Five-signal driver risk engine
        score, level and factors
                    ↓
 Live dashboard, alerts, graph and/or annotated video
                    ↓
     Session events, summary, CSV and HTML report
                    ↓
 Optional structured session summary sent to Gemini
```

For webcam monitoring, the Python server captures frames, runs the face-monitoring pipeline at the configured interval, and sends annotated images and status data to the browser over a WebSocket. Phone inference runs in a separate background worker and is sampled less often than the face pipeline to reduce its effect on the live feed. The browser updates the displayed signals, risk card, graph, and alerts as new results arrive.

For a video upload, the server saves the uploaded clip temporarily, analyzes its frames locally, and writes outputs under `runs/`. It removes the temporary source upload after processing. The browser can play the annotated result and inspect the session summary and risk history.

## 5. How each detection works

### Eye closure and drowsiness

The face landmark detector provides points around the eyes. The vision pipeline calculates an eye aspect ratio, which estimates how open the eyes appear. If the measured ratio stays below the configured threshold, a frame counter grows. The application reports eye closure after the configured eye-closure count and reports drowsiness after the longer drowsiness count. These are visual indicators, not a medical diagnosis.

### Yawning

The system measures the mouth opening relative to mouth width using facial landmarks. When the mouth measurement remains above the configured threshold for enough processed frames, it raises a yawn event.

### Distraction

The system estimates horizontal head direction and eye gaze from the nose, eye corners, and iris landmarks. If the calculated offset exceeds the configured threshold for enough processed frames, it raises a distraction event. If no face can be tracked for a configured number of frames, the system also treats that interval as an attention signal because it cannot confirm the driver's gaze.

### Phone use

An ONNX object-detection model evaluates sampled frames for labels such as `cell phone`, `phone`, or `mobile`. A confidence threshold, repeated-frame gate, and short hold period help avoid treating a single uncertain frame as a lasting phone-use event. Webcam mode runs object inference off the camera-rendering loop. The current web server enables phone detection for all profiles and uses the bundled model path when a profile does not specify one.

### Overall driver risk

The risk engine combines the five signals with these configured weights:

| Signal | Weight |
|---|---:|
| Eye closure | 24% |
| Drowsiness | 26% |
| Phone use | 22% |
| Distraction | 18% |
| Yawning | 10% |

The score also gets a combination bonus when several signals are active together. Some pairs, such as drowsiness with eye closure or phone use with distraction, receive an additional bonus. A persistence factor increases a signal's contribution when it stays active. The engine then smooths increases and decreases over time so the score does not jump as sharply as a single-frame reading.

The displayed levels are LOW (0–25), MODERATE (26–50), HIGH (51–75), and CRITICAL (76–100). The risk-history graph plots the score over time, colors the four ranges, and lets the user inspect events associated with level changes.

## 6. Alerts and post-session analysis

The web dashboard has visual warnings and local audio. It uses prerecorded voice clips for conditions including distraction, prolonged distraction, fatigue, drowsiness, and phone use. Sustained distraction and phone use can trigger their own clips, with cooldowns to limit repetition and playback control to prevent voice clips from overlapping. Critical risk starts the siren and an urgent spoken warning. The application stops an alert when the relevant risk condition clears or when the session ends. The browser may require the user to allow audio playback.

The command-line webcam loop has a separate sustained-event alarm for yawning and distraction. It uses the local WAV siren and the configured `runtime.alarm_delay_seconds` value. This CLI alarm is separate from the browser dashboard's adaptive voice and risk-level alert manager.

After a recorded analysis or a completed browser webcam session, the optional Gemini feature can send a JSON summary containing session duration, detection counts, event times, risk samples, risk levels, and overlapping behaviors. The prompt instructs Gemini to stay within the supplied data and identify limitations. The video and camera frames are not included. Gemini requires a valid API key and internet access; live alerts do not depend on Gemini.

## 7. Technology stack in simple terms

| Technology | What it does here |
|---|---|
| Python 3.10–3.12 | Runs the command-line tools, vision pipeline, reports, and local web server. Python 3.13 and 3.14 are outside the declared supported range. |
| OpenCV | Reads webcam/video frames, draws detections and labels, and writes annotated video. |
| MediaPipe Tasks | Finds face landmarks used to estimate eye, mouth, head, and gaze measurements. |
| ONNX Runtime | Runs the local phone object-detection model. |
| NumPy | Stores and transforms image and measurement data efficiently. |
| FastAPI and Uvicorn | Provide the local browser application's HTTP API and WebSocket connection. |
| HTML, CSS, and JavaScript | Render the dashboard, risk card, graph, controls, and browser audio. The web UI is a bundled page; it does not have a separate Node build step. |
| Pydantic and PyYAML | Validate structured session/configuration data and read YAML profiles. |
| Typer and Rich | Define the terminal commands and format their output. |
| Jinja2 | Builds the static HTML session report. |
| Gemini API, optional | Produces a plain-language analysis from the session JSON after a session completes. |

The web server and AI analysis code use Python's standard library for HTTP requests; Gemini does not add a separate Python SDK requirement in this project.

## 8. Important files and folders

| Path | Responsibility |
|---|---|
| `pyproject.toml` | Package metadata, supported Python versions, dependency groups, and the `ai-driver-safety` command. |
| `README.md` | Project overview, installation, commands, models, and configuration notes. |
| `.env.example` | Safe template for the optional Gemini key and model setting. The real `.env` should stay local and private. |
| `driver_safety/cli.py` | Defines `analyze`, `run`, `serve`, and `report` terminal commands. |
| `driver_safety/server.py` | Serves the browser UI, accepts video uploads, handles webcam WebSocket streaming, and exposes the Gemini endpoint. |
| `driver_safety/web/index.html` | The dashboard interface and its browser-side graph, risk display, playback, and adaptive audio logic. |
| `driver_safety/config.py` | Configuration data types, YAML loading, and basic settings validation. |
| `configs/*.yaml` | Balanced, CPU-friendly, night-driving, and phone-demo parameter profiles. |
| `driver_safety/vision/landmarks.py` | Creates MediaPipe or Haar face detectors and extracts facial landmark groups. |
| `driver_safety/vision/metrics.py` | Mathematical measurements for eye opening, mouth opening, head direction, and gaze. |
| `driver_safety/vision/object_detector.py` | ONNX phone detection, object model selection, and asynchronous background detection. |
| `driver_safety/vision/pipeline.py` | Connects face and phone detections, converts them into signals/events, smooths signals, and requests a risk score. |
| `driver_safety/core/risk_engine.py` | Combines the five signals into the 0–100 risk score and risk level. |
| `driver_safety/core/models.py` | Shared data structures for frames, detections, risk assessments, and session summaries. |
| `driver_safety/core/smoothing.py` | A rolling average that reduces frame-to-frame signal noise. |
| `driver_safety/runtime/runner.py` | Runs recorded-video analysis and the OpenCV command-line webcam loop. |
| `driver_safety/runtime/alarm.py` | Delayed local siren for sustained yawn or distraction events in CLI webcam mode. |
| `driver_safety/io/sources.py` | Reads video files and webcam frames. |
| `driver_safety/io/overlay.py` | Draws state, risk, signal bars, face landmarks, phone boxes, and events onto frames. |
| `driver_safety/reporting/recorder.py` | Collects session events, frame scores, and processing latency. |
| `driver_safety/reporting/exports.py` | Writes event JSON, summary JSON, CSV, and HTML reports. |
| `driver_safety/services/gemini_analyst.py` | Builds the structured Gemini request, validates the returned report, and handles API errors. |
| `driver_safety/assets/audio/` | Siren and prerecorded voice clips used by the dashboard and alert code. |
| `driver_safety/vision/assets/haar-cascades/` | Bundled Haar cascade files for the fallback face detector. |
| `models/` | Local model files. The current profiles refer to the MediaPipe task model and ONNX object model/labels. |
| `data/input/` | Suggested location for videos the user wants to analyze. It is excluded from version control. |
| `runs/` | Destination for generated reports and annotated videos. It is excluded from version control. |
| `scripts/` | Explicit support utilities, including a model downloader. Do not run the downloader if the bundled local models are already present. |
| `tests/` | Automated checks for scoring, configuration, metrics, and the video runner. They were not run while preparing this guide. |
| `legacy/` | Older standalone prototypes and resources. They are not imported by the maintained application entry points. |

## 9. Project layout

```text
ai-driver-safety/
├── configs/                 YAML detection profiles
├── data/input/              User-provided video clips
├── driver_safety/
│   ├── assets/audio/         Siren and voice clips
│   ├── core/                 Events, smoothing, scoring, risk engine
│   ├── io/                   Webcam/video readers and frame overlay
│   ├── reporting/            Run recording and exports
│   ├── runtime/              Video/webcam loops and CLI alarm
│   ├── services/             Optional Gemini analysis
│   ├── vision/               Face landmarks, object model, detection pipeline
│   ├── web/index.html        Browser dashboard
│   ├── cli.py                Terminal entry point
│   └── server.py             FastAPI application
├── legacy/                   Historical experiments; not the current app
├── models/                   Local MediaPipe and ONNX model files
├── runs/                     Generated analysis results
├── scripts/                  Optional manual support utilities
├── tests/                    Existing automated tests
├── .env.example               Gemini environment template
├── pyproject.toml             Python package and dependency configuration
└── README.md                  Setup and use instructions
```

## 10. Dependencies and local resources

The package declares Python `>=3.10,<3.13`, so use Python 3.10, 3.11, or 3.12. The `all` extra installs MediaPipe, ONNX Runtime, FastAPI/Uvicorn, and development/testing tools in addition to core dependencies such as OpenCV, NumPy, Pydantic, PyYAML, Jinja2, Typer, and Rich.

The model files were present during source inspection:

- `models/face_landmarker.task` for MediaPipe face landmarks.
- `models/yolo11s.onnx` and `models/driver-objects.onnx` for ONNX object detection. The balanced profile refers to `yolo11s.onnx`; the phone-demo profile refers to `driver-objects.onnx`.
- `models/driver-objects.labels` for object class names.
- A `models/yolo11s.pt` file is also present, but the maintained runtime code constructs an ONNX Runtime detector, so the `.pt` file is not the path used by these profiles.

The Haar cascade fallback files are bundled in `driver_safety/vision/assets/haar-cascades/`. Haar detection approximates facial landmarks and is a weak fallback for eye closure and yawning. For the intended landmark-based features, install the declared MediaPipe dependency and keep the task model at the configured path. Phone detection requires ONNX Runtime and one of the configured ONNX files plus its labels. This inspection did not download or install anything.

The current application does not use a microphone, heart-rate sensor, vehicle telemetry, a database, or a trained driving-style classifier. References to those capabilities in `legacy/README-original.md` describe an earlier project concept, not the maintained application.

## 11. Run it on Windows with VS Code and PowerShell

Open the `ai-driver-safety` folder in VS Code. In its integrated terminal, select PowerShell and check that the terminal is in the project root. Replace the example path if your folder is elsewhere.

### Install packages once

```powershell
Set-Location "C:\Users\ADITYA\Desktop\DriverSafety\ai-driver-safety"
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
```

Use a Python 3.10, 3.11, or 3.12 launcher (for example, change `-3.12` to `-3.11` if that is what is installed). If an appropriate virtual environment already exists, activate it instead of creating over it. If PowerShell blocks activation, follow the local Windows policy or activate the environment from VS Code's Python interpreter selector. The source code does not need a Node.js install or frontend package installation.

### Start the browser application

In the same activated PowerShell terminal, from the project root:

```powershell
ai-driver-safety serve --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in a browser. The browser UI and Python backend are served by this same command; no separate frontend terminal is required. Select **Video footage** to analyze a saved clip or **Live webcam** and then start the camera. Keep this terminal running during the session.

### Run recorded video from the command line

Put a clip in `data\input\` or use any existing supported video path. Then run:

```powershell
ai-driver-safety analyze --video data\input\your-video.mp4 --config configs\default.yaml --out runs\your-video
```

Replace `your-video.mp4` with the actual file name. The report artifacts will be written under `runs\your-video\`.

### Run the command-line webcam monitor

```powershell
ai-driver-safety run --source webcam --config configs\default.yaml
```

This opens the OpenCV camera window. Press **Q** to stop it. To use the browser dashboard instead, run the `serve` command and use Live webcam mode; do not start both webcam modes at once if they would compete for the same camera.

### Prepare Gemini when desired

The `.env.example` file shows the setting names. If `.env` does not already exist, copy the template and edit it locally:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set `GEMINI_API_KEY` to your own key. Keep `.env` private; it is excluded by `.gitignore`. Restart the web server after changing it. Gemini analysis also requires internet access. The rest of the monitoring application does not require Gemini.

### Check that it is working

1. Confirm the terminal reports the server address without a startup error.
2. Open `http://127.0.0.1:8000` and enter the application.
3. In webcam mode, allow camera access and check that the annotated feed, five signal bars, risk score, and moving history graph update.
4. In video mode, select a readable video and confirm the results page offers the annotated clip and reports.
5. Check the console for explicit errors if a model, camera, audio device, or Gemini request is unavailable. A Gemini failure should not prevent local detections.

## 12. Limitations and responsible claims

- Detection depends on camera placement, lighting, face visibility, glasses, motion, and model quality. A missing or obstructed face can reduce measurement quality.
- Thresholds are configurable heuristics. This application has not been presented as a certified, validated automotive safety product.
- Phone inference is sampled less frequently than face processing to preserve responsiveness. A brief phone appearance between sampled frames may be missed, and an object detection does not prove how the phone is being used.
- A score is an engineering indicator derived from the implemented weights and rules. It is not a calibrated probability of a crash or a medical assessment.
- The application does not control a vehicle, measure speed or braking, identify a driver, contact emergency services, or make decisions about transferring vehicle control.
- Browser audio depends on local browser playback permissions and the configured audio files. Gemini analysis depends on network availability, API key validity, model availability, and service limits.
- The user's reported 30–35 FPS with phone detection active is an observed local result, not a benchmark across computers, cameras, or configurations.

These boundaries help describe the work accurately. A good judge-facing claim is that the project demonstrates a local, multimodal-in-the-vision-sense driver-monitoring workflow with temporal risk scoring and alerts. It does not currently combine vision with audio input, biometrics, or vehicle sensors.

## 13. One-minute presentation script

> Driver Safety is a Python-based driver-monitoring prototype for recorded video and a live webcam. It looks for five visual signals: eye closure, drowsiness, yawning, distraction, and phone use. Facial landmarks provide the eye, mouth, head-direction, and gaze measurements, while a local ONNX model checks sampled frames for a phone. The system combines those signals over time into a 0-to-100 risk score, shows the score and its history, and can play local warnings when risk behavior persists. After a session, it can export an annotated video and structured reports. Gemini is optional and analyzes only the session summary, not the camera footage. I designed it as a research and demonstration prototype, so it does not control a car or replace a certified safety system.

## 14. Suggested live demonstration

1. Start the local web server and show that the dashboard opens at `http://127.0.0.1:8000`.
2. Point out the five monitored signals and explain that the phone detector is part of the combined system.
3. Start the webcam and show the annotated feed, signal bars, risk level, and continuously updating history graph.
4. Demonstrate a safe, controlled behavior change from a stationary position, such as briefly looking away, and show how the distraction signal and risk history respond. Avoid demonstrating unsafe behavior in a moving vehicle.
5. Show the local warning behavior if it triggers, then show how the score falls as the signal clears.
6. If time permits, analyze a short prerecorded clip and show the annotated output and report artifacts.
7. Explain that Gemini is optional and requires internet access; local detection and immediate alerts do not rely on it.

## 15. Questions judges may ask

**Why combine several signals?**

Each signal describes only one visual cue. The risk engine can raise the overall score when multiple cues occur together and when a cue persists, while smoothing the score to make changes easier to interpret.

**Does it send video to Gemini?**

No. The integration sends structured session measurements and event summaries. It does not send the video, webcam images, facial landmarks, or source path.

**Does the system work without the internet?**

Local camera/video analysis and immediate local alerts are designed to run without Gemini. The optional written AI analysis needs internet access and a valid key.

**How did you keep phone detection from slowing the webcam?**

The phone model runs in a background worker and is sampled at a reduced rate. The user has observed approximately 30–35 FPS on their current setup with phone detection active; results will vary by hardware and camera.

**Is it ready to be installed in a real car?**

No. It is a research and demonstration prototype. It has not been validated or certified for automotive use, and it cannot control the vehicle.

**What would you improve next?**

Evaluate the detector on representative, consented recordings; measure false positives and missed detections; test across lighting, glasses, camera positions, and device performance; make alert accessibility and recovery behavior more configurable; and preserve the privacy-first local-processing design. These are proposed next steps, not completed validation.

## 16. Accurate summary for judges

The project is a local Python computer-vision application with a browser dashboard. It supports webcam and recorded-video inputs, uses facial landmarks and an ONNX phone detector, fuses five visual behavior signals into a temporal risk score, provides local alerts and a live risk history, exports session reports, and offers optional Gemini analysis of session JSON. It is a working demonstration according to the project owner's reported use, but no new test or benchmark was run while preparing this guide. It should be presented as a prototype and not as a certified automotive safety product.
