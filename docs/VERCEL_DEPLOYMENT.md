# Vercel deployment preparation

This repository includes a Vercel FastAPI entry point and production dependency manifest. Vercel can build the Python web app and serve it at an HTTPS URL without a laptop IP or local TLS certificate.

## Before importing the GitHub repository

The detector weights are required at runtime, but `models/` is deliberately ignored by Git. The Vercel deployment will **not** receive files that are only on your computer. The configured profiles need:

- `models/face_landmarker.task`
- `models/yolo11s.onnx`
- `models/driver-objects.onnx`
- `models/driver-objects.labels`

Do not commit model weights to the public repository until you have reviewed their license and decided they should be public. The Vercel configuration includes `models/**` if the files are intentionally added to the Git deployment, but it does not bypass `.gitignore` or upload files from the local computer. A private model store and runtime loader have not been configured in this project.

## Vercel Hobby limits and current app behavior

The Vercel function is configured for the Hobby maximum request duration of 300 seconds. That is a hard ceiling for an individual request/WebSocket connection; a long session can disconnect when it is reached. The app's phone pairing currently keeps session objects in process memory while using separate HTTP and WebSocket connections. Vercel may route separate connections to different function instances, so phone pairing is not guaranteed to work reliably until session coordination is moved to shared storage. The current laptop webcam WebSocket opens a camera on the server with OpenCV; a hosted server has no camera attached to your laptop. Hosted laptop webcam use therefore needs browser-side camera capture and frame streaming.

Recorded-video analysis writes result files under `runs/` locally and serves them through `/runs`. Vercel function storage is temporary and not shared between instances, so persistence and retrieval of generated result files also need a shared object store for reliable hosted use. The function has no access to the judge's local video path; the browser must upload a video. Large uploads and long analyses need to be checked against Vercel's request and duration limits.

These limits are independent of whether the Hobby plan costs $0. The scaffold prepares FastAPI routing and dependencies; it does not claim that the complete live-camera and recorded-analysis flow has been verified on Vercel.

## Deployment steps

1. Push the repository, including `app.py`, `requirements.txt`, `vercel.json`, and the code changes, to GitHub.
2. Sign in to Vercel with GitHub and import the repository. Keep the project root as the repository root.
3. Select the **Hobby** plan and a single deployment region. The project requires Python `>=3.10,<3.13`; Vercel's Python 3.12 runtime matches that range.
4. Leave the build and output directory settings at their detected defaults. Vercel reads the Python dependencies from `requirements.txt` and uses `app.py` as the FastAPI application entry point.
5. If Gemini analysis is desired, add `GEMINI_API_KEY` in Vercel's Project Settings → Environment Variables. This is optional; do not commit the key.
6. Deploy and open the generated `https://<project-name>.vercel.app` URL. HTTPS is provided by Vercel, so local mkcert files and Wi-Fi IP addresses are not used.
7. Check Vercel's build and function logs. The landing page may load without the model files, but detection cannot initialize until the required weights are available to the deployment.

## Deployment verification still required

After deployment, verify model loading, a small recorded-video upload, generated artifact access, and a short live session. Test phone pairing from a phone browser separately; it has the multi-instance state limitation described above. Do not use a judge demo until these checks pass. Function usage on the Hobby plan is capped; review Vercel's current plan limits before a presentation.
