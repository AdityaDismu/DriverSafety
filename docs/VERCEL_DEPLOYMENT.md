# Vercel deployment preparation

This repository includes a Vercel FastAPI entry point and production dependency manifest. Vercel can build the Python web app and serve it at an HTTPS URL without a laptop IP or local TLS certificate.

## Included model files

The required inference files are now allowed through `.gitignore`, so they will be included when you push the project. These model files become public with the GitHub repository, as requested:

- `models/face_landmarker.task`
- `models/yolo11s.onnx`
- `models/driver-objects.onnx`
- `models/driver-objects.labels`

The training checkpoint `models/yolo11s.pt` remains ignored because runtime inference uses ONNX. The Vercel configuration includes `models/**` in the function bundle.

## Vercel Hobby limits and current app behavior

The Vercel function is configured for the Hobby maximum request/WebSocket duration of 300 seconds. A live camera connection will therefore disconnect after at most five minutes, and a recorded analysis must upload, process, and return its results within the same window. Vercel's Hobby function has 2 GB memory and 1 vCPU, so hosted FPS and total usage may be lower than local performance. Python function bundles also have a 500 MB uncompressed size ceiling; dependency installation and the model-inclusive build must fit within it.

Hosted **Live Webcam** captures video in the visitor's browser and streams frames to AWAREX over one WebSocket. Hosted recorded-video analysis streams the selected file over one WebSocket and returns the annotated video, HTML report, CSV, and events through that same connection. This avoids the regular serverless HTTP body limit and temporary-file links. WebSockets require Fluid Compute; on older Vercel projects enable it under **Project Settings → Functions**, then redeploy.

Phone pairing uses a free Upstash Redis REST database to share the session and latest annotated frame across the phone and dashboard WebSocket instances. The detector itself remains in the phone sender connection. The relay publishes sampled frames at about 10 FPS to limit free-tier usage. Create one Upstash Redis database and configure both credentials below; phone pairing will return a clear setup error until they are set.

## Deployment steps

1. Push the repository to GitHub. Confirm that the four required files listed above appear in the commit; do not add `models/yolo11s.pt`.
2. Create a free Upstash Redis database. Copy its **REST URL** and **REST token** from the database's Connect panel.
3. In Vercel, choose **Add New → Project** and import the GitHub repository. Keep the project root at the repository root and choose the **Hobby** plan.
4. In **Project Settings → Environment Variables**, add `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN` with the values from Upstash. Add `GEMINI_API_KEY` only if you want optional Gemini reports. Do not put secrets in GitHub.
5. Leave the detected FastAPI framework, install command, and build/output settings at their defaults. The repository pins Python 3.12 and declares all required runtime dependencies in `pyproject.toml`.
6. Click **Deploy**. Vercel provides the public `https://<project-name>.vercel.app` address and HTTPS automatically; local mkcert files and Wi-Fi IP addresses are not used.
7. After deployment, open the site, try a short compressed video, test the browser webcam, then pair a phone with the displayed QR code. Check the Vercel function logs if a detector fails to initialize. Keep a live presentation under five minutes or reconnect before the limit.

## Deployment verification still required

After deployment, verify model loading, a small recorded-video upload, receipt of the returned artifacts, browser webcam, and a phone-paired session. Keep the demo session under five minutes and use a short clip so analysis completes within the function limit. The model and dependency bundle size must also pass Vercel's Python function size limit. Vercel and Upstash free plans have monthly usage limits; check their current dashboards before a presentation.
