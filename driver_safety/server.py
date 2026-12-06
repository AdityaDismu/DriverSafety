from __future__ import annotations

import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from secrets import token_urlsafe
from time import monotonic
from urllib.parse import unquote
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from driver_safety.config import DriverSafetyConfig, load_config
from driver_safety.core.models import FramePacket, ProcessedFrame
from driver_safety.io.overlay import draw_overlay
from driver_safety.io.sources import WebcamFrameSource
from driver_safety.runtime.runner import analyze_video
from driver_safety.runtime.phone_camera import PhoneCameraSession
from driver_safety.services.gemini_analyst import GeminiAnalysisError, analyze_session
from driver_safety.vision.object_detector import BackgroundObjectDetector
from driver_safety.vision.pipeline import DriverSafetyPipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_ROOT = Path(__file__).resolve().parent / "web"
AUDIO_ROOT = Path(__file__).resolve().parent / "assets" / "audio"
RUNS_ROOT = (
    Path(os.environ["AWAREX_RUNS_DIR"])
    if os.environ.get("AWAREX_RUNS_DIR")
    else Path("/tmp/awarex-runs")
    if os.environ.get("VERCEL")
    else PROJECT_ROOT / "runs"
)
RUNS_ROOT.mkdir(parents=True, exist_ok=True)

CONFIG_PROFILES = {
    "default": "configs/default.yaml",
    "edge-cpu": "configs/edge-cpu.yaml",
    "night-driving": "configs/night-driving.yaml",
    "phone-demo": "configs/phone-demo.yaml",
}
VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm"}
MAX_UPLOAD_BYTES = 1_000_000_000
MAX_AI_ANALYSIS_BYTES = 1_500_000
MAX_PHONE_FRAME_BYTES = 1_500_000
PHONE_SESSION_TTL_SECONDS = 20 * 60

app = FastAPI(title="AI Driver Safety")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

executor = ThreadPoolExecutor(max_workers=2)
phone_sessions: dict[str, PhoneCameraSession] = {}
app.mount("/runs", StaticFiles(directory=RUNS_ROOT), name="runs")
app.mount("/audio", StaticFiles(directory=AUDIO_ROOT), name="audio")


def _next_webcam_frame(source: WebcamFrameSource) -> FramePacket | None:
    try:
        return next(source)
    except StopIteration:
        return None


def _load_profile(name: str) -> DriverSafetyConfig:
    try:
        config_path = CONFIG_PROFILES[name]
    except KeyError as exc:
        raise HTTPException(status_code=400, detail="Unknown configuration profile.") from exc
    config = load_config(PROJECT_ROOT / config_path)
    config.vision.face_landmarker_model = str(PROJECT_ROOT / config.vision.face_landmarker_model)
    config.object_detector.model_path = str(PROJECT_ROOT / config.object_detector.model_path)
    config.object_detector.labels_path = str(PROJECT_ROOT / config.object_detector.labels_path)
    return config


def _enable_phone_detection(config: DriverSafetyConfig) -> None:
    """Ensure every interface profile includes the bundled phone detector."""
    config.object_detector.enabled = True
    if config.object_detector.provider == "none":
        config.object_detector.provider = "onnx"
        config.object_detector.model_path = str(PROJECT_ROOT / "models/yolo11s.onnx")
        config.object_detector.labels_path = str(PROJECT_ROOT / "models/driver-objects.labels")


@app.get("/", response_class=FileResponse)
async def home() -> FileResponse:
    return FileResponse(WEB_ROOT / "index.html", media_type="text/html")


@app.get("/analysis", response_class=FileResponse)
async def analysis_page() -> FileResponse:
    return FileResponse(WEB_ROOT / "analysis.html", media_type="text/html")


@app.get("/phone-camera", response_class=FileResponse)
async def phone_camera_page() -> FileResponse:
    return FileResponse(WEB_ROOT / "phone-camera.html", media_type="text/html")


def _make_phone_session(token: str, profile: str) -> PhoneCameraSession:
    config = _load_profile(profile)
    _enable_phone_detection(config)
    # Sample the asynchronous phone detector every two face-processing steps.
    # Keeping this stride aligned avoids accidental extra delays from the face stride.
    object_stride = max(1, config.vision.process_every_n_frames) * 2
    pipeline = DriverSafetyPipeline(config, object_frame_stride=object_stride)
    background_detector = BackgroundObjectDetector(pipeline.object_detector)
    pipeline.object_detector = background_detector
    return PhoneCameraSession(token, pipeline, background_detector)


async def _close_phone_session(session: PhoneCameraSession) -> None:
    for websocket in (session.sender, session.viewer):
        if websocket is not None:
            try:
                await websocket.close(code=1000)
            except RuntimeError:
                pass
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(executor, session.close)


def _phone_frame(session: PhoneCameraSession, encoded: bytes, timestamp: float, index: int):
    with session.processing_lock:
        return _process_phone_frame(session, encoded, timestamp, index)


def _process_phone_frame(session: PhoneCameraSession, encoded: bytes, timestamp: float, index: int):
    if len(encoded) > MAX_PHONE_FRAME_BYTES:
        return None
    frame = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[1] > 1280 or frame.shape[0] > 960:
        return None
    packet = FramePacket(
        frame=frame,
        timestamp=timestamp,
        frame_index=index,
        source_id="phone-camera",
        fps=30.0,
    )
    process_stride = max(1, session.pipeline.config.vision.process_every_n_frames)
    if session.last_processed is None or index % process_stride == 0:
        session.last_processed = session.pipeline.process_frame(packet)
        processed_now = True
    else:
        session.last_processed.packet = packet
        processed_now = False
    annotated = draw_overlay(session.last_processed)
    ok, buffer = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
    if not ok:
        return None
    metadata = None
    if processed_now:
        result = session.last_processed
        risk = result.risk_assessment
        metadata = {
            "state": result.state.value,
            "risk_score": result.risk_score,
            "signals": result.signals,
            "events": [event.to_dict() for event in result.events],
            "risk_indicator": {
                "score": risk.score,
                "level": risk.level,
                "factors": risk.factors,
                "timestamp": timestamp,
            }
            if risk is not None
            else None,
        }
    return metadata, buffer.tobytes()


@app.post("/api/phone-session")
async def create_phone_session(request: Request, profile: str = "default") -> dict[str, str]:
    if request.url.scheme != "https":
        raise HTTPException(
            status_code=400,
            detail="Phone camera pairing requires opening AWAREX over HTTPS using the laptop's network address.",
        )
    host = request.url.netloc
    if host.lower().startswith(("localhost", "127.0.0.1")):
        raise HTTPException(
            status_code=400,
            detail="Open AWAREX on the laptop using its network IP address before creating the phone QR code.",
        )
    loop = asyncio.get_running_loop()
    expired = [
        key
        for key, value in phone_sessions.items()
        if monotonic() - value.created_at > PHONE_SESSION_TTL_SECONDS
    ]
    for key in expired:
        old = phone_sessions.pop(key)
        await _close_phone_session(old)
    token = token_urlsafe(24)
    try:
        session = await loop.run_in_executor(executor, _make_phone_session, token, profile)
    except (HTTPException, FileNotFoundError, RuntimeError) as exc:
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
        raise HTTPException(status_code=400, detail=detail) from exc
    phone_sessions[token] = session
    phone_url = f"{request.url.scheme}://{host}/phone-camera?token={token}"
    try:
        import qrcode
    except ImportError as exc:
        phone_sessions.pop(token, None)
        await loop.run_in_executor(executor, session.close)
        raise HTTPException(
            status_code=503,
            detail="QR support is missing. Reinstall the project with its web extra, then try again.",
        ) from exc
    code = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=1,
        border=2,
    )
    code.add_data(phone_url)
    code.make(fit=True)
    matrix = code.get_matrix()
    size = len(matrix)
    path = " ".join(
        f"M{x},{y}h1v1h-1z"
        for y, row in enumerate(matrix)
        for x, dark in enumerate(row)
        if dark
    )
    qr_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'shape-rendering="crispEdges"><rect width="100%" height="100%" fill="white"/>'
        f'<path d="{path}" fill="#203527"/></svg>'
    )
    return {"token": token, "phone_url": phone_url, "qr_svg": qr_svg}


@app.delete("/api/phone-session/{token}")
async def delete_phone_session(token: str) -> dict[str, str]:
    session = phone_sessions.pop(token, None)
    if session is not None:
        await _close_phone_session(session)
    return {"status": "closed"}


@app.websocket("/ws/phone-camera/{token}")
async def phone_camera_sender(websocket: WebSocket, token: str) -> None:
    session = phone_sessions.get(token)
    if session is None:
        await websocket.close(code=4404)
        return
    await websocket.accept()
    session.sender = websocket
    loop = asyncio.get_running_loop()
    await websocket.send_json({"ready": True})

    # Keep socket reads independent from inference; one pending slot drops stale frames.
    frame_queue: asyncio.Queue[tuple[bytes, float, int] | None] = asyncio.Queue(maxsize=1)

    async def process_latest_frames() -> None:
        while True:
            item = await frame_queue.get()
            if item is None:
                return
            encoded, timestamp, index = item
            try:
                result = await loop.run_in_executor(
                    executor, _phone_frame, session, encoded, timestamp, index
                )
            except (cv2.error, RuntimeError, ValueError):
                result = None
            if result is None:
                continue
            metadata, image_bytes = result
            if session.viewer_queue.full():
                try:
                    session.viewer_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            session.viewer_queue.put_nowait((metadata, image_bytes))

    processor = asyncio.create_task(process_latest_frames())
    try:
        while True:
            encoded = await websocket.receive_bytes()
            if session.started_at is None:
                session.started_at = monotonic()
            timestamp = monotonic() - session.started_at
            index = session.frame_index
            session.frame_index += 1
            if len(encoded) > MAX_PHONE_FRAME_BYTES:
                continue
            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            frame_queue.put_nowait((encoded, timestamp, index))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        if frame_queue.full():
            try:
                frame_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        frame_queue.put_nowait(None)
        await processor
        if session.sender is websocket:
            session.sender = None
        if session.viewer_queue.full():
            try:
                session.viewer_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        session.viewer_queue.put_nowait(({"phone_disconnected": True}, None))


@app.websocket("/ws/phone-view/{token}")
async def phone_camera_viewer(websocket: WebSocket, token: str) -> None:
    session = phone_sessions.get(token)
    if session is None:
        await websocket.close(code=4404)
        return
    await websocket.accept()
    session.viewer = websocket
    try:
        await websocket.send_json({"waiting": True})
        while True:
            metadata, image_bytes = await session.viewer_queue.get()
            if metadata is not None:
                await websocket.send_json(metadata)
            if image_bytes is not None:
                await websocket.send_bytes(image_bytes)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        if session.viewer is websocket:
            session.viewer = None


@app.post("/api/analyze")
async def analyze_upload(request: Request, profile: str = "default") -> dict[str, object]:
    config = _load_profile(profile)
    _enable_phone_detection(config)
    supplied_name = unquote(request.headers.get("x-file-name", "video.mp4"))
    suffix = Path(supplied_name).suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(status_code=400, detail="Choose a supported video file.")

    run_id = uuid4().hex[:12]
    output_dir = RUNS_ROOT / "web" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    upload_path = output_dir / f"input{suffix}"
    total_bytes = 0
    try:
        with upload_path.open("wb") as destination:
            async for chunk in request.stream():
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video uploads are limited to 1 GB.")
                destination.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded video is empty.")

        loop = asyncio.get_running_loop()
        artifacts = await loop.run_in_executor(
            executor, analyze_video, upload_path, output_dir, config
        )
        summary_path = artifacts["summary"]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run_url = f"/runs/web/{run_id}"
        return {
            "run_id": run_id,
            "summary": summary,
            "artifacts": {
                name: f"{run_url}/{path.name}"
                for name, path in artifacts.items()
                if name in {"annotated_video", "html", "csv", "events", "summary"}
            },
        }
    finally:
        upload_path.unlink(missing_ok=True)


@app.post("/api/ai-analysis")
async def analyze_session_with_gemini(request: Request) -> dict[str, object]:
    body = await request.body()
    if len(body) > MAX_AI_ANALYSIS_BYTES:
        raise HTTPException(status_code=413, detail="The session summary is too large to analyze.")
    try:
        session_data = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="The session summary must be valid JSON.") from exc
    if not isinstance(session_data, dict):
        raise HTTPException(status_code=400, detail="The session summary must be a JSON object.")
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(executor, analyze_session, session_data)
    except GeminiAnalysisError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.websocket("/ws/webcam/{device_index}")
async def websocket_webcam(
    websocket: WebSocket,
    device_index: int = 0,
    profile: str = "default",
) -> None:
    await websocket.accept()
    try:
        config = _load_profile(profile)
    except HTTPException as exc:
        await websocket.send_json({"error": str(exc.detail)})
        await websocket.close()
        return
    try:
        source = WebcamFrameSource(device_index)
    except RuntimeError as exc:
        await websocket.send_json({"error": str(exc)})
        await websocket.close()
        return
    loop = asyncio.get_running_loop()
    # Keep phone detection active for every live session. Profiles that omit an
    # object model inherit the project's bundled ONNX phone detector.
    _enable_phone_detection(config)
    # The face model stays on the configured stride; phone inference is sampled
    # less often and runs in the background so it cannot stall camera rendering.
    object_stride = max(12, config.vision.process_every_n_frames * 4)
    try:
        pipeline = DriverSafetyPipeline(config, object_frame_stride=object_stride)
    except (FileNotFoundError, RuntimeError) as exc:
        await websocket.send_json({"error": str(exc)})
        await websocket.close()
        await loop.run_in_executor(executor, source.close)
        return
    background_detector: BackgroundObjectDetector | None = None
    background_detector = BackgroundObjectDetector(pipeline.object_detector)
    pipeline.object_detector = background_detector
    last_processed: ProcessedFrame | None = None

    try:
        while True:
            packet = await loop.run_in_executor(executor, _next_webcam_frame, source)
            if packet is None:
                await websocket.send_json({"error": "Camera stopped returning frames."})
                break

            process_stride = max(1, config.vision.process_every_n_frames)
            if last_processed is None or packet.frame_index % process_stride == 0:
                last_processed = await loop.run_in_executor(
                    executor, pipeline.process_frame, packet
                )
                processed_now = True
            else:
                last_processed.packet = packet
                processed_now = False

            assert last_processed is not None

            annotated = draw_overlay(last_processed)
            success, buffer = cv2.imencode(
                ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 65]
            )
            if success:
                if processed_now:
                    risk_assessment = last_processed.risk_assessment
                    await websocket.send_json(
                        {
                            "state": last_processed.state.value,
                            "risk_score": last_processed.risk_score,
                            "signals": last_processed.signals,
                            "events": [event.to_dict() for event in last_processed.events],
                            "risk_indicator": {
                                "score": risk_assessment.score,
                                "level": risk_assessment.level,
                                "factors": risk_assessment.factors,
                                "timestamp": packet.timestamp,
                            }
                            if risk_assessment is not None
                            else None,
                        }
                    )
                await websocket.send_bytes(buffer.tobytes())
    except WebSocketDisconnect:
        pass
    finally:
        await loop.run_in_executor(executor, source.close)
        if background_detector is not None:
            await loop.run_in_executor(executor, background_detector.close)
