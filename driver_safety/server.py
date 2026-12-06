from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote
from uuid import uuid4

import cv2
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from driver_safety.config import DriverSafetyConfig, load_config
from driver_safety.core.models import FramePacket, ProcessedFrame
from driver_safety.io.overlay import draw_overlay
from driver_safety.io.sources import WebcamFrameSource
from driver_safety.runtime.runner import analyze_video
from driver_safety.services.gemini_analyst import GeminiAnalysisError, analyze_session
from driver_safety.vision.object_detector import BackgroundObjectDetector
from driver_safety.vision.pipeline import DriverSafetyPipeline

PROJECT_ROOT = Path.cwd()
WEB_ROOT = Path(__file__).resolve().parent / "web"
AUDIO_ROOT = Path(__file__).resolve().parent / "assets" / "audio"
RUNS_ROOT = PROJECT_ROOT / "runs"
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

app = FastAPI(title="AI Driver Safety")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

executor = ThreadPoolExecutor(max_workers=2)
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
    return load_config(config_path)


def _enable_phone_detection(config: DriverSafetyConfig) -> None:
    """Ensure every interface profile includes the bundled phone detector."""
    config.object_detector.enabled = True
    if config.object_detector.provider == "none":
        config.object_detector.provider = "onnx"
        config.object_detector.model_path = "models/yolo11s.onnx"
        config.object_detector.labels_path = "models/driver-objects.labels"


@app.get("/", response_class=FileResponse)
async def home() -> FileResponse:
    return FileResponse(WEB_ROOT / "index.html", media_type="text/html")


@app.get("/analysis", response_class=FileResponse)
async def analysis_page() -> FileResponse:
    return FileResponse(WEB_ROOT / "analysis.html", media_type="text/html")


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
