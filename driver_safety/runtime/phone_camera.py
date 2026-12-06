from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic

from driver_safety.core.models import ProcessedFrame
from driver_safety.vision.object_detector import BackgroundObjectDetector
from driver_safety.vision.pipeline import DriverSafetyPipeline
from fastapi import WebSocket


@dataclass(slots=True)
class PhoneCameraSession:
    token: str
    pipeline: DriverSafetyPipeline
    background_detector: BackgroundObjectDetector
    created_at: float = field(default_factory=monotonic)
    started_at: float | None = None
    frame_index: int = 0
    last_processed: ProcessedFrame | None = None
    viewer_queue: asyncio.Queue[tuple[dict[str, object] | None, bytes | None]] = field(
        default_factory=lambda: asyncio.Queue(maxsize=1)
    )
    sender: WebSocket | None = None
    viewer: WebSocket | None = None
    processing_lock: Lock = field(default_factory=Lock)

    def close(self) -> None:
        with self.processing_lock:
            self.background_detector.close()

