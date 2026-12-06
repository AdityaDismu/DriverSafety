from __future__ import annotations

import os
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any

import cv2

from driver_safety.core.models import FramePacket


class VideoFrameSource:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Video not found: {self.path}")
        self.capture = cv2.VideoCapture(str(self.path))
        if not self.capture.isOpened():
            raise RuntimeError(f"Unable to open video: {self.path}")
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0) or 24.0
        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    def __iter__(self) -> VideoFrameSource:
        return self

    def __next__(self) -> FramePacket:
        ok, frame = self.capture.read()
        if not ok:
            self.close()
            raise StopIteration
        frame_index = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        timestamp = frame_index / self.fps
        return FramePacket(
            frame=frame,
            timestamp=timestamp,
            frame_index=frame_index,
            source_id=str(self.path),
            fps=self.fps,
        )

    def close(self) -> None:
        self.capture.release()


class WebcamFrameSource:
    def __init__(self, index: int = 0) -> None:
        self.index = index
        if os.name == "nt":
            self.capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if not self.capture.isOpened():
                self.capture.release()
                self.capture = cv2.VideoCapture(index)
        else:
            self.capture = cv2.VideoCapture(index)
        if not self.capture.isOpened():
            raise RuntimeError(f"Unable to open webcam index {index}")
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.started = monotonic()
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0) or 24.0
        self.frame_index = 0
        self._sequence = 0
        self._last_sequence = 0
        self._latest: tuple[int, float, Any] | None = None
        self._lock = Lock()
        self._frame_ready = Event()
        self._stop_reader = Event()
        self._closed = False
        self._reader = Thread(target=self._read_latest_frame, name="webcam-capture", daemon=True)
        self._reader.start()

    def __iter__(self) -> WebcamFrameSource:
        return self

    def __next__(self) -> FramePacket:
        while not self._stop_reader.is_set():
            if not self._frame_ready.wait(timeout=2.0):
                self.close()
                raise StopIteration
            with self._lock:
                latest = self._latest
                if latest is not None and latest[0] != self._last_sequence:
                    sequence, timestamp, frame = latest
                    self._last_sequence = sequence
                    self._frame_ready.clear()
                    frame_index = self.frame_index
                    self.frame_index += 1
                    return FramePacket(
                        frame=frame,
                        timestamp=timestamp,
                        frame_index=frame_index,
                        source_id=f"webcam:{self.index}",
                        fps=self.fps,
                    )
                self._frame_ready.clear()
        if self._stop_reader.is_set():
            self.close()
            raise StopIteration

    def _read_latest_frame(self) -> None:
        while not self._stop_reader.is_set():
            ok, frame = self.capture.read()
            if not ok:
                self._stop_reader.set()
                self._frame_ready.set()
                return
            with self._lock:
                self._sequence += 1
                self._latest = (self._sequence, monotonic() - self.started, frame)
            self._frame_ready.set()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_reader.set()
        self.capture.release()
        self._frame_ready.set()
        if self._reader.is_alive():
            self._reader.join(timeout=1.0)
