from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from driver_safety.core.models import DriverState, ProcessedFrame

Array = NDArray[Any]

STATE_COLORS = {
    DriverState.ATTENTIVE: (76, 190, 118),
    DriverState.EYES_CLOSED: (36, 174, 222),
    DriverState.DROWSY: (38, 64, 230),
    DriverState.YAWNING: (36, 174, 222),
    DriverState.DISTRACTED: (42, 42, 238),
    DriverState.PHONE_USE: (42, 42, 238),
}

class AnnotatedVideoWriter:
    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"avc1")  # type: ignore[attr-defined]
        self.writer = cv2.VideoWriter(str(self.path), fourcc, fps, size)
        if not self.writer.isOpened():
            raise RuntimeError(f"Unable to open video writer: {self.path}")

    def write(self, frame: Array) -> None:
        self.writer.write(frame)

    def close(self) -> None:
        self.writer.release()


def draw_overlay(processed: ProcessedFrame) -> Array:
    frame = processed.packet.frame.copy()
    h, w = frame.shape[:2]
    layout_scale = min(1.4, w / 580.0, h / 260.0)
    text_scale = min(1.4, max(0.8, w / 460.0))

    def px(value: int) -> int:
        return max(1, int(round(value * layout_scale)))

    state_color = STATE_COLORS.get(processed.state, (255, 255, 255))
    _draw_panel(frame, px(12), px(12), px(318), px(166), alpha=0.84)
    cv2.putText(
        frame,
        processed.state.value.replace("_", " ").upper(),
        (px(28), px(70)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62 * text_scale,
        state_color,
        px(2),
        cv2.LINE_AA,
    )
    risk = processed.risk_assessment
    risk_text = (
        f"Driver risk {risk.score:02d}/100 {risk.level}"
        if risk is not None
        else f"Risk {processed.risk_score:.2f}"
    )
    cv2.putText(
        frame,
        risk_text,
        (px(28), px(112)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58 * text_scale,
        (245, 248, 246),
        px(1),
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Processing time {processed.latency_ms:.1f} ms",
        (px(28), px(145)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43 * text_scale,
        (205, 215, 210),
        px(1),
        cv2.LINE_AA,
    )
    if processed.face_bbox:
        x, y, bw, bh = processed.face_bbox
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), state_color, px(2))
    for point in processed.landmarks[:: max(1, len(processed.landmarks) // 36 or 1)]:
        cv2.circle(frame, (int(point[0]), int(point[1])), px(2), (110, 224, 255), -1)
    for obj in processed.objects:
        x, y, bw, bh = obj["bbox"]
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (55, 65, 235), px(2))
        cv2.putText(
            frame,
            str(obj["label"]),
            (x, max(px(20), y - px(8))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5 * text_scale,
            (70, 90, 255),
            px(2),
            cv2.LINE_AA,
        )
    _draw_signal_bars(frame, processed, w, h)
    for idx, event in enumerate(processed.events[:3]):
        y = h - px(90) + idx * px(27)
        cv2.putText(
            frame,
            event.message,
            (px(24), y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48 * text_scale,
            (255, 255, 255),
            px(1),
            cv2.LINE_AA,
        )
    return cast(Array, frame)


def _draw_panel(frame: Array, x: int, y: int, w: int, h: int, *, alpha: float) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (18, 22, 23), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def _draw_signal_bars(frame: Array, processed: ProcessedFrame, width: int, height: int) -> None:
    labels = ["eyes_closed", "drowsy", "yawning", "distracted", "phone_use"]
    scale = min(1.4, width / 580.0, height / 260.0)

    def px(value: int) -> int:
        return max(1, int(round(value * scale)))

    compact = width < 380
    text_scale = min(1.4, max(0.65 if compact else 0.8, width / (520.0 if compact else 460.0)))
    panel_x = max(0, width - px(238))
    start_x = panel_x + px(12)
    start_y = px(24)
    _draw_panel(frame, panel_x, px(12), px(226), px(168), alpha=0.82)
    for idx, label in enumerate(labels):
        value = min(1.0, max(0.0, processed.signals.get(label, 0.0)))
        y = start_y + idx * px(28)
        cv2.putText(
            frame,
            label.replace("_", " "),
            (start_x, y + px(18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42 * text_scale,
            (250, 252, 250),
            px(1),
            cv2.LINE_AA,
        )
        # Portrait phone frames can be only ~270px wide after hosted
        # downscaling. Reserve enough room for the full label before drawing
        # the bar, and reduce the bar width so the percentage stays in-frame.
        bar_x = start_x + px(110 if compact else 100)
        bar_width = px(56 if compact else 68)
        bar_height = px(13)
        cv2.rectangle(frame, (bar_x, y + px(3)), (bar_x + bar_width, y + px(3) + bar_height), (60, 66, 68), -1)
        cv2.rectangle(
            frame,
            (bar_x, y + px(3)),
            (bar_x + int(bar_width * value), y + px(3) + bar_height),
            _signal_color(label, value),
            -1,
        )
        cv2.putText(
            frame,
            f"{round(value * 100):d}%",
            (bar_x + bar_width + px(4 if compact else 7), y + px(18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39 * text_scale,
            (250, 252, 250),
            px(1),
            cv2.LINE_AA,
        )


def _signal_color(label: str, value: float) -> tuple[int, int, int]:
    if value < 0.45:
        return (62, 197, 124)
    if label == "distracted":
        return (42, 42, 238)
    return (46, 167, 235)
