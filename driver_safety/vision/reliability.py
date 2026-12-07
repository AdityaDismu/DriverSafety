from __future__ import annotations

from typing import Any

import numpy as np

from driver_safety.core.models import FramePacket
from driver_safety.vision.landmarks import FaceObservation


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return min(high, max(low, float(value)))


class MonitoringReliabilityEngine:
    """Estimate whether each measurement is currently observable and trustworthy.

    Image quality is sampled at low resolution so reliability reporting does not add
    full-frame image passes to the real-time inference path.
    """

    def __init__(self) -> None:
        self._previous_landmarks: dict[str, list[tuple[float, float]]] = {}
        self._stability: dict[str, float] = {}

    def assess(
        self,
        packet: FramePacket,
        face: FaceObservation | None,
        signals: dict[str, float],
        *,
        phone_detector_enabled: bool,
        phone_detection_confidence: float | None,
    ) -> dict[str, Any]:
        height, width = packet.frame.shape[:2]
        lighting, clarity, lighting_reason, clarity_reason = self._image_quality(packet.frame)
        image_quality = min(lighting, clarity)
        source_type = self._source_type(packet.source_id)

        if face is None:
            self._previous_landmarks.clear()
            self._stability.clear()
            phone_confidence = image_quality if phone_detector_enabled else None
            behavior = {
                "eye_closure": None,
                "yawning": None,
                "distraction": None,
                "phone_usage": round(phone_confidence, 1) if phone_confidence is not None else None,
            }
            overall = round((phone_confidence or 0.0) / 5.0, 1)
            reasons = ["No face landmarks detected; facial measurements unavailable"]
            reasons.extend(reason for reason in (lighting_reason, clarity_reason) if reason)
            return {
                "status": "UNAVAILABLE",
                "source_type": source_type,
                "camera_status": "FRAME RECEIVED",
                "face_visible": False,
                "face_visibility": 0.0,
                "eye_tracking_confidence": None,
                "mouth_tracking_confidence": None,
                "lighting_quality": round(lighting, 1),
                "image_clarity": round(clarity, 1),
                "face_positioning": None,
                "behavior_confidence": behavior,
                "overall_confidence": overall,
                "reasons": reasons,
            }

        groups = face.landmarks
        eye_points = min(len(groups.get("left_eye", [])), len(groups.get("right_eye", [])))
        mouth_points = len(groups.get("mouth", []))
        pose_points = len(groups.get("pose", []))
        eye_completeness = _clamp(eye_points / 6.0)
        mouth_completeness = _clamp(mouth_points / 6.0)
        pose_completeness = _clamp(pose_points / 5.0)

        x, y, box_width, box_height = face.bbox
        area_ratio = max(0, box_width) * max(0, box_height) / max(1, width * height)
        center_x = (x + box_width / 2) / max(1, width)
        center_y = (y + box_height / 2) / max(1, height)
        center_offset = min(1.0, ((center_x - 0.5) ** 2 + (center_y - 0.5) ** 2) ** 0.5 / 0.5)
        center_score = 1.0 - center_offset
        if area_ratio < 0.035:
            size_score = _clamp(area_ratio / 0.035)
        elif area_ratio > 0.42:
            size_score = _clamp(0.42 / area_ratio)
        else:
            size_score = 1.0
        edge_gap = min(x, y, width - (x + box_width), height - (y + box_height))
        edge_score = _clamp(edge_gap / max(1.0, min(width, height) * 0.08))
        positioning = 100.0 * (0.55 * center_score + 0.30 * size_score + 0.15 * edge_score)

        stability_by_group = {
            name: self._landmark_stability(name, groups.get(name, []), face.bbox)
            for name in ("eyes", "mouth", "pose")
        }
        common_quality = (
            _clamp(face.confidence)
            * (image_quality / 100.0)
            * (positioning / 100.0)
        )
        eye_symmetry = 1.0
        ear_left, ear_right = signals.get("ear_left"), signals.get("ear_right")
        if ear_left is not None and ear_right is not None:
            ear_mean = max(0.04, (float(ear_left) + float(ear_right)) / 2.0)
            eye_symmetry = 1.0 - _clamp(abs(float(ear_left) - float(ear_right)) / ear_mean, 0, 0.5)
        eye_confidence = (
            100.0 * common_quality * eye_completeness * stability_by_group["eyes"] * eye_symmetry
            if eye_completeness > 0
            else None
        )
        mouth_confidence = (
            100.0 * common_quality * mouth_completeness * stability_by_group["mouth"]
            if mouth_completeness > 0
            else None
        )
        distraction_confidence = (
            100.0 * common_quality * pose_completeness * stability_by_group["pose"]
            if pose_completeness > 0
            else None
        )
        phone_confidence = None
        if phone_detector_enabled:
            model_confidence = (
                _clamp(phone_detection_confidence)
                if phone_detection_confidence is not None
                else 0.85
            )
            phone_confidence = 100.0 * (image_quality / 100.0) * model_confidence

        face_visibility = 100.0 * _clamp(face.confidence) * (
            0.4 * eye_completeness + 0.3 * mouth_completeness + 0.3 * pose_completeness
        ) * (0.6 + 0.4 * edge_score)
        behavior = {
            "eye_closure": self._rounded(eye_confidence),
            "yawning": self._rounded(mouth_confidence),
            "distraction": self._rounded(distraction_confidence),
            "phone_usage": self._rounded(phone_confidence),
        }
        confidence_values = [value for value in behavior.values() if value is not None]
        overall = sum(confidence_values) / max(1, len(confidence_values))

        reasons: list[str] = []
        for reason in (lighting_reason, clarity_reason):
            if reason:
                reasons.append(reason)
        if positioning < 60:
            reasons.append("Face is too small, off-center, or close to the frame edge")
        if min(stability_by_group.values()) < 0.58:
            reasons.append("Landmark positions are unstable across recent frames")
        if face.provider == "haar":
            reasons.append("Fallback face tracker is active; eye and mouth measurements are less precise")
        if eye_completeness < 1.0:
            reasons.append("One or both eyes have incomplete landmarks")
        if mouth_completeness < 1.0:
            reasons.append("Mouth landmarks are incomplete")

        status = "GOOD" if overall >= 72 and not reasons else "DEGRADED"
        return {
            "status": status,
            "source_type": source_type,
            "camera_status": "FRAME RECEIVED",
            "face_visible": True,
            "face_visibility": round(face_visibility, 1),
            "eye_tracking_confidence": self._rounded(eye_confidence),
            "mouth_tracking_confidence": self._rounded(mouth_confidence),
            "lighting_quality": round(lighting, 1),
            "image_clarity": round(clarity, 1),
            "face_positioning": round(positioning, 1),
            "behavior_confidence": behavior,
            "overall_confidence": round(overall, 1),
            "reasons": reasons or ["Face and feature measurements are stable"],
        }

    def _image_quality(self, frame: np.ndarray) -> tuple[float, float, str | None, str | None]:
        sample = frame[::8, ::8]
        pixels = sample.astype(np.float32, copy=False)
        gray = 0.114 * pixels[..., 0] + 0.587 * pixels[..., 1] + 0.299 * pixels[..., 2]
        brightness = float(gray.mean())
        contrast = float(gray.std())
        if brightness < 85:
            lighting = 100.0 * _clamp(brightness / 85.0)
        elif brightness > 185:
            lighting = 100.0 * _clamp((255.0 - brightness) / 70.0)
        else:
            lighting = 100.0
        horizontal_edges = float(np.abs(np.diff(gray, axis=1)).mean()) if gray.shape[1] > 1 else 0.0
        vertical_edges = float(np.abs(np.diff(gray, axis=0)).mean()) if gray.shape[0] > 1 else 0.0
        edge_strength = (horizontal_edges + vertical_edges) / 2.0
        clarity = 100.0 * (0.6 * _clamp(contrast / 42.0) + 0.4 * _clamp(edge_strength / 18.0))
        lighting_reason = (
            f"Lighting is {'too dim' if brightness < 85 else 'overexposed'} (luminance {brightness:.0f}/255)"
            if lighting < 65
            else None
        )
        clarity_reason = "Image is soft or low contrast" if clarity < 45 else None
        return lighting, clarity, lighting_reason, clarity_reason

    def _landmark_stability(
        self,
        name: str,
        points: list[tuple[float, float]],
        bbox: tuple[int, int, int, int],
    ) -> float:
        if not points:
            self._previous_landmarks.pop(name, None)
            return 0.0
        x, y, width, height = bbox
        normalized = [((px - x) / max(1, width), (py - y) / max(1, height)) for px, py in points]
        previous = self._previous_landmarks.get(name)
        if previous is None or len(previous) != len(normalized):
            instant = 0.9
        else:
            jitter = sum(
                abs(current[0] - prior[0]) + abs(current[1] - prior[1])
                for current, prior in zip(normalized, previous)
            ) / (2.0 * len(normalized))
            instant = 1.0 - _clamp((jitter - 0.035) / 0.20) * 0.75
        stable = 0.7 * self._stability.get(name, instant) + 0.3 * instant
        self._previous_landmarks[name] = normalized
        self._stability[name] = stable
        return stable

    @staticmethod
    def _rounded(value: float | None) -> float | None:
        return round(value, 1) if value is not None else None

    @staticmethod
    def _source_type(source_id: str) -> str:
        lowered = source_id.lower()
        if lowered.startswith("webcam"):
            return "WEBCAM"
        if "phone-camera" in lowered:
            return "PHONE CAMERA"
        return "RECORDED VIDEO"
