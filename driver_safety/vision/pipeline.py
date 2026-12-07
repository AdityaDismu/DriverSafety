from __future__ import annotations

from time import perf_counter

from driver_safety.config import DriverSafetyConfig
from driver_safety.core.alerts import AlertPolicy
from driver_safety.core.models import (
    DetectionEvent,
    DriverState,
    FramePacket,
    ProcessedFrame,
    Severity,
)
from driver_safety.core.risk_engine import DriverRiskEngine
from driver_safety.core.scoring import RiskScorer
from driver_safety.core.smoothing import SignalSmoother
from driver_safety.vision.landmarks import FaceLandmarkDetector, create_face_detector
from driver_safety.vision.metrics import (
    eye_gaze_offset,
    eye_aspect_ratio,
    head_yaw_offset,
    mouth_aspect_ratio,
)
from driver_safety.vision.object_detector import (
    ObjectDetector,
    ObjectObservation,
    create_object_detector,
)
from driver_safety.vision.reliability import MonitoringReliabilityEngine

EYE_GAZE_OFFSET_THRESHOLD = 0.22


class DriverSafetyPipeline:
    def __init__(
        self,
        config: DriverSafetyConfig,
        *,
        face_detector: FaceLandmarkDetector | None = None,
        object_detector: ObjectDetector | None = None,
        object_frame_stride: int | None = None,
    ) -> None:
        self.config = config
        self.face_detector = face_detector or create_face_detector(config)
        self.object_detector = object_detector or create_object_detector(config)
        self.smoother = SignalSmoother(window_size=5)
        self.scorer = RiskScorer(config.signal_weights or None)
        self.driver_risk_engine = DriverRiskEngine()
        self.reliability_engine = MonitoringReliabilityEngine()
        self.alert_policy = AlertPolicy(config.runtime.alert_cooldown_seconds)
        self._closed_counter = 0
        self._yawn_counter = 0
        self._distracted_counter = 0
        self._phone_counter = 0
        self._phone_hold_counter = 0
        self._last_phone: ObjectObservation | None = None
        self._cached_object_observations: list[ObjectObservation] = []
        configured_stride = (
            config.vision.process_every_n_frames
            if object_frame_stride is None
            else object_frame_stride
        )
        self._object_frame_stride = max(1, configured_stride)

    def process_frame(self, packet: FramePacket) -> ProcessedFrame:
        started = perf_counter()
        raw_signals = {
            "eyes_closed": 0.0,
            "drowsy": 0.0,
            "yawning": 0.0,
            "distracted": 0.0,
            "phone_use": 0.0,
        }
        events: list[DetectionEvent] = []
        face_bbox: tuple[int, int, int, int] | None = None
        landmarks: list[tuple[float, float]] = []
        face_observations = self.face_detector.detect(packet)

        if not face_observations:
            # A missing face means tracking is unavailable (for example, the
            # lens is covered), not that the driver looked away. Clear cached
            # facial samples so that they cannot keep the behaviour meters up.
            self.smoother.reset("eyes_closed", "drowsy", "yawning", "distracted")
            self._closed_counter = 0
            self._yawn_counter = 0
            self._distracted_counter = 0
        else:
            observation = face_observations[0]
            face_bbox = observation.bbox
            landmarks = observation.all_points
            raw_signals.update(self._face_signals(observation.landmarks))
            events.extend(self._events_from_signals(packet, raw_signals, face_bbox, landmarks))

        if packet.frame_index % self._object_frame_stride == 0:
            object_observations = self.object_detector.detect(packet)
            self._cached_object_observations = object_observations
        else:
            object_observations = self._cached_object_observations

        phone_labels = {label.lower() for label in self.config.object_detector.phone_labels}
        best_phone = None
        display_objects: list[ObjectObservation] = []
        for obj in object_observations:
            if (
                obj.label.lower() in phone_labels
                and obj.confidence >= self.config.thresholds.phone_confidence
                and (best_phone is None or obj.confidence > best_phone.confidence)
            ):
                best_phone = obj

        if best_phone is None:
            if self._phone_hold_counter > 0 and self._last_phone is not None:
                self._phone_hold_counter -= 1
                best_phone = self._last_phone
            else:
                self._phone_counter = 0
                self._last_phone = None
        else:
            self._last_phone = best_phone
            self._phone_hold_counter = self.config.thresholds.phone_hold_frames

        if best_phone is not None:
            self._phone_counter += 1
            phone_gate = min(
                1.0, self._phone_counter / max(1, self.config.thresholds.phone_use_frames)
            )
            raw_signals["phone_use"] = best_phone.confidence * phone_gate
            if self._phone_counter >= self.config.thresholds.phone_use_frames:
                events.append(
                    self._event(
                        packet,
                        "phone_use",
                        DriverState.PHONE_USE,
                        raw_signals["phone_use"],
                        Severity.CRITICAL,
                        "Phone use detected while driving",
                        bbox=best_phone.bbox,
                        metadata={
                            "label": best_phone.label,
                            "provider": best_phone.provider,
                            "tracking": "raw" if best_phone in object_observations else "held",
                        },
                    )
                )
                display_objects.append(best_phone)

        signals = self.smoother.update(raw_signals)
        # Phone confidence is already confidence-filtered, persistence-gated, and
        # held briefly by the object detector path. Avoid adding another five-frame
        # ramp before the phone meter and fused risk can react.
        signals["phone_use"] = raw_signals["phone_use"]
        risk_score = self.scorer.score(signals)
        risk_assessment = self.driver_risk_engine.update(packet.timestamp, signals)
        monitoring = self.reliability_engine.assess(
            packet,
            face_observations[0] if face_observations else None,
            raw_signals,
            phone_detector_enabled=self.object_detector.provider != "none",
            phone_detection_confidence=best_phone.confidence if best_phone is not None else None,
        )
        state = self.scorer.state_from_events(events, risk_score)
        latency_ms = (perf_counter() - started) * 1000
        return ProcessedFrame(
            packet=packet,
            state=state,
            risk_score=risk_score,
            signals=signals,
            events=events,
            latency_ms=latency_ms,
            face_bbox=face_bbox,
            landmarks=landmarks,
            objects=[obj.to_dict() for obj in display_objects],
            risk_assessment=risk_assessment,
            monitoring=monitoring,
        )

    def _face_signals(
        self,
        landmarks: dict[str, list[tuple[float, float]]],
    ) -> dict[str, float]:
        thresholds = self.config.thresholds
        left_ear = eye_aspect_ratio(landmarks["left_eye"])
        right_ear = eye_aspect_ratio(landmarks["right_eye"])
        ear = (left_ear + right_ear) / 2.0
        mar = mouth_aspect_ratio(landmarks["mouth"])
        yaw_offset = head_yaw_offset(landmarks["pose"])
        gaze_offset = max(
            eye_gaze_offset(landmarks["left_eye"], landmarks.get("left_iris", [])),
            eye_gaze_offset(landmarks["right_eye"], landmarks.get("right_iris", [])),
        )
        # Wide mouth opening often accompanies an upward glance during a yawn.
        # Do not let a transient iris shift override the mouth-based fatigue cue;
        # retain head-turn detection so real off-road orientation still counts.
        yawn_expression = mar >= thresholds.mouth_aspect_ratio * 0.75
        looking_away = yaw_offset > thresholds.head_offset or (
            not yawn_expression and gaze_offset > EYE_GAZE_OFFSET_THRESHOLD
        )
        head_offset = max(yaw_offset, gaze_offset)

        self._closed_counter = self._closed_counter + 1 if ear < thresholds.eye_aspect_ratio else 0
        self._yawn_counter = self._yawn_counter + 1 if mar > thresholds.mouth_aspect_ratio else 0
        self._distracted_counter = self._distracted_counter + 1 if looking_away else 0

        return {
            "eyes_closed": min(1.0, self._closed_counter / max(1, thresholds.eye_closed_frames)),
            "drowsy": min(1.0, self._closed_counter / max(1, thresholds.drowsy_frames)),
            "yawning": min(1.0, self._yawn_counter / max(1, thresholds.yawn_frames)),
            "distracted": min(1.0, self._distracted_counter / max(1, thresholds.distracted_frames)),
            "phone_use": 0.0,
            "ear": round(ear, 4),
            "ear_left": round(left_ear, 4),
            "ear_right": round(right_ear, 4),
            "mar": round(mar, 4),
            "head_offset": round(head_offset, 4),
        }

    def _events_from_signals(
        self,
        packet: FramePacket,
        signals: dict[str, float],
        bbox: tuple[int, int, int, int],
        landmarks: list[tuple[float, float]],
    ) -> list[DetectionEvent]:
        events: list[DetectionEvent] = []
        thresholds = self.config.thresholds
        if self._closed_counter >= thresholds.eye_closed_frames:
            events.append(
                self._event(
                    packet,
                    "eyes_closed",
                    DriverState.EYES_CLOSED,
                    signals["eyes_closed"],
                    Severity.WARNING,
                    "Eyes closed beyond configured threshold",
                    bbox=bbox,
                    landmarks=landmarks,
                )
            )
        if self._closed_counter >= thresholds.drowsy_frames:
            events.append(
                self._event(
                    packet,
                    "drowsy",
                    DriverState.DROWSY,
                    signals["drowsy"],
                    Severity.CRITICAL,
                    "Sustained eye closure indicates drowsiness",
                    bbox=bbox,
                    landmarks=landmarks,
                )
            )
        if self._yawn_counter >= thresholds.yawn_frames:
            events.append(
                self._event(
                    packet,
                    "yawning",
                    DriverState.YAWNING,
                    signals["yawning"],
                    Severity.WARNING,
                    "Yawn detected from mouth landmarks",
                    bbox=bbox,
                    landmarks=landmarks,
                )
            )
        if self._distracted_counter >= thresholds.distracted_frames:
            events.append(
                self._event(
                    packet,
                    "distracted",
                    DriverState.DISTRACTED,
                    signals["distracted"],
                    Severity.WARNING,
                    "Sustained head turn or eye gaze indicates driver is looking away",
                    bbox=bbox,
                    landmarks=landmarks,
                )
            )
        return events

    def _event(
        self,
        packet: FramePacket,
        signal: str,
        state: DriverState,
        score: float,
        severity: Severity,
        message: str,
        *,
        bbox: tuple[int, int, int, int] | None = None,
        landmarks: list[tuple[float, float]] | None = None,
        metadata: dict[str, float | str] | None = None,
    ) -> DetectionEvent:
        return DetectionEvent(
            timestamp=packet.timestamp,
            frame_index=packet.frame_index,
            signal=signal,
            state=state,
            score=round(float(score), 4),
            severity=severity,
            message=message,
            bbox=bbox,
            landmarks=landmarks or [],
            metadata=metadata or {},
        )


def create_pipeline(config: DriverSafetyConfig | None = None) -> DriverSafetyPipeline:
    return DriverSafetyPipeline(config or DriverSafetyConfig())
