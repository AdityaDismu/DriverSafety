from __future__ import annotations

from dataclasses import dataclass, field
from math import exp

from driver_safety.core.models import RiskAssessment

RISK_WEIGHTS = {
    "eyes_closed": 0.24,
    "drowsy": 0.26,
    "phone_use": 0.22,
    "distracted": 0.18,
    "yawning": 0.10,
}

RISK_LABELS = {
    "eyes_closed": "Eye closure",
    "drowsy": "Drowsiness",
    "phone_use": "Phone use",
    "distracted": "Distraction",
    "yawning": "Yawning",
}


@dataclass(slots=True)
class DriverRiskEngine:
    """Fuse the five vision signals into a stable 0–100 driver risk indicator."""

    rise_seconds: float = 1.2
    recovery_seconds: float = 4.0
    persistence_seconds: float = 12.0
    active_threshold: float = 0.20
    score: float = 0.0
    _active_since: dict[str, float] = field(default_factory=dict, init=False)
    _last_timestamp: float | None = field(default=None, init=False)

    def update(self, timestamp: float, signals: dict[str, float]) -> RiskAssessment:
        values = {name: _clamp(signals.get(name, 0.0)) for name in RISK_WEIGHTS}
        for name, value in values.items():
            if value >= self.active_threshold:
                self._active_since.setdefault(name, timestamp)
            else:
                self._active_since.pop(name, None)

        contributions: dict[str, float] = {}
        for name, weight in RISK_WEIGHTS.items():
            duration = max(0.0, timestamp - self._active_since[name]) if name in self._active_since else 0.0
            persistence = 1.0 + 0.5 * min(1.0, duration / self.persistence_seconds)
            contributions[name] = weight * values[name] * persistence

        active = {name for name, value in values.items() if value >= 0.30}
        combined_bonus = min(0.28, max(0, len(active) - 1) * 0.07)
        if {"drowsy", "eyes_closed"} <= active:
            combined_bonus += 0.12
        if {"phone_use", "distracted"} <= active:
            combined_bonus += 0.09
        if {"drowsy", "yawning"} <= active:
            combined_bonus += 0.06

        target = min(1.0, sum(contributions.values()) + combined_bonus)
        now_score = target * 100.0
        previous_timestamp = self._last_timestamp
        elapsed = (1.0 / 30.0) if previous_timestamp is None else max(0.0, timestamp - previous_timestamp)
        elapsed = min(elapsed, 1.0)
        self._last_timestamp = timestamp
        time_constant = self.rise_seconds if now_score >= self.score else self.recovery_seconds
        alpha = 1.0 - exp(-elapsed / max(0.001, time_constant))
        self.score += alpha * (now_score - self.score)
        self.score = min(100.0, max(0.0, self.score))

        rounded_score = int(round(self.score))
        level = _risk_level(rounded_score)
        factor_rows = [
            {
                "signal": name,
                "label": RISK_LABELS[name],
                "contribution": round(value * 100.0, 1),
                "duration_seconds": round(
                    max(0.0, timestamp - self._active_since[name]), 1
                )
                if name in self._active_since
                else 0.0,
            }
            for name, value in contributions.items()
            if value >= 0.015
        ]
        if combined_bonus > 0:
            factor_rows.append(
                {
                    "signal": "combined_behaviours",
                    "label": "Combined behaviours",
                    "contribution": round(combined_bonus * 100.0, 1),
                    "duration_seconds": 0.0,
                }
            )
        factor_rows.sort(key=lambda factor: float(factor["contribution"]), reverse=True)
        return RiskAssessment(
            score=rounded_score,
            level=level,
            # Keep every contributing signal available to alert routing. The
            # UI independently limits how many rows it displays.
            factors=factor_rows,
        )


def _risk_level(score: int) -> str:
    if score <= 25:
        return "LOW"
    if score <= 50:
        return "MODERATE"
    if score <= 75:
        return "HIGH"
    return "CRITICAL"


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, float(value)))
