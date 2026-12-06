from __future__ import annotations

from pathlib import Path
from warnings import warn

from driver_safety.core.models import DetectionEvent

try:
    import winsound
except ImportError:  # Windows-only standard library module
    winsound = None  # type: ignore[assignment]


ALARM_SIGNALS = frozenset({"yawning", "distracted"})
ALARM_SOUND = Path(__file__).resolve().parents[1] / "assets" / "audio" / "siren.wav"


class SustainedEventAlarm:
    """Loop a local WAV while a yawn or distraction event exceeds its time limit."""

    def __init__(self, delay_seconds: float, sound_path: Path = ALARM_SOUND) -> None:
        self.delay_seconds = delay_seconds
        self.sound_path = sound_path
        self._active_since: dict[str, float] = {}
        self._playing = False
        self._warned = False

    def update(self, timestamp: float, events: list[DetectionEvent]) -> None:
        active = {event.signal for event in events if event.signal in ALARM_SIGNALS}
        for signal in ALARM_SIGNALS:
            if signal in active:
                self._active_since.setdefault(signal, timestamp)
            else:
                self._active_since.pop(signal, None)

        should_play = any(
            signal in active and timestamp - started >= self.delay_seconds
            for signal, started in self._active_since.items()
        )
        if should_play and not self._playing:
            self._start()
        elif not should_play and self._playing:
            self.stop()

    def _start(self) -> None:
        if winsound is None or not self.sound_path.is_file():
            if not self._warned:
                reason = "Windows audio playback is unavailable" if winsound is None else (
                    f"Alarm sound file is missing: {self.sound_path}"
                )
                warn(f"Sustained-event alarm is disabled: {reason}", RuntimeWarning, stacklevel=2)
                self._warned = True
            return
        winsound.PlaySound(
            str(self.sound_path),
            winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP,
        )
        self._playing = True

    def stop(self) -> None:
        if self._playing and winsound is not None:
            winsound.PlaySound(None, 0)
        self._playing = False

