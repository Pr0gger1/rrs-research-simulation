"""Console progress reporting for long simulation runs."""

from __future__ import annotations

import sys
import time
from typing import Optional, TextIO


def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)

    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"

    return f"{minutes:02d}:{secs:02d}"


class ProgressLog:
    """Prints timestamped lines; the stamp is the time since the log was created."""

    SCOPE_WIDTH = 10

    def __init__(self, stream: Optional[TextIO] = None):
        self._stream = stream
        self._started_at = time.monotonic()

    def info(self, scope: str, message: str) -> None:
        stamp = format_duration(time.monotonic() - self._started_at)
        stream = self._stream or sys.stdout

        print(f"[{stamp}] {scope:<{self.SCOPE_WIDTH}} {message}", file=stream, flush=True)


class EtaEstimator:
    """Estimates the remaining time from the average duration of finished steps."""

    def __init__(self, total_steps: int):
        self._total = total_steps
        self._done = 0
        self._started_at = time.monotonic()

    def complete_step(self) -> None:
        self._done += 1

    def describe(self, unit: str) -> str:
        progress = f"{self._done}/{self._total} {unit}"

        if self._done == 0 or self._done >= self._total:
            return progress

        elapsed = time.monotonic() - self._started_at
        remaining = elapsed / self._done * (self._total - self._done)

        return f"{progress}, about {format_duration(remaining)} left"
