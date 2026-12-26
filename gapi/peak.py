"""DeepSeek peak vs. off-peak scheduling helper.

DeepSeek peak pricing windows (UTC, Monday–Friday):
  - 01:00–04:00 UTC (03:00–06:00 Cairo UTC+2)
  - 06:00–10:00 UTC (08:00–12:00 Cairo UTC+2)

Weekends (Saturday–Sunday UTC) and all other weekday hours are off-peak.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

# (start_hour_utc_inclusive, end_hour_utc_exclusive)
PEAK_WINDOWS_UTC: tuple[tuple[int, int], ...] = (
    (1, 4),
    (6, 10),
)


def _as_utc(now_utc: datetime | None) -> datetime:
    if now_utc is None:
        return datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(timezone.utc)


def is_peak_time(now_utc: datetime | None = None) -> bool:
    """Return True if ``now_utc`` falls inside a weekday DeepSeek peak window."""
    dt = _as_utc(now_utc)
    if dt.weekday() >= 5:  # Saturday=5, Sunday=6
        return False
    hour = dt.hour
    return any(start <= hour < end for start, end in PEAK_WINDOWS_UTC)


def next_off_peak_time(now_utc: datetime | None = None) -> datetime:
    """Return the UTC timestamp when off-peak pricing resumes.

    If ``now_utc`` is already off-peak, returns ``now_utc`` unchanged.
    """
    dt = _as_utc(now_utc)
    if not is_peak_time(dt):
        return dt
    hour = dt.hour
    for start, end in PEAK_WINDOWS_UTC:
        if start <= hour < end:
            return dt.replace(hour=end, minute=0, second=0, microsecond=0)
    # Fallback: start of next hour
    return (dt + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)


def should_defer_for_peak(
    exam_use_peak: bool | None,
    teacher_use_peak: bool = True,
    now_utc: datetime | None = None,
) -> tuple[bool, datetime | None]:
    """Return ``(defer, resume_at_utc)`` for an exam based on peak settings."""
    effective = teacher_use_peak if exam_use_peak is None else bool(exam_use_peak)
    if effective:
        return False, None
    dt = _as_utc(now_utc)
    if not is_peak_time(dt):
        return False, None
    return True, next_off_peak_time(dt)


def peak_status(now_utc: datetime | None = None) -> dict[str, Any]:
    """Return a JSON-serializable snapshot of the current peak/off-peak state."""
    dt = _as_utc(now_utc)
    peak = is_peak_time(dt)
    resume = next_off_peak_time(dt) if peak else dt
    return {
        "now_utc": dt.isoformat(),
        "is_peak": peak,
        "mode": "peak" if peak else "off_peak",
        "next_off_peak_utc": resume.isoformat(),
        "peak_windows_utc": [
            {"start": f"{s:02d}:00", "end": f"{e:02d}:00"} for s, e in PEAK_WINDOWS_UTC
        ],
    }
