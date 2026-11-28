"""
timefmt.py: times shown in the app, in the project's time zone.

The containers run on UTC, so formatting with the machine's clock showed admin
pages two hours behind Athens. GPT4YOUTH_TZ overrides the zone.
"""

from __future__ import annotations

import os
from datetime import datetime

try:
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo(os.environ.get("GPT4YOUTH_TZ", "Europe/Athens"))
except Exception:  # no zone data: fall back to the machine's clock
    TZ = None


def fmt(ts, pattern: str = "%d/%m/%Y %H:%M") -> str:
    """dd/mm/yyyy hh:mm in the project's time zone ('' for no time)."""
    if not ts:
        return ""
    return datetime.fromtimestamp(ts, TZ).strftime(pattern)


def offset_seconds() -> int:
    """Today's offset from UTC, for grouping by local day in SQL."""
    if TZ is None:
        return 0
    return int(datetime.now(TZ).utcoffset().total_seconds())
