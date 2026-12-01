"""The final holdout (proposal section 12): locked dates that research code may not evaluate on.

``config/holdout.json`` fixes the holdout start as a calendar date (not "last
12 months of whatever was downloaded"), so new downloads do not move it. Its
SHA-256 is checked against ``LOCK_SHA256`` below: editing the date or the
policy without changing this constant fails every test run.

Phase 3-6 reports call ``research_end`` / ``assert_outside_holdout``; only the
Phase 7 validation sets ``PFO_UNLOCK_HOLDOUT=phase7``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

CONFIG = Path(__file__).resolve().parents[2] / "config" / "holdout.json"
LOCK_SHA256 = "00ee2fb3d57394a2010f85e81c8422c48e0c9f86c5e3c49087ab383caa904ee0"


class HoldoutViolation(RuntimeError):
    """Raised when research code touches locked dates."""


def _config() -> dict:
    raw = CONFIG.read_bytes().replace(b"\r\n", b"\n")  # same hash on Windows checkouts
    digest = hashlib.sha256(raw).hexdigest()
    if digest != LOCK_SHA256:
        raise HoldoutViolation(f"{CONFIG} changed (sha256 {digest[:12]}...): the holdout definition is locked")
    return json.loads(raw)


def holdout_start() -> pd.Timestamp:
    return pd.Timestamp(_config()["start"])


def unlocked() -> bool:
    return os.environ.get("PFO_UNLOCK_HOLDOUT", "") == "phase7"


def research_end(dates: pd.DatetimeIndex) -> int:
    """Index of the last row that research may use (inclusive): the row before the holdout start."""
    if unlocked():
        return len(dates) - 1
    return int(dates.searchsorted(holdout_start(), side="left")) - 1


def assert_outside_holdout(dates: pd.DatetimeIndex | pd.Index) -> None:
    if unlocked() or len(dates) == 0:
        return
    if pd.DatetimeIndex(dates).max() >= holdout_start():
        raise HoldoutViolation(f"evaluation touches the locked holdout (>= {holdout_start().date()})")
