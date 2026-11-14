"""Detects obvious system-clock rollback attempts (e.g. a user winding the
clock back to before a trial's expiry date and relaunching).

This is explicitly "reasonable detection," not a cryptographic time oracle —
there is no trusted offline time source. The approach: remember the latest
timestamp we've ever legitimately seen, and refuse to run if the current
clock reads meaningfully earlier than that. HMAC-tagging the stored value
(keyed off this machine's own hardware fingerprint) stops a casual hand-edit
of the state file, but a technically-sophisticated attacker with access to
this source code could reproduce the HMAC — that asymmetry is inherent to
any offline anti-rollback scheme and is not something a local pepper string
can fully close. It raises the bar past "edit a text file"; it doesn't
claim more than that.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from licensing.fingerprint import compute_fingerprint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE_PATH = PROJECT_ROOT / "config" / ".license_clock_state.json"

# Not a secret in the "attacker can never learn it" sense (it's in this
# source file) — it exists to bind the HMAC to this specific application and
# prevent trivial cross-tool timestamp reuse, not to withstand a determined
# adversary reading the source.
_APP_PEPPER = b"concrete-crack-detection-clock-guard-v1"

# Backward jumps smaller than this are tolerated as ordinary clock jitter,
# NTP resync, or DST transitions — not treated as a rollback attempt.
_TOLERANCE_SECONDS = 300


class ClockRollbackError(RuntimeError):
    pass


def _hmac_key() -> bytes:
    try:
        fp = compute_fingerprint().encode("utf-8")
    except Exception:
        fp = b"unknown-machine"
    return hashlib.sha256(_APP_PEPPER + fp).digest()


def _sign(last_seen_iso: str) -> str:
    return hmac.new(_hmac_key(), last_seen_iso.encode("utf-8"), hashlib.sha256).hexdigest()


@dataclass
class ClockCheckResult:
    ok: bool
    current_time: datetime
    last_seen_time: datetime | None
    rollback_seconds: float | None
    reason: str | None = None


def _read_state(path: Path) -> datetime | None:
    """Returns the last trusted timestamp, or None if there's no state file
    or its integrity tag doesn't match (treated as "no trusted baseline yet"
    rather than a hard failure — see module docstring)."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        last_seen_iso = data["last_seen_utc"]
        expected_tag = data["tag"]
    except (json.JSONDecodeError, KeyError, OSError):
        return None

    if not hmac.compare_digest(_sign(last_seen_iso), expected_tag):
        return None

    try:
        return datetime.fromisoformat(last_seen_iso)
    except ValueError:
        return None


def _write_state(path: Path, timestamp: datetime) -> None:
    last_seen_iso = timestamp.isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"last_seen_utc": last_seen_iso, "tag": _sign(last_seen_iso)}),
        encoding="utf-8",
    )


def check_and_update(state_path: Path = DEFAULT_STATE_PATH) -> ClockCheckResult:
    """Call once per app startup (and optionally periodically). Always
    advances the stored baseline forward on success — never writes a value
    earlier than what's already stored."""
    now = datetime.now(UTC)
    last_seen = _read_state(state_path)

    if last_seen is not None:
        drift = (last_seen - now).total_seconds()
        if drift > _TOLERANCE_SECONDS:
            return ClockCheckResult(
                ok=False,
                current_time=now,
                last_seen_time=last_seen,
                rollback_seconds=drift,
                reason=(
                    f"System clock appears to have moved backward by "
                    f"{drift / 3600:.1f} hours since this application last ran. "
                    "If you recently changed your system date/time, please set it "
                    "back to the correct current time and try again."
                ),
            )

    _write_state(state_path, max(now, last_seen) if last_seen else now)
    return ClockCheckResult(ok=True, current_time=now, last_seen_time=last_seen, rollback_seconds=None)
