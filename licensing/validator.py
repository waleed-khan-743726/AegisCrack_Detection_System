"""Single entrypoint the application uses to answer "is this installation
licensed to run right now?" — combines signature verification, machine
fingerprint matching, expiry/trial checking, and clock-rollback detection
into one structured result the API and UI can key off of.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import Enum
from pathlib import Path

from licensing import clock_guard
from licensing.fingerprint import FingerprintError, compute_fingerprint
from licensing.keys import DEFAULT_PUBLIC_KEY_PATH, load_public_key
from licensing.license_model import (
    LicensePayload,
    SignedLicense,
    TamperedLicenseError,
    load_license,
    verify_signature,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LICENSE_PATH = PROJECT_ROOT / "config" / "license.lic"


class LicenseState(str, Enum):
    VALID_PERMANENT = "valid_permanent"
    VALID_TRIAL = "valid_trial"
    VALID_FIXED_EXPIRY = "valid_fixed_expiry"
    EXPIRED = "expired"
    MISSING = "missing"
    INVALID_SIGNATURE = "invalid_signature"
    WRONG_MACHINE = "wrong_machine"
    CLOCK_ROLLBACK = "clock_rollback"
    FINGERPRINT_UNAVAILABLE = "fingerprint_unavailable"


@dataclass
class LicenseStatus:
    state: LicenseState
    is_valid: bool  # True only for the three VALID_* states — the single flag callers should gate on
    message: str
    issued_to: str | None = None
    license_type: str | None = None
    issued_at: str | None = None
    expires_at: str | None = None
    days_remaining: int | None = None

    @staticmethod
    def from_payload(state: LicenseState, is_valid: bool, message: str, payload: LicensePayload | None = None, days_remaining: int | None = None) -> "LicenseStatus":
        if payload is None:
            return LicenseStatus(state=state, is_valid=is_valid, message=message)
        return LicenseStatus(
            state=state, is_valid=is_valid, message=message,
            issued_to=payload.issued_to, license_type=payload.license_type,
            issued_at=payload.issued_at, expires_at=payload.expires_at,
            days_remaining=days_remaining,
        )


def _days_remaining(expires_at_iso: str, today: date) -> int:
    expires = date.fromisoformat(expires_at_iso)
    return (expires - today).days


def validate_license(
    license_path: Path = DEFAULT_LICENSE_PATH,
    public_key_path: Path = DEFAULT_PUBLIC_KEY_PATH,
    check_clock: bool = True,
) -> LicenseStatus:
    # 1. clock rollback check first — an attacker rolling the clock back is
    # trying to defeat the expiry check below, so this must run before it.
    if check_clock:
        clock_result = clock_guard.check_and_update()
        if not clock_result.ok:
            return LicenseStatus.from_payload(LicenseState.CLOCK_ROLLBACK, False, clock_result.reason or "System clock rollback detected.")

    # 2. license file present?
    if not license_path.exists():
        return LicenseStatus.from_payload(
            LicenseState.MISSING, False,
            "No license file found. This application requires a valid license to run. "
            "Contact the developer to obtain one.",
        )

    try:
        signed = load_license(license_path)
    except Exception:
        return LicenseStatus.from_payload(
            LicenseState.INVALID_SIGNATURE, False,
            "The license file is unreadable or corrupted. Contact the developer for a replacement.",
        )

    # 3. signature — is this content exactly what the developer signed?
    try:
        public_key = load_public_key(public_key_path)
        verify_signature(signed, public_key)
    except TamperedLicenseError:
        return LicenseStatus.from_payload(
            LicenseState.INVALID_SIGNATURE, False,
            "This license file is invalid or has been modified. Contact the developer for a replacement.",
            payload=signed.payload,
        )
    except FileNotFoundError:
        return LicenseStatus.from_payload(
            LicenseState.INVALID_SIGNATURE, False,
            "The application's license-verification key is missing. This installation is corrupted — reinstall the application.",
        )

    payload = signed.payload

    # 4. machine binding
    try:
        this_machine = compute_fingerprint()
    except FingerprintError:
        return LicenseStatus.from_payload(
            LicenseState.FINGERPRINT_UNAVAILABLE, False,
            "Could not read this machine's hardware identifiers to verify the license. Contact the developer for support.",
            payload=payload,
        )

    if this_machine != payload.hardware_fingerprint:
        return LicenseStatus.from_payload(
            LicenseState.WRONG_MACHINE, False,
            "This license belongs to a different computer. Licenses are bound to the machine "
            "they were issued for and cannot be transferred by copying files. Contact the "
            "developer if you need a license for this machine.",
            payload=payload,
        )

    # 5. expiry
    today = datetime.now(UTC).date()
    if payload.expires_at is not None:
        days_left = _days_remaining(payload.expires_at, today)
        if days_left < 0:
            return LicenseStatus.from_payload(
                LicenseState.EXPIRED, False,
                f"Your license expired on {payload.expires_at}. Contact the developer to renew.",
                payload=payload, days_remaining=days_left,
            )
        state = LicenseState.VALID_TRIAL if payload.license_type == "trial" else LicenseState.VALID_FIXED_EXPIRY
        suffix = "trial" if payload.license_type == "trial" else "license"
        return LicenseStatus.from_payload(
            state, True, f"{days_left} day(s) remaining on your {suffix}.",
            payload=payload, days_remaining=days_left,
        )

    return LicenseStatus.from_payload(LicenseState.VALID_PERMANENT, True, "License valid (permanent).", payload=payload)
