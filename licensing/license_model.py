"""License payload: creation, canonical serialization, signing, and
signature verification. This module knows nothing about the local machine's
clock or fingerprint — that's validator.py's job. This module only answers
"is this file's content exactly what the developer signed?".
"""
from __future__ import annotations

import base64
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, UTC
from pathlib import Path
from typing import Literal

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

LicenseType = Literal["trial", "permanent", "fixed_expiry"]


@dataclass(frozen=True)
class LicensePayload:
    license_id: str
    issued_to: str
    hardware_fingerprint: str
    license_type: LicenseType
    issued_at: str  # ISO date, UTC
    expires_at: str | None  # ISO date, UTC — None only for "permanent"
    trial_days: int | None  # informational, only set for license_type == "trial"

    def canonical_bytes(self) -> bytes:
        """Deterministic serialization used for both signing and
        verification — sorted keys, no whitespace, so the exact same bytes
        are produced regardless of dict insertion order or platform."""
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class SignedLicense:
    payload: LicensePayload
    signature_b64: str

    def to_json(self) -> str:
        return json.dumps(
            {**asdict(self.payload), "signature": self.signature_b64},
            sort_keys=True,
            indent=2,
        )

    @staticmethod
    def from_json(text: str) -> "SignedLicense":
        data = json.loads(text)
        signature_b64 = data.pop("signature")
        payload = LicensePayload(**data)
        return SignedLicense(payload=payload, signature_b64=signature_b64)


def _today_utc() -> date:
    return datetime.now(UTC).date()


def build_payload(
    issued_to: str,
    hardware_fingerprint: str,
    license_type: LicenseType,
    trial_days: int | None = None,
    expiry_date: date | None = None,
) -> LicensePayload:
    issued_at = _today_utc()

    if license_type == "trial":
        if not trial_days or trial_days <= 0:
            raise ValueError("trial licenses require a positive trial_days")
        expires_at = issued_at + timedelta(days=trial_days)
    elif license_type == "fixed_expiry":
        if expiry_date is None:
            raise ValueError("fixed_expiry licenses require an expiry_date")
        if expiry_date <= issued_at:
            raise ValueError(f"expiry_date {expiry_date} must be in the future (today is {issued_at})")
        expires_at = expiry_date
        trial_days = None
    elif license_type == "permanent":
        expires_at = None
        trial_days = None
    else:
        raise ValueError(f"Unknown license_type: {license_type!r}")

    return LicensePayload(
        license_id=str(uuid.uuid4()),
        issued_to=issued_to,
        hardware_fingerprint=hardware_fingerprint,
        license_type=license_type,
        issued_at=issued_at.isoformat(),
        expires_at=expires_at.isoformat() if expires_at else None,
        trial_days=trial_days,
    )


def sign_license(payload: LicensePayload, private_key: Ed25519PrivateKey) -> SignedLicense:
    signature = private_key.sign(payload.canonical_bytes())
    return SignedLicense(payload=payload, signature_b64=base64.b64encode(signature).decode("ascii"))


class TamperedLicenseError(ValueError):
    """The license file's content doesn't match its signature — either it
    was hand-edited, corrupted, or was never signed by the real private key."""


def verify_signature(signed: SignedLicense, public_key: Ed25519PublicKey) -> None:
    """Raises TamperedLicenseError if invalid; returns None (silently) if valid."""
    try:
        signature = base64.b64decode(signed.signature_b64)
    except Exception as e:
        raise TamperedLicenseError(f"Malformed signature encoding: {e}") from e

    try:
        public_key.verify(signature, signed.payload.canonical_bytes())
    except InvalidSignature as e:
        raise TamperedLicenseError(
            "License signature does not match its content — the file has been "
            "modified or is not a genuine license issued by the developer."
        ) from e


def save_license(signed: SignedLicense, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(signed.to_json(), encoding="utf-8")


def load_license(path: Path) -> SignedLicense:
    return SignedLicense.from_json(path.read_text(encoding="utf-8"))
