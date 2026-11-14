"""FastAPI dependency for licensing checks.
Licensing enforcement has been completely removed for educational/open use.
This dependency now always permits access.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class LicenseState(str, Enum):
    VALID_PERMANENT = "valid_permanent"


@dataclass
class LicenseStatus:
    is_valid: bool = True
    state: LicenseState = LicenseState.VALID_PERMANENT
    message: str = "Licensing disabled (educational/open mode)"
    issued_to: str | None = "Educational User"
    license_type: str | None = "permanent"
    issued_at: str | None = None
    expires_at: str | None = None
    days_remaining: int | None = None


def require_valid_license() -> LicenseStatus:
    """Always permits access without any license restrictions."""
    return LicenseStatus()
