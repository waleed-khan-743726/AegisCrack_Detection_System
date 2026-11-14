"""Covers the 8 required licensing scenarios end-to-end against the real
crypto/validation code (no mocked signature verification) — only the
hardware fingerprint is monkeypatched, since real hardware identifiers
aren't available/stable in a CI-like test run and aren't what these tests
are trying to verify anyway (fingerprint.py has its own tests below).
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from licensing import clock_guard, validator
from licensing.keys import generate_keypair, load_private_key, load_public_key
from licensing.license_model import (
    build_payload,
    load_license,
    save_license,
    sign_license,
)
from licensing.validator import LicenseState, validate_license

THIS_MACHINE_FP = "a" * 64
OTHER_MACHINE_FP = "b" * 64


@pytest.fixture()
def keys(tmp_path):
    priv_path = tmp_path / "signing_key.pem"
    pub_path = tmp_path / "public_key.pem"
    generate_keypair(priv_path, pub_path)
    return load_private_key(priv_path), load_public_key(pub_path), pub_path


@pytest.fixture(autouse=True)
def pin_this_machine_fingerprint(monkeypatch):
    """Every test in this file runs as if it's executing on THIS_MACHINE_FP,
    regardless of the real machine's actual hardware — makes wrong-machine
    vs. right-machine scenarios deterministic and portable."""
    monkeypatch.setattr(validator, "compute_fingerprint", lambda: THIS_MACHINE_FP)


@pytest.fixture()
def no_clock_check(tmp_path, monkeypatch):
    """Points the clock-rollback state file at a fresh tmp location so tests
    don't read/write the real project's clock-rollback state."""
    monkeypatch.setattr(clock_guard, "DEFAULT_STATE_PATH", tmp_path / "clock_state.json")


def _issue(private_key, license_type, **kwargs):
    payload = build_payload(
        issued_to="Test Client", hardware_fingerprint=kwargs.pop("fingerprint", THIS_MACHINE_FP),
        license_type=license_type, **kwargs,
    )
    return sign_license(payload, private_key)


# ---------------------------------------------------------------------------
# 1. Valid license
# ---------------------------------------------------------------------------

def test_valid_permanent_license(tmp_path, keys, no_clock_check):
    private_key, _, pub_path = keys
    signed = _issue(private_key, "permanent")
    license_path = tmp_path / "license.lic"
    save_license(signed, license_path)

    status = validate_license(license_path, pub_path)
    assert status.is_valid
    assert status.state == LicenseState.VALID_PERMANENT


def test_valid_trial_license(tmp_path, keys, no_clock_check):
    private_key, _, pub_path = keys
    signed = _issue(private_key, "trial", trial_days=30)
    license_path = tmp_path / "license.lic"
    save_license(signed, license_path)

    status = validate_license(license_path, pub_path)
    assert status.is_valid
    assert status.state == LicenseState.VALID_TRIAL
    assert status.days_remaining == 30


# ---------------------------------------------------------------------------
# 2. Expired license
# ---------------------------------------------------------------------------

def test_expired_license(tmp_path, keys, no_clock_check):
    private_key, _, pub_path = keys
    # build_payload rejects a past expiry for `issue`-style construction, so
    # construct the already-expired payload directly, same as the CLI's
    # `revoke` command does.
    payload = build_payload("Test Client", THIS_MACHINE_FP, "fixed_expiry", expiry_date=date.today() + timedelta(days=1))
    payload = replace(payload, expires_at=(date.today() - timedelta(days=10)).isoformat())
    signed = sign_license(payload, private_key)
    license_path = tmp_path / "license.lic"
    save_license(signed, license_path)

    status = validate_license(license_path, pub_path)
    assert not status.is_valid
    assert status.state == LicenseState.EXPIRED
    assert status.days_remaining is not None and status.days_remaining < 0


# ---------------------------------------------------------------------------
# 3. Future-dated (fixed-expiry) license — valid, far from expiring
# ---------------------------------------------------------------------------

def test_future_dated_fixed_expiry_license(tmp_path, keys, no_clock_check):
    private_key, _, pub_path = keys
    future = date.today() + timedelta(days=365)
    signed = _issue(private_key, "fixed_expiry", expiry_date=future)
    license_path = tmp_path / "license.lic"
    save_license(signed, license_path)

    status = validate_license(license_path, pub_path)
    assert status.is_valid
    assert status.state == LicenseState.VALID_FIXED_EXPIRY
    assert status.days_remaining == 365
    assert status.expires_at == future.isoformat()


# ---------------------------------------------------------------------------
# 4. Tampered license
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tamper_field,tamper_value", [
    ("hardware_fingerprint", OTHER_MACHINE_FP),
    ("expires_at", "2099-01-01"),
    ("license_type", "permanent"),
    ("issued_to", "Someone Else"),
])
def test_tampered_license_content_is_rejected(tmp_path, keys, no_clock_check, tamper_field, tamper_value):
    private_key, _, pub_path = keys
    signed = _issue(private_key, "trial", trial_days=30)
    license_path = tmp_path / "license.lic"
    save_license(signed, license_path)

    raw = json.loads(license_path.read_text())
    raw[tamper_field] = tamper_value
    license_path.write_text(json.dumps(raw))

    status = validate_license(license_path, pub_path)
    assert not status.is_valid
    assert status.state == LicenseState.INVALID_SIGNATURE


def test_tampered_signature_is_rejected(tmp_path, keys, no_clock_check):
    private_key, _, pub_path = keys
    signed = _issue(private_key, "permanent")
    license_path = tmp_path / "license.lic"
    save_license(signed, license_path)

    raw = json.loads(license_path.read_text())
    raw["signature"] = raw["signature"][:-4] + ("AAAA" if raw["signature"][-4:] != "AAAA" else "BBBB")
    license_path.write_text(json.dumps(raw))

    status = validate_license(license_path, pub_path)
    assert not status.is_valid
    assert status.state == LicenseState.INVALID_SIGNATURE


def test_license_signed_by_a_different_key_is_rejected(tmp_path, no_clock_check):
    """Simulates someone trying to forge a license with their own keypair —
    verification must use ONLY the application's embedded public key."""
    forger_priv_path = tmp_path / "forger_priv.pem"
    forger_pub_path = tmp_path / "forger_pub.pem"
    generate_keypair(forger_priv_path, forger_pub_path)
    forger_key = load_private_key(forger_priv_path)

    real_pub_path = tmp_path / "real_pub.pem"
    generate_keypair(tmp_path / "real_priv.pem", real_pub_path)

    forged = _issue(forger_key, "permanent")
    license_path = tmp_path / "license.lic"
    save_license(forged, license_path)

    status = validate_license(license_path, real_pub_path)
    assert not status.is_valid
    assert status.state == LicenseState.INVALID_SIGNATURE


# ---------------------------------------------------------------------------
# 5. Wrong machine
# ---------------------------------------------------------------------------

def test_wrong_machine_license_is_rejected(tmp_path, keys, no_clock_check):
    private_key, _, pub_path = keys
    signed = _issue(private_key, "permanent", fingerprint=OTHER_MACHINE_FP)
    license_path = tmp_path / "license.lic"
    save_license(signed, license_path)

    status = validate_license(license_path, pub_path)
    assert not status.is_valid
    assert status.state == LicenseState.WRONG_MACHINE


# ---------------------------------------------------------------------------
# 6. Missing license
# ---------------------------------------------------------------------------

def test_missing_license_file(tmp_path, keys, no_clock_check):
    _, _, pub_path = keys
    status = validate_license(tmp_path / "does_not_exist.lic", pub_path)
    assert not status.is_valid
    assert status.state == LicenseState.MISSING


def test_missing_public_key(tmp_path, keys, no_clock_check):
    private_key, _, _ = keys
    signed = _issue(private_key, "permanent")
    license_path = tmp_path / "license.lic"
    save_license(signed, license_path)

    status = validate_license(license_path, tmp_path / "no_such_public_key.pem")
    assert not status.is_valid
    assert status.state == LicenseState.INVALID_SIGNATURE


# ---------------------------------------------------------------------------
# 7. Renewed license
# ---------------------------------------------------------------------------

def test_renewed_license_extends_validity(tmp_path, keys, no_clock_check):
    private_key, _, pub_path = keys
    license_path = tmp_path / "license.lic"

    original = _issue(private_key, "trial", trial_days=5)
    save_license(original, license_path)
    original_status = validate_license(license_path, pub_path)
    assert original_status.is_valid
    assert original_status.days_remaining == 5

    # renew: same client/machine (as tools/license_admin.py's `renew` does),
    # new expiry further out
    renewed_payload = build_payload(
        issued_to=original.payload.issued_to,
        hardware_fingerprint=original.payload.hardware_fingerprint,
        license_type="trial", trial_days=90,
    )
    renewed = sign_license(renewed_payload, private_key)
    save_license(renewed, license_path)

    renewed_status = validate_license(license_path, pub_path)
    assert renewed_status.is_valid
    assert renewed_status.days_remaining == 90
    assert renewed.payload.license_id != original.payload.license_id


def test_renewed_license_recovers_from_expired(tmp_path, keys, no_clock_check):
    private_key, _, pub_path = keys
    license_path = tmp_path / "license.lic"

    expired_payload = build_payload("Test Client", THIS_MACHINE_FP, "fixed_expiry", expiry_date=date.today() + timedelta(days=1))
    expired_payload = replace(expired_payload, expires_at=(date.today() - timedelta(days=1)).isoformat())
    save_license(sign_license(expired_payload, private_key), license_path)
    assert not validate_license(license_path, pub_path).is_valid

    renewed = sign_license(build_payload("Test Client", THIS_MACHINE_FP, "permanent"), private_key)
    save_license(renewed, license_path)
    assert validate_license(license_path, pub_path).is_valid


# ---------------------------------------------------------------------------
# 8. Clock rollback detection
# ---------------------------------------------------------------------------

def test_clock_rollback_is_detected(tmp_path, monkeypatch):
    state_path = tmp_path / "clock_state.json"

    real_now = datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(clock_guard, "datetime", _FixedDatetime(real_now))
    result = clock_guard.check_and_update(state_path)
    assert result.ok

    rolled_back = real_now - timedelta(days=10)
    monkeypatch.setattr(clock_guard, "datetime", _FixedDatetime(rolled_back))
    result2 = clock_guard.check_and_update(state_path)
    assert not result2.ok
    assert result2.rollback_seconds is not None and result2.rollback_seconds > 0


def test_clock_moving_forward_normally_is_not_flagged(tmp_path, monkeypatch):
    state_path = tmp_path / "clock_state.json"

    t0 = datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(clock_guard, "datetime", _FixedDatetime(t0))
    assert clock_guard.check_and_update(state_path).ok

    t1 = t0 + timedelta(days=1)
    monkeypatch.setattr(clock_guard, "datetime", _FixedDatetime(t1))
    assert clock_guard.check_and_update(state_path).ok


def test_clock_small_backward_jitter_is_tolerated(tmp_path, monkeypatch):
    """A few minutes of backward drift (NTP resync, DST edge case) should
    not be treated as a rollback attempt."""
    state_path = tmp_path / "clock_state.json"

    t0 = datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(clock_guard, "datetime", _FixedDatetime(t0))
    assert clock_guard.check_and_update(state_path).ok

    t1 = t0 - timedelta(seconds=30)
    monkeypatch.setattr(clock_guard, "datetime", _FixedDatetime(t1))
    assert clock_guard.check_and_update(state_path).ok


def test_clock_state_file_tampering_does_not_hard_lock_the_user_out(tmp_path, monkeypatch):
    """If the integrity tag doesn't match (hand-edited state file), the
    module treats it as 'no trusted baseline' and reinitializes rather than
    permanently refusing to run — see clock_guard module docstring for why."""
    state_path = tmp_path / "clock_state.json"
    t0 = datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(clock_guard, "datetime", _FixedDatetime(t0))
    assert clock_guard.check_and_update(state_path).ok

    data = json.loads(state_path.read_text())
    data["tag"] = "0" * 64
    state_path.write_text(json.dumps(data))

    assert clock_guard.check_and_update(state_path).ok


def _FixedDatetime(fixed_value: datetime) -> type[datetime]:
    """Returns a datetime subclass whose .now() always returns fixed_value —
    used to monkeypatch clock_guard.datetime so check_and_update() sees a
    controlled "current time" instead of the real system clock. Subclassing
    datetime (rather than swapping in a plain object) keeps everything else
    (datetime.fromisoformat, arithmetic, etc.) working normally."""

    class _Fixed(datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: ARG003 - matches datetime.now signature
            return fixed_value

    return _Fixed


# ---------------------------------------------------------------------------
# Fingerprint module — supporting tests (not one of the 8 named scenarios,
# but load-bearing for "wrong machine" and machine-binding claims generally)
# ---------------------------------------------------------------------------

def test_fingerprint_is_deterministic_within_a_process():
    from licensing.fingerprint import compute_fingerprint

    a = compute_fingerprint()
    b = compute_fingerprint()
    assert a == b
    assert len(a) == 64  # SHA-256 hex digest


def test_fingerprint_raises_with_too_few_sources(monkeypatch):
    from licensing import fingerprint

    monkeypatch.setattr(fingerprint, "collect_identifiers", lambda: {"machine_guid": "only-one"})
    with pytest.raises(fingerprint.FingerprintError):
        fingerprint.compute_fingerprint(min_sources=2, use_cache=False)
