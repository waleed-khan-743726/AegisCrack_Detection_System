#!/usr/bin/env python
"""DEVELOPER-ONLY licensing utility.

Requires dev_keys/license_signing_key.pem — the private signing key, which
must never leave the developer's computer (see docs/licensing_guide.md).
This tool is not part of what ships to a client.

Usage:
    python tools/license_admin.py generate-keys
    python tools/license_admin.py issue --client "Acme Corp" --fingerprint <hex> --trial-days 30
    python tools/license_admin.py issue --client "Acme Corp" --fingerprint <hex> --permanent
    python tools/license_admin.py issue --client "Acme Corp" --fingerprint <hex> --expiry 2027-01-01
    python tools/license_admin.py renew --license path/to/client_license.lic --trial-days 30
    python tools/license_admin.py renew --license path/to/client_license.lic --expiry 2027-06-01
    python tools/license_admin.py revoke --license path/to/client_license.lic
    python tools/license_admin.py inspect --license path/to/client_license.lic
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from licensing.keys import DEFAULT_PRIVATE_KEY_PATH, DEFAULT_PUBLIC_KEY_PATH, generate_keypair, load_private_key, load_public_key
from licensing.license_model import (
    TamperedLicenseError,
    build_payload,
    load_license,
    save_license,
    sign_license,
    verify_signature,
)


def cmd_generate_keys(args: argparse.Namespace) -> None:
    generate_keypair()
    print(f"New Ed25519 keypair generated:")
    print(f"  Private key (KEEP SECRET, developer-only): {DEFAULT_PRIVATE_KEY_PATH}")
    print(f"  Public key  (ships with the application):  {DEFAULT_PUBLIC_KEY_PATH}")
    print("\nIMPORTANT: back up the private key somewhere safe. If it's lost, you")
    print("cannot issue new licenses or renewals for clients already on the old key,")
    print("and every previously-issued license would need reissuing under a new key.")


def cmd_issue(args: argparse.Namespace) -> None:
    private_key = load_private_key()

    if args.permanent:
        license_type, trial_days, expiry = "permanent", None, None
    elif args.trial_days is not None:
        license_type, trial_days, expiry = "trial", args.trial_days, None
    elif args.expiry is not None:
        license_type, trial_days, expiry = "fixed_expiry", None, date.fromisoformat(args.expiry)
    else:
        raise SystemExit("Specify exactly one of: --permanent, --trial-days N, --expiry YYYY-MM-DD")

    payload = build_payload(
        issued_to=args.client,
        hardware_fingerprint=args.fingerprint,
        license_type=license_type,
        trial_days=trial_days,
        expiry_date=expiry,
    )
    signed = sign_license(payload, private_key)

    output_path = Path(args.output) if args.output else Path(f"issued_licenses/{args.client.replace(' ', '_')}_{payload.license_id[:8]}.lic")
    save_license(signed, output_path)

    print(f"License issued: {output_path}")
    print(f"  Client:       {payload.issued_to}")
    print(f"  Type:         {payload.license_type}")
    print(f"  Fingerprint:  {payload.hardware_fingerprint}")
    print(f"  Issued:       {payload.issued_at}")
    print(f"  Expires:      {payload.expires_at or 'never (permanent)'}")
    print(f"\nSend ONLY this file to the client, as config/license.lic in their installation.")


def cmd_renew(args: argparse.Namespace) -> None:
    private_key = load_private_key()
    existing = load_license(Path(args.license))

    if args.trial_days is not None:
        license_type, trial_days, expiry = "trial", args.trial_days, None
    elif args.expiry is not None:
        license_type, trial_days, expiry = "fixed_expiry", None, date.fromisoformat(args.expiry)
    elif args.permanent:
        license_type, trial_days, expiry = "permanent", None, None
    else:
        raise SystemExit("Specify exactly one of: --permanent, --trial-days N, --expiry YYYY-MM-DD")

    payload = build_payload(
        issued_to=existing.payload.issued_to,
        hardware_fingerprint=existing.payload.hardware_fingerprint,
        license_type=license_type,
        trial_days=trial_days,
        expiry_date=expiry,
    )
    signed = sign_license(payload, private_key)

    output_path = Path(args.output) if args.output else Path(args.license)
    save_license(signed, output_path)
    print(f"License renewed: {output_path}")
    print(f"  New expiry: {payload.expires_at or 'never (permanent)'}")
    print(f"\nSend this file to the client to replace their config/license.lic.")


def cmd_revoke(args: argparse.Namespace) -> None:
    # "Revoke" offline means: issue a replacement that expired in the past.
    # There's no online revocation list this offline app can check — the
    # only way to invalidate a license the client already has is to ship
    # them a new file (or the developer manually deletes config/license.lic
    # on the client's machine) that fails the expiry check.
    private_key = load_private_key()
    existing = load_license(Path(args.license))

    payload = build_payload(
        issued_to=existing.payload.issued_to,
        hardware_fingerprint=existing.payload.hardware_fingerprint,
        license_type="fixed_expiry",
        expiry_date=date(2000, 1, 1),
    )
    # build_payload rejects a past expiry date (correctly, for `issue`) — so
    # revocation constructs the payload by hand instead of going through it.
    from dataclasses import replace
    payload = replace(payload, expires_at="2000-01-01")
    signed = sign_license(payload, private_key)

    output_path = Path(args.output) if args.output else Path(args.license).with_suffix(".revoked.lic")
    save_license(signed, output_path)
    print(f"Revocation replacement written: {output_path}")
    print("Replace the client's config/license.lic with this file to revoke access.")
    print("Note: this only takes effect once the client's installation loads this file —")
    print("there is no remote/online revocation for an offline application.")


def cmd_inspect(args: argparse.Namespace) -> None:
    public_key = load_public_key()
    signed = load_license(Path(args.license))
    try:
        verify_signature(signed, public_key)
        sig_status = "VALID (genuine, untampered)"
    except TamperedLicenseError as e:
        sig_status = f"INVALID: {e}"

    p = signed.payload
    print(f"License file:  {args.license}")
    print(f"Signature:     {sig_status}")
    print(f"License ID:    {p.license_id}")
    print(f"Issued to:     {p.issued_to}")
    print(f"Fingerprint:   {p.hardware_fingerprint}")
    print(f"Type:          {p.license_type}")
    print(f"Issued at:     {p.issued_at}")
    print(f"Expires at:    {p.expires_at or 'never (permanent)'}")
    print(f"Trial days:    {p.trial_days or 'n/a'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate-keys", help="Generate a new developer signing keypair (one-time setup)")
    p.set_defaults(func=cmd_generate_keys)

    p = sub.add_parser("issue", help="Issue a new license for a client")
    p.add_argument("--client", required=True, help="Client/organization name")
    p.add_argument("--fingerprint", required=True, help="Client's hardware fingerprint (from tools/collect_fingerprint.py)")
    p.add_argument("--trial-days", type=int, help="Issue a trial license expiring N days from today")
    p.add_argument("--permanent", action="store_true", help="Issue a permanent (never-expiring) license")
    p.add_argument("--expiry", help="Issue a license with a fixed expiry date (YYYY-MM-DD)")
    p.add_argument("--output", help="Output path (default: issued_licenses/<client>_<id>.lic)")
    p.set_defaults(func=cmd_issue)

    p = sub.add_parser("renew", help="Renew an existing license (same client/machine, new expiry)")
    p.add_argument("--license", required=True, help="Path to the existing license file")
    p.add_argument("--trial-days", type=int, help="Renew as a trial expiring N days from today")
    p.add_argument("--permanent", action="store_true", help="Renew as permanent")
    p.add_argument("--expiry", help="Renew with a fixed expiry date (YYYY-MM-DD)")
    p.add_argument("--output", help="Output path (default: overwrite the input license)")
    p.set_defaults(func=cmd_renew)

    p = sub.add_parser("revoke", help="Issue a replacement license that is already expired")
    p.add_argument("--license", required=True, help="Path to the license to revoke")
    p.add_argument("--output", help="Output path (default: <license>.revoked.lic)")
    p.set_defaults(func=cmd_revoke)

    p = sub.add_parser("inspect", help="Verify and print the contents of a license file")
    p.add_argument("--license", required=True)
    p.set_defaults(func=cmd_inspect)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
