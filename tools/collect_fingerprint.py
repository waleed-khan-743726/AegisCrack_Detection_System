#!/usr/bin/env python
"""CLIENT-SIDE utility: prints this machine's hardware fingerprint so it can
be sent to the developer to have a license issued for this specific computer.

This script only reads system information (registry MachineGuid, BIOS/CPU/
motherboard/disk identifiers via read-only WMI queries) — it does not modify
anything and does not require administrator privileges.

Usage:
    python tools/collect_fingerprint.py
    python tools/collect_fingerprint.py --save fingerprint.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from licensing.fingerprint import FingerprintError, collect_identifiers, compute_fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save", help="Also write the fingerprint to this file")
    args = parser.parse_args()

    print("Collecting hardware identifiers for this machine...\n")
    identifiers = collect_identifiers()
    for name, value in identifiers.items():
        print(f"  {name}: {value}")

    try:
        fingerprint = compute_fingerprint()
    except FingerprintError as e:
        print(f"\nERROR: {e}")
        print("Could not compute a reliable fingerprint on this machine. Contact the developer.")
        raise SystemExit(1)

    print(f"\nHardware fingerprint: {fingerprint}")
    print("\nSend this fingerprint to the developer to receive a license file bound to this computer.")

    if args.save:
        Path(args.save).write_text(fingerprint, encoding="utf-8")
        print(f"Saved to {args.save}")


if __name__ == "__main__":
    main()
