# Licensing System

Machine-bound, offline, cryptographically-signed licensing for the Concrete
Crack Detection & Analysis application. This document explains the whole
workflow — from generating your signing key through issuing, renewing, and
troubleshooting a client's license.

## How it works, in one paragraph

Every installation is bound to one computer's hardware fingerprint (a SHA-256
hash of several stable Windows/hardware identifiers). Only you, the
developer, hold the Ed25519 **private** signing key (`dev_keys/`, never
shipped). You use it to sign a small JSON license file containing the
client's name, their machine's fingerprint, and an expiry (or none, for a
permanent license). The application ships with only the **public** key
(`config/license_public_key.pem`), which can verify a signature was produced
by your private key but cannot create new ones. On every startup and every
protected API request, the app re-verifies the signature, checks the
fingerprint matches the current machine, checks the expiry, and checks the
system clock hasn't been wound backward. All of this happens with zero
network access.

## Which files go where

| File | Goes to client? | Notes |
|---|---|---|
| `dev_keys/license_signing_key.pem` | **NEVER** | The private key. If this leaks, anyone can forge licenses. Back it up somewhere safe and offline; if it's lost, you cannot renew or reissue for any existing client without asking them to re-copy a new public key too. |
| `config/license_public_key.pem` | Yes (ships with every install) | Lets the app verify licenses. Committed to the repo. |
| `config/license.lic` | Yes, one per client, individually issued | The signed license itself. Bound to that client's specific machine. |
| `tools/license_admin.py` | **NEVER** | Requires the private key to do anything useful; pointless (and a bad idea) to send to a client. |
| `tools/collect_fingerprint.py` | Yes | Client runs this once and sends you the output. |
| `issued_licenses/` | No (your own record-keeping) | Where `license_admin.py issue` saves a copy of everything you've issued, by default. |

## One-time setup (you, the developer)

```powershell
cd D:\Machine_learning_project
.venv\Scripts\Activate.ps1
python tools\license_admin.py generate-keys
```

This creates `dev_keys/license_signing_key.pem` (keep it secret and backed
up) and `config/license_public_key.pem` (ships with the app; already
committed for this project). Do this once, ever, unless you deliberately
decide to rotate keys — regenerating overwrites nothing (the tool refuses to
if a key already exists), so a rotation means deleting the old key first
and reissuing licenses for every existing client under the new key.

## Workflow: onboarding a new client

**1. Client collects their machine's fingerprint.** Send them
`tools/collect_fingerprint.py` (and this project's Python environment, or a
frozen standalone build). They run:

```powershell
python tools\collect_fingerprint.py --save fingerprint.txt
```

and send you the printed fingerprint (a 64-character hex string) or the
`fingerprint.txt` file.

**2. You issue a license.**

Trial (e.g. 30 days):
```powershell
python tools\license_admin.py issue --client "Acme Corp" --fingerprint <their-fingerprint> --trial-days 30
```

Permanent:
```powershell
python tools\license_admin.py issue --client "Acme Corp" --fingerprint <their-fingerprint> --permanent
```

Fixed expiration date:
```powershell
python tools\license_admin.py issue --client "Acme Corp" --fingerprint <their-fingerprint> --expiry 2027-01-01
```

This writes a `.lic` file (default: `issued_licenses/Acme_Corp_<id>.lic`).

**3. Send the client ONLY that `.lic` file.** They place it at
`config/license.lic` in their installation. That's the entire client-side
setup — no activation server, no internet call, nothing else to configure.

## Renewing an expired or soon-to-expire license

You need the client's existing `.lic` file back (or just their machine
fingerprint, to issue a fresh one — either works; `renew` is a convenience
that reuses the client name/fingerprint already in the file):

```powershell
python tools\license_admin.py renew --license path\to\client.lic --trial-days 30
python tools\license_admin.py renew --license path\to\client.lic --permanent
python tools\license_admin.py renew --license path\to\client.lic --expiry 2028-01-01
```

Send the client the renewed file to replace their `config/license.lic`.

## Replacing a lost or corrupted license

Same as renewal — you don't need their old file if you kept a copy under
`issued_licenses/` (or any record of their client name + fingerprint). Just
run `issue` again with the same fingerprint and send the new file.

## Revoking a license

There's no online revocation for an offline app — the only lever you have is
what file the client's installation reads. `license_admin.py revoke`
generates a same-fingerprint replacement license that's already expired:

```powershell
python tools\license_admin.py revoke --license path\to\client.lic
```

Send the client this file to replace their `config/license.lic`, or if you
have direct access to their machine, delete `config/license.lic` yourself.

## Inspecting a license file

```powershell
python tools\license_admin.py inspect --license path\to\some.lic
```

Verifies the signature and prints every field — useful for confirming what
you actually sent someone, or diagnosing a support request.

## Changing an expiration date

There's no in-place edit (that would require the private key to re-sign
regardless) — use `renew` with the new `--expiry`, `--trial-days`, or
`--permanent`, which issues a fresh, correctly-signed replacement.

## Machine binding: what happens if a client copies the project folder

The hardware fingerprint (`licensing/fingerprint.py`) combines the Windows
installation GUID, BIOS UUID, CPU ID, motherboard serial, and disk serial
into one SHA-256 hash. Copying the project directory to a second computer
carries the `.lic` file along, but that second computer computes a different
fingerprint — the app detects the mismatch and shows a "License bound to
another computer" screen with instructions to contact you, without deleting,
corrupting, or locking anything. This is enough to make casual copying
between machines non-functional; it is not designed to resist a
sophisticated attacker with full access to the source code and admin rights
on their own machine (no offline licensing scheme can be — see the
"Threat model" note below).

## Clock rollback protection

Every check compares the current system time against the latest timestamp
the app has ever legitimately observed (stored, integrity-tagged, in
`config/.license_clock_state.json`). Winding the clock back by more than 5
minutes (a tolerance for ordinary NTP jitter/DST) is treated as a rollback
attempt and blocks execution with a clear message asking the user to correct
their clock. The stored timestamp always advances forward and is tagged with
an HMAC keyed to that machine's own hardware fingerprint.

**Threat model note:** this is "reasonable detection of obvious rollback
attempts," as scoped in the original requirement — not a cryptographic
guarantee. An offline application fundamentally has no trusted time source
to check against. A user who deletes `config/.license_clock_state.json`
resets the rollback baseline; this is an inherent limitation of any
offline-only anti-rollback scheme, not a bug.

## UI states the client will see

| Screen | When |
|---|---|
| Normal app + amber "Trial mode — N days remaining" banner | Valid trial license |
| Normal app, no banner | Valid permanent or fixed-expiry license |
| Full-screen "License expired" | Past the expiry date |
| Full-screen "No license found" (shows this machine's fingerprint) | `config/license.lic` missing |
| Full-screen "Invalid license" | Signature doesn't verify (tampered, corrupted, or forged) |
| Full-screen "License bound to another computer" (shows this machine's fingerprint) | Fingerprint mismatch |
| Full-screen "System clock issue detected" | Clock rolled back |

## Backend enforcement

`GET /api/license/status` and `GET /api/license/fingerprint` are always
reachable (the frontend needs them to know what to show). Every other
endpoint that does real work — `/api/analyze`, calibration recompute, image
rendering, report downloads — is gated by
`backend/api/licensing_dep.py:require_valid_license`, re-checked on **every
request**, not just at startup. The ONNX model itself is never loaded
(`backend/api/routes.py:get_pipeline`) unless the license is valid at that
moment.

## Running the tests

```powershell
python -m pytest tests\unit\test_licensing.py -v
```

Covers: valid (permanent + trial), expired, future-dated, tampered content,
tampered signature, forged-key, wrong machine, missing license, missing
public key, renewal (from trial and from expired), and clock rollback
(detection, normal forward movement, small jitter tolerance, and tampered
state-file recovery) — 21 tests total, all against the real Ed25519
signing/verification code, not mocked crypto.
