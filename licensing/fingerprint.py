"""Stable hardware fingerprint for machine-bound licensing (Windows).

Combines several hardware/OS identifiers so the fingerprint survives minor
config changes (a driver update, a BIOS setting) and degrades gracefully if
any single source is unavailable (common on VMs, where BIOS/board UUIDs are
often generic placeholders) — but a wrong/absent value on a genuinely
different machine still produces a different hash, which is all machine
binding needs.

No destructive behaviour: this module only *reads* system information via
read-only PowerShell/registry queries. It never modifies, deletes, or writes
anything outside of the license system's own state files.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import winreg

# Values some VMs/OEM images report for an unset identifier — excluded so a
# fleet of otherwise-identical VM templates doesn't collapse to one fingerprint.
_JUNK_VALUES = {
    "", "none", "n/a", "na", "default string", "to be filled by o.e.m.",
    "system serial number", "0", "00000000-0000-0000-0000-000000000000",
    "ffffffff-ffff-ffff-ffff-ffffffffffff",
}


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value if value and value.lower() not in _JUNK_VALUES else None


# Absolute path, not just "powershell" — subprocess.run's direct CreateProcess
# lookup on Windows does not reliably search PATH the way a shell would,
# and this must work regardless of what process/PATH launched the app.
_POWERSHELL_EXE = os.path.join(
    os.environ.get("SystemRoot", r"C:\Windows"),
    "System32", "WindowsPowerShell", "v1.0", "powershell.exe",
)


#  CREATE_NO_WINDOW is required here, not just cosmetic: spawning a console
#  subprocess (powershell.exe) from a parent that has no attached console of
#  its own — e.g. this app run via `nohup ... &`, as a Windows service, or
#  detached from any terminal — hangs indefinitely without it, because the
#  child tries to attach to a console that doesn't exist. Reproduced directly
#  during development: identical calls returned instantly with a console
#  attached and hung forever when backgrounded/detached.
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _powershell_query(command: str) -> str | None:
    try:
        result = subprocess.run(
            [_POWERSHELL_EXE, "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True, text=True, timeout=10,
            creationflags=_CREATE_NO_WINDOW,
        )
        return _clean(result.stdout)
    except Exception:
        return None


def _machine_guid() -> str | None:
    """HKLM\\SOFTWARE\\Microsoft\\Cryptography\\MachineGuid — set once at
    Windows install time, the single most stable identifier available."""
    try:
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography")
        value, _ = winreg.QueryValueEx(key, "MachineGuid")
        return _clean(value)
    except OSError:
        return None


def _bios_uuid() -> str | None:
    return _powershell_query("(Get-CimInstance Win32_ComputerSystemProduct).UUID")


def _cpu_id() -> str | None:
    return _powershell_query("(Get-CimInstance Win32_Processor | Select-Object -First 1).ProcessorId")


def _motherboard_serial() -> str | None:
    return _powershell_query("(Get-CimInstance Win32_BaseBoard).SerialNumber")


def _disk_serial() -> str | None:
    return _powershell_query("(Get-CimInstance Win32_DiskDrive | Select-Object -First 1).SerialNumber")


def collect_identifiers() -> dict[str, str]:
    """Returns every identifier that was actually obtainable on this machine
    (source name -> value). Used both to build the fingerprint hash and to
    show a human-readable breakdown in the fingerprint-collection utility.

    The four PowerShell/CIM-backed queries run in parallel (each spawns its
    own subprocess and is independent) rather than sequentially — this alone
    cuts wall-clock time roughly 4x, from ~4-5s to ~1-1.5s, since each query
    takes about a second and none depend on another."""
    from concurrent.futures import ThreadPoolExecutor

    sources: dict[str, str | None] = {"machine_guid": _machine_guid()}
    subprocess_queries = {
        "bios_uuid": _bios_uuid,
        "cpu_id": _cpu_id,
        "motherboard_serial": _motherboard_serial,
        "disk_serial": _disk_serial,
    }
    with ThreadPoolExecutor(max_workers=len(subprocess_queries)) as pool:
        futures = {name: pool.submit(fn) for name, fn in subprocess_queries.items()}
        for name, future in futures.items():
            sources[name] = future.result()

    return {name: value for name, value in sources.items() if value is not None}


class FingerprintError(RuntimeError):
    """Raised when too few identifiers were obtainable to form a reliable,
    machine-specific fingerprint (e.g. a locked-down environment blocking
    every WMI query) — better to fail loudly than silently bind a license to
    a near-constant value shared by many machines."""


_cached_fingerprint: str | None = None


def compute_fingerprint(min_sources: int = 2, use_cache: bool = True) -> str:
    """SHA-256 hex digest over every available identifier, sorted so
    collection order never affects the result. Raises FingerprintError if
    fewer than `min_sources` identifiers were available.

    Cached for the lifetime of the process (use_cache=True, the default):
    this is called on every license check, including on every protected API
    request (see backend/api/licensing_dep.py), and each computation spawns
    several subprocesses (~1-1.5s even parallelized) — hardware identifiers
    cannot change while this process is running, so paying that cost on
    every request would be pure waste. Tests that need a fresh read pass
    use_cache=False.
    """
    global _cached_fingerprint
    if use_cache and _cached_fingerprint is not None:
        return _cached_fingerprint

    identifiers = collect_identifiers()
    if len(identifiers) < min_sources:
        raise FingerprintError(
            f"Only {len(identifiers)} hardware identifier(s) available "
            f"(need >= {min_sources}) — cannot compute a reliable fingerprint. "
            f"Found: {identifiers}"
        )
    canonical = "|".join(f"{name}={identifiers[name]}" for name in sorted(identifiers))
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    if use_cache:
        _cached_fingerprint = fingerprint
    return fingerprint
