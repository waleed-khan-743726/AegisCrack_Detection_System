"""Ed25519 key management.

Ed25519 (not RSA) — smaller keys/signatures, faster verification (matters
since the client app verifies a license on every startup and every protected
request), and it's the currently-recommended default for new systems needing
public-key signatures. Implemented via the `cryptography` package's audited
primitives — no hand-rolled crypto.

Key separation is the whole security model here:
  - The PRIVATE key lives only under dev_keys/ on the developer's machine and
    is used solely by tools/license_admin.py to sign licenses. It must never
    be committed to git or shipped to a client (see .gitignore and
    docs/licensing_guide.md).
  - The PUBLIC key ships inside the application (config/license_public_key.pem)
    and is used only to verify signatures — possessing it lets you check a
    license is genuine, not create one.
"""
from __future__ import annotations

from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRIVATE_KEY_PATH = PROJECT_ROOT / "dev_keys" / "license_signing_key.pem"
DEFAULT_PUBLIC_KEY_PATH = PROJECT_ROOT / "config" / "license_public_key.pem"


def generate_keypair(private_key_path: Path = DEFAULT_PRIVATE_KEY_PATH, public_key_path: Path = DEFAULT_PUBLIC_KEY_PATH) -> None:
    """Generates a new Ed25519 keypair. Refuses to overwrite an existing
    private key (that would silently invalidate every license already issued
    with the old key) — delete it explicitly first if a real key rotation is
    intended."""
    if private_key_path.exists():
        raise FileExistsError(
            f"{private_key_path} already exists — refusing to overwrite a signing key. "
            "Every license signed with the existing key would stop verifying. "
            "Delete it explicitly first if you really intend to rotate keys."
        )

    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()

    private_key_path.parent.mkdir(parents=True, exist_ok=True)
    public_key_path.parent.mkdir(parents=True, exist_ok=True)

    private_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_bytes = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    private_key_path.write_bytes(private_bytes)
    public_key_path.write_bytes(public_bytes)


def load_private_key(path: Path = DEFAULT_PRIVATE_KEY_PATH) -> Ed25519PrivateKey:
    if not path.exists():
        raise FileNotFoundError(
            f"No signing key at {path}. This is expected on a CLIENT machine — the "
            "private key never leaves the developer's computer. If you ARE the "
            "developer and this key is missing, run tools/license_admin.py generate-keys."
        )
    key = serialization.load_pem_private_key(path.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError(f"{path} does not contain an Ed25519 private key")
    return key


def load_public_key(path: Path = DEFAULT_PUBLIC_KEY_PATH) -> Ed25519PublicKey:
    if not path.exists():
        raise FileNotFoundError(f"No public key at {path} — the application cannot verify licenses without it.")
    key = serialization.load_pem_public_key(path.read_bytes())
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError(f"{path} does not contain an Ed25519 public key")
    return key
