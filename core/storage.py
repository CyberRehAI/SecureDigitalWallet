"""Encrypted image vault storage and strict upload validation."""
from __future__ import annotations

import base64
import hashlib
import hmac
import io
import os
from pathlib import Path
from typing import Tuple

from PIL import Image, UnidentifiedImageError

from core.config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    KEY_FILE,
    LIVE_CACHE_DIR,
    LIVE_CACHE_RETENTION_DAYS,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
    VAULT_DIR,
)

try:
    from cryptography.fernet import Fernet
    HAS_CRYPTOGRAPHY = True
except ImportError:
    Fernet = None  # type: ignore
    HAS_CRYPTOGRAPHY = False


class VaultValidationError(ValueError):
    """Raised when an uploaded image fails type, size, or integrity validation."""


def _load_or_create_key() -> bytes:
    if KEY_FILE.exists():
        try:
            KEY_FILE.chmod(0o600)
        except OSError:
            pass
        return KEY_FILE.read_bytes().strip()
    if HAS_CRYPTOGRAPHY:
        key = Fernet.generate_key()
    else:
        key = base64.urlsafe_b64encode(os.urandom(32))
    KEY_FILE.write_bytes(key)
    try:
        KEY_FILE.chmod(0o600)
    except OSError:
        pass
    return key


def _fallback_keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def encrypt_bytes(plaintext: bytes) -> bytes:
    """Encrypt raw image bytes using Fernet (AES-128-CBC + HMAC-SHA256)."""
    key = _load_or_create_key()
    if HAS_CRYPTOGRAPHY:
        return b"FERNET:" + Fernet(key).encrypt(plaintext)
    nonce = os.urandom(16)
    stream = _fallback_keystream(key, nonce, len(plaintext))
    ciphertext = bytes(a ^ b for a, b in zip(plaintext, stream))
    tag = hmac.new(key, nonce + ciphertext, hashlib.sha256).digest()
    return b"FALLBK:" + nonce + tag + ciphertext


def decrypt_bytes(blob: bytes) -> bytes:
    """Decrypt vault-stored image bytes."""
    key = _load_or_create_key()
    if blob.startswith(b"FERNET:"):
        if not HAS_CRYPTOGRAPHY:
            raise RuntimeError("cryptography package required to decrypt Fernet blob.")
        return Fernet(key).decrypt(blob[7:])
    if blob.startswith(b"FALLBK:"):
        payload = blob[7:]
        nonce, tag, ciphertext = payload[:16], payload[16:48], payload[48:]
        expected = hmac.new(key, nonce + ciphertext, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected):
            raise ValueError("Vault ciphertext integrity verification failed.")
        stream = _fallback_keystream(key, nonce, len(ciphertext))
        return bytes(a ^ b for a, b in zip(ciphertext, stream))
    raise ValueError("Unknown vault encryption envelope.")


def validate_uploaded_image(
    filename: str, content_type: str, raw_bytes: bytes
) -> Tuple[str, int, Tuple[int, int]]:
    """
    Validate file extension, MIME type, byte size, and actual decoded image structure.
    Returns (normalized_mime, byte_size, (width, height)).
    """
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise VaultValidationError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}."
        )

    if content_type and content_type.lower() not in ALLOWED_MIME_TYPES:
        raise VaultValidationError(
            f"Unsupported MIME type '{content_type}'. Allowed: {sorted(ALLOWED_MIME_TYPES)}."
        )

    size = len(raw_bytes)
    if size == 0:
        raise VaultValidationError("Uploaded file is empty.")
    if size > MAX_UPLOAD_BYTES:
        raise VaultValidationError(
            f"File size ({size / (1024*1024):.2f} MB) exceeds limit ({MAX_UPLOAD_BYTES // (1024*1024)} MB)."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img2:
            dims = img2.size
            fmt = (img2.format or "").upper()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise VaultValidationError(f"Corrupted or invalid image file: {exc}") from exc

    w, h = dims
    if w * h > MAX_IMAGE_PIXELS:
        raise VaultValidationError(f"Image dimensions {w}x{h} exceed the pixel limit.")
    decoded_ext = {"JPEG": {".jpg", ".jpeg"}, "PNG": {".png"}, "WEBP": {".webp"}}
    if fmt in decoded_ext and ext not in decoded_ext[fmt]:
        raise VaultValidationError("File extension does not match decoded image format.")

    mime_map = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
    if fmt not in mime_map:
        raise VaultValidationError(f"Decoded image format '{fmt}' is not permitted.")

    return mime_map[fmt], size, dims


def save_encrypted_image(image_id: str, raw_bytes: bytes) -> Path:
    """Encrypt and write original image bytes to the protected vault directory."""
    dest = VAULT_DIR / f"{image_id}.enc"
    dest.write_bytes(encrypt_bytes(raw_bytes))
    return dest


def _resolve_vault_path(encrypted_path: str | Path) -> Path:
    """Resolve stored vault path, falling back to current VAULT_DIR if the project folder moved."""
    p = Path(encrypted_path)
    if p.exists():
        return p
    relocated = VAULT_DIR / p.name
    if relocated.exists():
        return relocated
    return p


def load_decrypted_image_bytes(encrypted_path: str | Path) -> bytes:
    """Read and decrypt an image from the encrypted vault."""
    return decrypt_bytes(_resolve_vault_path(encrypted_path).read_bytes())


def delete_encrypted_image(encrypted_path: str | Path) -> bool:
    """Securely remove an encrypted image file from disk."""
    p = _resolve_vault_path(encrypted_path)
    if p.exists():
        p.unlink()
        return True
    return False


def purge_stale_live_cache() -> int:
    """Delete live-cache files older than LIVE_CACHE_RETENTION_DAYS. Returns deleted count."""
    import time

    if not LIVE_CACHE_DIR.exists():
        return 0
    cutoff = time.time() - (LIVE_CACHE_RETENTION_DAYS * 24 * 60 * 60)
    deleted = 0
    for path in LIVE_CACHE_DIR.rglob("*"):
        if not path.is_file():
            continue
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
                deleted += 1
        except OSError:
            continue
    return deleted
