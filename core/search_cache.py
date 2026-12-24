from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from core.config import DATA_DIR, LENS_CACHE_TTL_S

CACHE_DIR = DATA_DIR / "lens_cache"


def _path_for(jpeg_bytes: bytes) -> Path:
    digest = hashlib.sha256(jpeg_bytes).hexdigest()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{digest}.json"


def load_cached_search(jpeg_bytes: bytes):
    path = _path_for(jpeg_bytes)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if time.time() - float(payload.get("stored_at", 0)) > LENS_CACHE_TTL_S:
        path.unlink(missing_ok=True)
        return None
    return payload.get("rows") or []


def store_cached_search(jpeg_bytes: bytes, rows: list) -> None:
    path = _path_for(jpeg_bytes)
    path.write_text(json.dumps({"stored_at": time.time(), "rows": rows}), encoding="utf-8")
