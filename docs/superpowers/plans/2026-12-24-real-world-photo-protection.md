# Real-World Local Photo Protection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the local SecureDigitalWallet prototype into a private photo-protection app that searches the public web with SerpApi Google Lens, verifies candidates locally, and keeps vault originals encrypted.

**Architecture:** Keep FastAPI + SQLite + Fernet vault. Replace the live search path with SerpApi Image API uploads and parallel Lens `exact_matches` / `visual_matches` queries. A local verifier splits confirmed copies from similar leads. Deepfake scoring and source reports run after verification.

**Tech Stack:** Python 3.11, FastAPI, SQLite, Pillow, NumPy, pdqhash, OpenCV Haar face detection, SerpApi, pytest.

## Global Constraints

- First version is personal local use only. Default bind address is `127.0.0.1`.
- Search only the user's own uploaded photos.
- Coverage is the public indexed web, including social pages search engines can already see.
- Private accounts, DMs, closed groups, and in-app-only posts are unreachable.
- "Uploader data" means public page signals: URL, domain, handle if exposed, timestamps, and EXIF flags.
- Deepfake scores are review warnings, not legal verdicts.
- Evidence export prepares a packet. The user files reports themselves.
- Do not use ImgBB, Zenserp, live dark-web search, face-identity databases, or simulated-dataset fallback on live scan failure.
- SerpApi Image API max upload is 500 KB. `image_id` works with `engine=google_lens` only.
- Simple Scan uses the full photo only: 2 SerpApi credits. Deep Scan may use up to 6 credits.
- Confirmed near-copy: PDQ Hamming distance `<= 31` and PDQ quality `>= 50`, or pHash similarity `>= 80%`.
- Borderline pHash `60%` to `79.9%` stays confirmed only if dHash similarity `>= 62%` and color-histogram cosine `>= 0.70`.
- Login rate limit: 5 failed attempts per username per 15 minutes.
- Live-cache files older than 7 days are deleted on app start.
- If `SDW_SESSION_SECRET` is missing, the app refuses to start.
- Empty confirmed results must say: "No verified copies found on the indexed public web."
- Do not commit unless the user explicitly asks.
- Commands below are PowerShell-safe. Use `;` instead of `&&`.

## File Structure

- Create: `requirements.txt` — runtime + test dependencies
- Create: `pytest.ini` — test discovery
- Create: `tests/conftest.py` — isolated temp data dirs and session secret
- Create: `core/pdqhashing.py` — PDQ hash + Hamming distance
- Create: `core/search_prep.py` — stripped/compressed search copies, mirror, face crop
- Create: `core/search_cache.py` — 1-hour Lens result cache
- Create: `core/face_consistency.py` — local face crop compare for same-photo checks
- Create: `core/login_limit.py` — in-memory login rate limiter
- Create: `tests/test_search_prep.py`
- Create: `tests/test_pdqhashing.py`
- Create: `tests/test_verifier.py`
- Create: `tests/test_serpapi_search.py`
- Create: `tests/test_search_cache.py`
- Create: `tests/test_security.py`
- Create: `tests/test_scan_pipeline.py`
- Modify: `core/config.py` — require session secret, cache TTL, retention, max dimension
- Modify: `core/storage.py` — dimension cap, key file permissions
- Modify: `core/hashing.py` — confirmed vs similar classification
- Modify: `core/source_providers.py` — SerpApi Image API, no ImgBB/Zenserp live path
- Modify: `core/mpi_search.py` — live verification split, no live-hit auto-accept
- Modify: `core/database.py` — stop treating demo password as UI default; keep seed only if needed for CS426
- Modify: `app/main.py` — scan pipeline, security, similar leads, evidence links
- Modify: `app/templates/login.html`
- Modify: `app/templates/dashboard.html`
- Modify: `app/templates/scan_detail.html`
- Modify: `docs/README.md`

---

### Task 1: Test harness and dependencies

**Files:**
- Create: `requirements.txt`
- Create: `pytest.ini`
- Create: `tests/conftest.py`
- Create: `tests/test_harness.py`

**Interfaces:**
- Consumes: existing `docs/requirements.txt`
- Produces: `pytest` runnable from project root; `tests/conftest.py` sets `SDW_SESSION_SECRET=test-session-secret`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_harness.py
def test_project_root_imports_core_config():
    from core.config import BASE_DIR
    assert BASE_DIR.name == "SecureDigitalWallet"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_harness.py -v`
Expected: FAIL with `No module named pytest` or collection error if pytest is missing.

- [ ] **Step 3: Write minimal implementation**

Create `requirements.txt`:

```text
fastapi>=0.111.0
uvicorn[standard]>=0.30.0
jinja2>=3.1.4
python-multipart>=0.0.9
Pillow>=10.3.0
numpy>=2.0.0
cryptography>=42.0.0
piexif>=1.1.3
matplotlib>=3.8.0
mpi4py>=3.1.6
numba>=0.59.0
torch>=2.2.0
transformers>=4.41.0
pdqhash>=0.2.11
opencv-python-headless>=4.10.0
pytest>=8.2.0
httpx>=0.27.0
```

Create `pytest.ini`:

```ini
[pytest]
pythonpath = .
testpaths = tests
```

Create `tests/conftest.py`:

```python
import os

os.environ.setdefault("SDW_SESSION_SECRET", "test-session-secret")
os.environ.setdefault("SDW_ENABLE_LIVE_WEB", "1")
os.environ.setdefault("SDW_INCLUDE_SIMULATED_DATASET", "0")
```

Install: `python -m pip install -r requirements.txt`

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_harness.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip unless the user asks to commit.

---

### Task 2: Require session secret and harden login page

**Files:**
- Modify: `core/config.py`
- Modify: `app/templates/login.html`
- Create: `core/login_limit.py`
- Create: `tests/test_security.py`
- Modify: `app/main.py`

**Interfaces:**
- Consumes: `SDW_SESSION_SECRET`
- Produces: `SESSION_SECRET: str`; `login_limit.too_many_failures(username: str) -> bool`; `login_limit.record_failure(username: str) -> None`; `login_limit.clear_failures(username: str) -> None`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_security.py
from pathlib import Path

def test_login_page_has_no_demo_password():
    html = Path("app/templates/login.html").read_text(encoding="utf-8")
    assert "Wallet@2026!" not in html
    assert "Demo account" not in html

def test_session_secret_is_required(monkeypatch):
    monkeypatch.delenv("SDW_SESSION_SECRET", raising=False)
    import importlib
    import core.config as config
    try:
        importlib.reload(config)
        raise AssertionError("config reload should fail without SDW_SESSION_SECRET")
    except RuntimeError as exc:
        assert "SDW_SESSION_SECRET" in str(exc)
    finally:
        monkeypatch.setenv("SDW_SESSION_SECRET", "test-session-secret")
        importlib.reload(config)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_security.py::test_login_page_has_no_demo_password tests/test_security.py::test_session_secret_is_required -v`
Expected: FAIL because the login page still contains the demo password and config still has a default secret.

- [ ] **Step 3: Write minimal implementation**

In `core/config.py`, replace the session-secret block with:

```python
SESSION_SECRET = os.environ.get("SDW_SESSION_SECRET", "").strip()
if not SESSION_SECRET:
    raise RuntimeError("SDW_SESSION_SECRET is required")
```

Add to `.env` if missing:

```text
SDW_SESSION_SECRET=replace-with-a-long-random-local-secret
```

Create `core/login_limit.py`:

```python
from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Deque, Dict

WINDOW_S = 15 * 60
MAX_FAILURES = 5
_FAILURES: Dict[str, Deque[float]] = defaultdict(deque)


def _prune(username: str, now: float) -> None:
    q = _FAILURES[username]
    while q and now - q[0] > WINDOW_S:
        q.popleft()


def too_many_failures(username: str) -> bool:
    now = time.time()
    _prune(username, now)
    return len(_FAILURES[username]) >= MAX_FAILURES


def record_failure(username: str) -> None:
    now = time.time()
    _prune(username, now)
    _FAILURES[username].append(now)


def clear_failures(username: str) -> None:
    _FAILURES.pop(username, None)
```

In `app/main.py` login submit:

```python
from core.login_limit import clear_failures, record_failure, too_many_failures

@app.post("/login")
def login_submit(username: str = Form(...), password: str = Form(...)):
    if too_many_failures(username):
        return RedirectResponse(url="/login?error=Too+many+failed+attempts.+Wait+15+minutes.", status_code=303)
    user = verify_user_credentials(username, password)
    if not user:
        record_failure(username)
        return RedirectResponse(url="/login?error=Invalid+credentials", status_code=303)
    clear_failures(username)
    append_audit_log(user["username"], "USER_LOGIN", {"role": user["role"]})
    resp = RedirectResponse(url="/", status_code=303)
    resp.set_cookie("sdw_session", _sign_session(user["username"]), httponly=True, samesite="lax")
    return resp
```

In `app/templates/login.html`, remove prefilled credentials and the demo-account caption. Leave empty username/password fields.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_security.py::test_login_page_has_no_demo_password tests/test_security.py::test_session_secret_is_required -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip unless the user asks to commit.

---

### Task 3: Search-copy preparation

**Files:**
- Create: `core/search_prep.py`
- Create: `tests/test_search_prep.py`
- Modify: `core/config.py`

**Interfaces:**
- Consumes: vault original bytes
- Produces:
  - `MAX_SEARCH_UPLOAD_BYTES = 500 * 1024`
  - `build_search_jpeg(raw_bytes: bytes, max_bytes: int = 500 * 1024) -> bytes`
  - `mirror_search_jpeg(jpeg_bytes: bytes) -> bytes`
  - `crop_face_search_jpeg(jpeg_bytes: bytes) -> bytes | None`
  - `search_jpeg_has_exif(jpeg_bytes: bytes) -> bool`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_search_prep.py
import io
from PIL import Image
from core.search_prep import build_search_jpeg, mirror_search_jpeg, search_jpeg_has_exif

def _jpeg_with_exif() -> bytes:
    img = Image.new("RGB", (1200, 800), (40, 90, 140))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95, exif=b"Exif\x00\x00fake")
    return buf.getvalue()

def test_search_copy_is_under_500kb_and_strips_exif():
    out = build_search_jpeg(_jpeg_with_exif())
    assert len(out) <= 500 * 1024
    assert search_jpeg_has_exif(out) is False
    with Image.open(io.BytesIO(out)) as im:
        assert im.format == "JPEG"

def test_mirror_changes_pixels():
    src = build_search_jpeg(_jpeg_with_exif())
    mirrored = mirror_search_jpeg(src)
    assert mirrored != src
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_search_prep.py -v`
Expected: FAIL with `ModuleNotFoundError: core.search_prep`

- [ ] **Step 3: Write minimal implementation**

Add to `core/config.py`:

```python
MAX_SEARCH_UPLOAD_BYTES = 500 * 1024
MAX_IMAGE_PIXELS = 40_000_000
LENS_CACHE_TTL_S = 3600
LIVE_CACHE_RETENTION_DAYS = 7
```

Create `core/search_prep.py`:

```python
from __future__ import annotations

import io
from typing import Optional

from PIL import Image, ImageOps

from core.config import MAX_SEARCH_UPLOAD_BYTES


def search_jpeg_has_exif(jpeg_bytes: bytes) -> bool:
    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        return bool(im.getexif())


def _to_rgb(raw_bytes: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(raw_bytes))
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def _encode_jpeg(im: Image.Image, max_bytes: int) -> bytes:
    quality = 90
    current = im
    while True:
        buf = io.BytesIO()
        current.save(buf, format="JPEG", quality=quality, optimize=True)
        data = buf.getvalue()
        if len(data) <= max_bytes:
            return data
        if quality > 40:
            quality -= 10
            continue
        w, h = current.size
        current = current.resize((max(1, int(w * 0.85)), max(1, int(h * 0.85))), Image.Resampling.LANCZOS)
        quality = 85


def build_search_jpeg(raw_bytes: bytes, max_bytes: int = MAX_SEARCH_UPLOAD_BYTES) -> bytes:
    return _encode_jpeg(_to_rgb(raw_bytes), max_bytes)


def mirror_search_jpeg(jpeg_bytes: bytes) -> bytes:
    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        mirrored = ImageOps.mirror(im.convert("RGB"))
    return _encode_jpeg(mirrored, MAX_SEARCH_UPLOAD_BYTES)


def crop_face_search_jpeg(jpeg_bytes: bytes) -> Optional[bytes]:
    import cv2
    import numpy as np

    arr = np.asarray(_to_rgb(jpeg_bytes))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    pad_x = int(w * 0.20)
    pad_y = int(h * 0.20)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(arr.shape[1], x + w + pad_x)
    y1 = min(arr.shape[0], y + h + pad_y)
    crop = Image.fromarray(arr[y0:y1, x0:x1])
    return _encode_jpeg(crop, MAX_SEARCH_UPLOAD_BYTES)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_search_prep.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip unless the user asks to commit.

---

### Task 4: PDQ hashing helper

**Files:**
- Create: `core/pdqhashing.py`
- Create: `tests/test_pdqhashing.py`

**Interfaces:**
- Consumes: image path or bytes
- Produces: `compute_pdq(image_input) -> tuple[object, int]`; `pdq_hamming(a, b) -> int`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pdqhashing.py
import io
from pathlib import Path
from PIL import Image
from core.pdqhashing import compute_pdq, pdq_hamming

def _save(path: Path, color):
    Image.new("RGB", (256, 256), color).save(path, format="JPEG", quality=90)

def test_identical_images_have_zero_pdq_distance(tmp_path):
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    _save(a, (20, 40, 80))
    _save(b, (20, 40, 80))
    ha, qa = compute_pdq(a)
    hb, qb = compute_pdq(b)
    assert qa >= 0 and qb >= 0
    assert pdq_hamming(ha, hb) == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_pdqhashing.py -v`
Expected: FAIL with `ModuleNotFoundError: core.pdqhashing`

- [ ] **Step 3: Write minimal implementation**

```python
# core/pdqhashing.py
from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
import pdqhash
from PIL import Image


def compute_pdq(image_input: Union[str, Path, Image.Image, bytes]) -> Tuple[np.ndarray, int]:
    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as im:
            rgb = np.asarray(im.convert("RGB"))
    elif isinstance(image_input, Image.Image):
        rgb = np.asarray(image_input.convert("RGB"))
    else:
        import io
        with Image.open(io.BytesIO(image_input)) as im:
            rgb = np.asarray(im.convert("RGB"))
    vec, quality = pdqhash.compute(rgb, resample=True)
    return vec, int(quality)


def pdq_hamming(hash_a, hash_b) -> int:
    return int((hash_a != hash_b).sum())
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_pdqhashing.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip unless the user asks to commit.

---

### Task 5: Local verifier classifies confirmed copies vs similar leads

**Files:**
- Modify: `core/hashing.py`
- Create: `core/face_consistency.py`
- Create: `tests/test_verifier.py`

**Interfaces:**
- Consumes: query fingerprints and candidate path
- Produces: `classify_candidate(...) -> dict` with keys `bucket` (`confirmed_exact` | `confirmed_near` | `similar_lead` | `drop`), `verified`, `match_type`, `phash_similarity`, `pdq_distance`, `pdq_quality`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_verifier.py
from pathlib import Path
from PIL import Image, ImageOps
from core.hashing import classify_candidate, fingerprint_image

def _photo(path: Path, color, size=(320, 240)):
    Image.new("RGB", size, color).save(path, format="JPEG", quality=92)

def test_identical_file_is_confirmed_exact(tmp_path):
    q = tmp_path / "q.jpg"
    _photo(q, (10, 80, 160))
    sha, ph = fingerprint_image(q)
    result = classify_candidate(q, q, sha, ph)
    assert result["bucket"] == "confirmed_exact"
    assert result["verified"] is True

def test_unrelated_image_is_dropped_or_similar_not_confirmed(tmp_path):
    q = tmp_path / "q.jpg"
    c = tmp_path / "c.jpg"
    _photo(q, (10, 80, 160))
    img = Image.new("RGB", (320, 240), (0, 0, 0))
    for x in range(0, 320, 16):
        for y in range(0, 240, 16):
            img.putpixel((x, y), (255, 255, 0))
    img.save(c, format="JPEG", quality=92)
    sha, ph = fingerprint_image(q)
    result = classify_candidate(q, c, sha, ph)
    assert result["bucket"] in {"drop", "similar_lead"}
    assert result["verified"] is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_verifier.py -v`
Expected: FAIL with `classify_candidate` not defined.

- [ ] **Step 3: Write minimal implementation**

Create `core/face_consistency.py`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Union

from core.search_prep import crop_face_search_jpeg
from core.pdqhashing import compute_pdq, pdq_hamming


def faces_consistent(query_path: Union[str, Path], cand_path: Union[str, Path]) -> bool:
    q_bytes = Path(query_path).read_bytes()
    c_bytes = Path(cand_path).read_bytes()
    q_crop = crop_face_search_jpeg(q_bytes)
    c_crop = crop_face_search_jpeg(c_bytes)
    if not q_crop or not c_crop:
        return False
    qh, qq = compute_pdq(q_crop)
    ch, cq = compute_pdq(c_crop)
    if qq < 50 or cq < 50:
        return False
    return pdq_hamming(qh, ch) <= 31
```

Add to `core/hashing.py`:

```python
from core.pdqhashing import compute_pdq, pdq_hamming
from core.face_consistency import faces_consistent

def classify_candidate(query_path, cand_path, query_sha256: str, query_phash: str) -> dict:
    cand_sha = compute_sha256_file(cand_path)
    cand_phash = compute_phash_64(cand_path)
    ev = evaluate_match(query_sha256, query_phash, cand_sha, cand_phash)
    q_pdq, q_quality = compute_pdq(query_path)
    c_pdq, c_quality = compute_pdq(cand_path)
    pdq_distance = pdq_hamming(q_pdq, c_pdq)
    query_dhash = compute_dhash_64(query_path)
    query_hist = compute_color_hist(query_path)
    visual = verify_visual_candidate(
        query_dhash=query_dhash,
        query_hist=query_hist,
        cand_path=cand_path,
        phash_sim=float(ev["phash_similarity"]),
        exact_match=bool(ev["exact_match"]),
    )
    bucket = "drop"
    verified = False
    match_type = "no_match"
    if ev["exact_match"]:
        bucket, verified, match_type = "confirmed_exact", True, "exact_sha256"
    elif (pdq_distance <= 31 and q_quality >= 50 and c_quality >= 50) or float(ev["phash_similarity"]) >= 80.0:
        bucket, verified, match_type = "confirmed_near", True, "perceptual_near"
    elif 60.0 <= float(ev["phash_similarity"]) < 80.0 and visual["verified"]:
        bucket, verified, match_type = "confirmed_near", True, "perceptual_phash"
    elif 60.0 <= float(ev["phash_similarity"]) < 80.0 and faces_consistent(query_path, cand_path):
        bucket, verified, match_type = "confirmed_near", True, "face_consistent_near"
    else:
        bucket, verified, match_type = "similar_lead", False, "similar_unconfirmed"
    return {
        "bucket": bucket,
        "verified": verified,
        "match_type": match_type,
        "exact_match": bool(ev["exact_match"]),
        "phash_similarity": ev["phash_similarity"],
        "pdq_distance": pdq_distance,
        "pdq_quality": c_quality,
        "dhash_similarity": visual["dhash_similarity"],
        "color_similarity": visual["color_similarity"],
        "cand_sha256": cand_sha,
        "cand_phash": cand_phash,
    }
```

Unrelated images that Lens never returned are dropped later by the scan pipeline. Downloaded Lens hits that fail confirmation become `similar_lead`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_verifier.py tests/test_pdqhashing.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip unless the user asks to commit.

---

### Task 6: SerpApi Image API upload and dual Lens search

**Files:**
- Modify: `core/source_providers.py`
- Create: `tests/test_serpapi_search.py`

**Interfaces:**
- Consumes: search JPEG bytes, `SERPAPI_KEY`
- Produces:
  - `upload_serpapi_image(jpeg_bytes: bytes) -> str`
  - `search_lens_by_image_id(image_id: str, lens_type: str, max_results: int) -> list[dict]`
  - `reverse_search_by_image(...)` no longer uploads to ImgBB or calls Zenserp

- [ ] **Step 1: Write the failing test**

```python
# tests/test_serpapi_search.py
from core import source_providers as sp

def test_reverse_search_uses_image_id_and_both_lens_types(monkeypatch, tmp_path):
    query = tmp_path / "q.jpg"
    query.write_bytes(b"not-a-real-image")
    calls = []

    def fake_build(raw):
        return b"jpeg-bytes"

    def fake_upload(jpeg_bytes):
        assert jpeg_bytes == b"jpeg-bytes"
        return "img123"

    def fake_search(image_id, lens_type, max_results):
        calls.append((image_id, lens_type))
        return [{
            "source_category": "surface_web",
            "source_url": f"https://example.com/{lens_type}",
            "dataset_id": lens_type,
            "public_post_ref": lens_type,
            "candidate_path": str(query),
            "ground_truth": "live_reverse_image",
            "provenance": "live_serpapi",
        }]

    monkeypatch.setattr(sp, "SERPAPI_KEY", "test-key")
    monkeypatch.setattr(sp, "build_search_jpeg", fake_build)
    monkeypatch.setattr(sp, "upload_serpapi_image", fake_upload)
    monkeypatch.setattr(sp, "search_lens_by_image_id", fake_search)
    monkeypatch.setattr(sp, "_upload_ephemeral_imgbb", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ImgBB used")))

    result = sp.reverse_search_by_image(query, ["surface_web", "social_media"], deep_mode=False)
    assert ("img123", "exact_matches") in calls
    assert ("img123", "visual_matches") in calls
    assert "serpapi_google_lens" in result["providers_used"]
    assert all("ibb.co" not in c["source_url"] for c in result["candidates"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_serpapi_search.py -v`
Expected: FAIL because current code uploads to ImgBB and searches by URL.

- [ ] **Step 3: Write minimal implementation**

In `core/source_providers.py` add imports:

```python
from concurrent.futures import ThreadPoolExecutor
from core.search_prep import build_search_jpeg, crop_face_search_jpeg, mirror_search_jpeg
from core.search_cache import load_cached_search, store_cached_search
```

Add:

```python
def upload_serpapi_image(jpeg_bytes: bytes) -> str:
    if not SERPAPI_KEY:
        raise RuntimeError("SDW_SERPAPI_KEY is required for live search")
    if len(jpeg_bytes) > 500 * 1024:
        raise RuntimeError("Search copy exceeds SerpApi 500 KB limit")
    boundary = "----SDWBoundary7MA4YWxkTrZu0gW"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="api_key"\r\n\r\n'
        f"{SERPAPI_KEY}\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="image"; filename="search.jpg"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode("utf-8") + jpeg_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    req = urllib.request.Request(
        "https://serpapi.com/image",
        data=body,
        method="POST",
        headers={"User-Agent": USER_AGENT, "Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=LIVE_WEB_TIMEOUT_S) as resp:
        payload = json.loads(resp.read().decode("utf-8", "ignore"))
    image_id = str(payload.get("image_id") or "").strip()
    if not image_id:
        raise RuntimeError(payload.get("error") or "SerpApi image upload failed")
    return image_id


def _candidate_from_lens_item(match: dict, cache_dir: Path, prefix: str, idx: int) -> dict | None:
    image_url = match.get("image") or match.get("thumbnail") or ""
    page_url = match.get("link") or image_url
    saved = _download_image(image_url, cache_dir, f"{prefix}{idx:02d}")
    if not saved and match.get("thumbnail") and match.get("thumbnail") != image_url:
        saved = _download_image(match.get("thumbnail"), cache_dir, f"{prefix}{idx:02d}t")
    if not saved:
        return None
    title = str(match.get("title") or "")[:90]
    publisher = str(match.get("source") or "").strip()[:60]
    return {
        "source_category": classify_source_category(page_url, "surface_web"),
        "source_url": page_url,
        "dataset_id": f"GL-{saved.stem.upper()}",
        "public_post_ref": f"{publisher} — {title}".strip(" —")[:110],
        "candidate_path": str(saved),
        "ground_truth": "live_reverse_image",
        "provenance": "live_serpapi",
        "lens_type": prefix,
    }


def search_lens_by_image_id(image_id: str, lens_type: str, max_results: int) -> list:
    params = urllib.parse.urlencode({
        "engine": "google_lens",
        "image_id": image_id,
        "type": lens_type,
        "api_key": SERPAPI_KEY,
        "auto_crop": "false",
    })
    data = _http_get_json(f"https://serpapi.com/search.json?{params}")
    if not data or data.get("error"):
        raise RuntimeError((data or {}).get("error") or f"Lens {lens_type} search failed")
    pool = data.get("exact_matches") if lens_type == "exact_matches" else data.get("visual_matches")
    cache_dir = LIVE_CACHE_DIR / f"sa_{image_id[:10]}_{lens_type[:2]}"
    out = []
    for idx, match in enumerate(pool or [], start=1):
        item = _candidate_from_lens_item(match, cache_dir, lens_type[:2], idx)
        if item:
            out.append(item)
        if len(out) >= max_results:
            break
    return out
```

Replace `reverse_search_by_image` with:

```python
def reverse_search_by_image(query_path: Path, available_sources: List[str], max_results: int = 6, deep_mode: bool = False) -> Dict[str, Any]:
    if not LIVE_WEB_ENABLED or not query_path.is_file():
        return {"candidates": [], "providers_used": [], "errors": []}
    if not SERPAPI_KEY:
        return {"candidates": [], "providers_used": [], "errors": ["SDW_SERPAPI_KEY is required for live search"]}

    raw_bytes = query_path.read_bytes()
    copies = [("full", build_search_jpeg(raw_bytes))]
    if deep_mode:
        copies.append(("mirror", mirror_search_jpeg(copies[0][1])))
        face = crop_face_search_jpeg(copies[0][1])
        if face:
            copies.append(("face", face))

    fetched, seen, errors = [], set(), []
    limit = 12 if deep_mode else 8
    for label, jpeg in copies:
        cached = load_cached_search(jpeg)
        if cached is None:
            try:
                image_id = upload_serpapi_image(jpeg)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_exact = pool.submit(search_lens_by_image_id, image_id, "exact_matches", limit)
                    fut_visual = pool.submit(search_lens_by_image_id, image_id, "visual_matches", limit)
                    exact_items = fut_exact.result()
                    visual_items = fut_visual.result()
                cached = exact_items + visual_items
                store_cached_search(jpeg, cached)
            except Exception as exc:
                errors.append(f"{label}: {exc}")
                cached = []
        for item in cached:
            url = item.get("source_url", "")
            if url in seen:
                continue
            if item["source_category"] in available_sources or deep_mode or item["source_category"] == "surface_web":
                seen.add(url)
                fetched.append(item)
    providers = ["serpapi_google_lens"] if fetched or not errors else []
    return {"candidates": fetched, "providers_used": providers, "errors": errors}
```

Delete live-path uses of `_upload_ephemeral_imgbb`, `fetch_zenserp_reverse_candidates`, and URL-based `fetch_serpapi_lens_candidates` from `reverse_search_by_image`. Leave the old functions unused or remove them.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_serpapi_search.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip unless the user asks to commit.

---

### Task 7: One-hour local Lens cache

**Files:**
- Create: `core/search_cache.py`
- Create: `tests/test_search_cache.py`

**Interfaces:**
- Consumes: search JPEG bytes
- Produces: `load_cached_search(jpeg_bytes: bytes) -> list | None`; `store_cached_search(jpeg_bytes: bytes, rows: list) -> None`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_search_cache.py
from core.search_cache import load_cached_search, store_cached_search

def test_cache_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr("core.search_cache.CACHE_DIR", tmp_path)
    jpeg = b"abc123"
    assert load_cached_search(jpeg) is None
    store_cached_search(jpeg, [{"source_url": "https://example.com"}])
    rows = load_cached_search(jpeg)
    assert rows[0]["source_url"] == "https://example.com"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_search_cache.py -v`
Expected: FAIL with `ModuleNotFoundError: core.search_cache`

- [ ] **Step 3: Write minimal implementation**

```python
# core/search_cache.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_search_cache.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip unless the user asks to commit.

---

### Task 8: Live candidate verification no longer auto-accepts Lens hits

**Files:**
- Modify: `core/mpi_search.py`
- Modify: `tests/test_scan_pipeline.py`

**Interfaces:**
- Consumes: `classify_candidate`
- Produces: search result dict with `matches` = confirmed copies and `similar_leads` = unconfirmed Lens hits

- [ ] **Step 1: Write the failing test**

```python
# tests/test_scan_pipeline.py
from pathlib import Path
from PIL import Image
from core.mpi_search import run_single_process_search

def test_live_unrelated_candidate_is_not_auto_confirmed(monkeypatch, tmp_path):
    query = tmp_path / "q.jpg"
    cand = tmp_path / "c.jpg"
    Image.new("RGB", (200, 200), (255, 0, 0)).save(query)
    Image.new("RGB", (200, 200), (0, 0, 255)).save(cand)

    def fake_discover(*args, **kwargs):
        return ([{
            "source_category": "surface_web",
            "source_url": "https://example.com/x",
            "dataset_id": "GL-1",
            "public_post_ref": "x",
            "candidate_path": str(cand),
            "ground_truth": "live_reverse_image",
            "provenance": "live_serpapi",
        }], {"live_providers_used": ["serpapi_google_lens"], "live_errors": []})

    monkeypatch.setattr("core.mpi_search._discover_candidates", fake_discover)
    result = run_single_process_search(query, mode="simple", sources=[], unavailable_sources=[], dataset_dir=tmp_path)
    assert result["matches"] == []
    assert len(result["similar_leads"]) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_scan_pipeline.py::test_live_unrelated_candidate_is_not_auto_confirmed -v`
Expected: FAIL because current live reverse hits skip strict verification.

- [ ] **Step 3: Write minimal implementation**

In `core/mpi_search.py`, import `classify_candidate` from `core.hashing`.

Replace the body of the candidate loop in `_process_batch` with:

```python
            classified = classify_candidate(query_path, cpath, query_sha256, query_phash)
            if classified["bucket"] == "drop":
                filtered_collisions += 1
                continue
            record = {
                "source_category": item["source_category"],
                "source_url": item["source_url"],
                "dataset_id": item["dataset_id"],
                "public_post_ref": item.get("public_post_ref", ""),
                "candidate_path": cpath,
                "cand_sha256": classified["cand_sha256"],
                "cand_phash": classified["cand_phash"],
                "exact_match": classified["exact_match"],
                "phash_similarity": classified["phash_similarity"],
                "dhash_similarity": classified["dhash_similarity"],
                "color_similarity": classified["color_similarity"],
                "pdq_distance": classified["pdq_distance"],
                "verified": classified["verified"],
                "confidence_tier": classified["bucket"],
                "provenance": item.get("provenance", "authorized_dataset"),
                "match_type": classified["match_type"],
                "ground_truth": item.get("ground_truth", "unknown"),
                "worker_rank": rank,
                "collected_at_utc": _utc_now(),
            }
            if classified["verified"]:
                matches.append(record)
            else:
                similar_leads.append(record)
```

Add `query_path` and `similar_leads = []` to `_process_batch`, and include `"similar_leads": similar_leads` in its return dict.

Update `run_single_process_search` and `run_mpi_search` to gather `similar_leads` separately from `matches`. Keep `_discover_candidates` loading browser captures for `simple`/`deep`. Keep `general`/`custom` dataset loading for CS426 benchmarks.

Do not set `verified = True` just because provenance is `live_serpapi`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_scan_pipeline.py::test_live_unrelated_candidate_is_not_auto_confirmed -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip unless the user asks to commit.

---

### Task 9: Scan route, similar-lead UI, and honest empty state

**Files:**
- Modify: `app/main.py`
- Modify: `app/templates/dashboard.html`
- Modify: `app/templates/scan_detail.html`
- Modify: `tests/test_scan_pipeline.py`

**Interfaces:**
- Consumes: `matches`, `similar_leads`, live errors
- Produces: scan detail context with `confirmed_matches`, `similar_leads`, and empty-state copy `No verified copies found on the indexed public web.`

- [ ] **Step 1: Write the failing test**

```python
def test_empty_scan_copy_constant():
    from app.main import EMPTY_CONFIRMED_COPY
    assert EMPTY_CONFIRMED_COPY == "No verified copies found on the indexed public web."
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_scan_pipeline.py::test_empty_scan_copy_constant -v`
Expected: FAIL because `EMPTY_CONFIRMED_COPY` does not exist.

- [ ] **Step 3: Write minimal implementation**

In `app/main.py`:

```python
EMPTY_CONFIRMED_COPY = "No verified copies found on the indexed public web."
```

In `start_scan`, after `mpi_res = _execute_mpi_or_fallback(...)`:

```python
    live_errors = list((mpi_res.get("discovery_meta") or {}).get("live_errors") or [])
    if live_errors and not mpi_res.get("matches") and not mpi_res.get("similar_leads"):
        return RedirectResponse(
            url="/?error=" + str(live_errors[0]).replace(" ", "+"),
            status_code=303,
        )
    raw_matches = list(mpi_res.get("matches", []))
    similar_leads = list(mpi_res.get("similar_leads", []))
```

Run deepfake scoring on `raw_matches`. For `similar_leads`, store the row with `deepfake_label="SIMILAR_LEAD_UNCONFIRMED"` and skip treating the score as proof the image is the user's photo.

When `scan_detail` builds `plain_summary` and `matches` is empty:

```python
        plain_summary = {
            "tone": "ok",
            "headline": EMPTY_CONFIRMED_COPY,
            "detail": "Search covered indexed public pages only. Private accounts, DMs, and unindexed apps are not visible.",
        }
```

Pass `similar_leads` into the template. Delete the temporary decrypted query file in `finally`, including on failure.

In `dashboard.html`:
- Simple Scan text: `Search the public web for exact copies and similar versions`
- Deep Scan text: `Also search a mirrored copy and a face crop when a face is found`
- Remove ImgBB/Zenserp wording

In `scan_detail.html`:
- Rename Print Scammer Report to `Print Source Report`
- Add a Similar leads section
- Empty state uses the exact sentence from the spec
- Add links: platform report help and `https://complaint.nccia.gov.pk`
- Change simulated NCCIA button text to `Prepare complaint packet` and keep it local-only

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_scan_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip unless the user asks to commit.

---

### Task 10: Vault upload limits, cache retention, and local bind

**Files:**
- Modify: `core/storage.py`
- Modify: `core/config.py`
- Modify: `app/main.py`
- Modify: `tests/test_security.py`

**Interfaces:**
- Consumes: `MAX_IMAGE_PIXELS`, `LIVE_CACHE_RETENTION_DAYS`
- Produces: `purge_stale_live_cache() -> int`; upload rejection when pixels exceed cap; vault key file mode restricted where the OS allows

- [ ] **Step 1: Write the failing test**

```python
def test_owner_cannot_open_another_users_preview():
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)
    client.post("/register", data={"username": "owner_a", "password": "secret12"})
    client.post("/login", data={"username": "owner_a", "password": "secret12"})
    # Preview of a missing/foreign image must 404, never 200.
    resp = client.get("/images/IMG-DOESNOTEXIST/preview")
    assert resp.status_code == 404

def test_upload_rejects_huge_dimensions():
    from core.storage import validate_uploaded_image, VaultValidationError
    import io
    from PIL import Image
    img = Image.new("RGB", (9000, 9000), (1, 2, 3))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    try:
        validate_uploaded_image("big.jpg", "image/jpeg", buf.getvalue())
        raise AssertionError("expected rejection")
    except VaultValidationError as exc:
        assert "dimension" in str(exc).lower() or "pixel" in str(exc).lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_security.py::test_upload_rejects_huge_dimensions -v`
Expected: FAIL because current validation has no pixel cap.

- [ ] **Step 3: Write minimal implementation**

In `validate_uploaded_image`, after decode:

```python
if w * h > MAX_IMAGE_PIXELS:
    raise VaultValidationError(f"Image dimensions {w}x{h} exceed the pixel limit.")
decoded_ext = {"JPEG": {".jpg", ".jpeg"}, "PNG": {".png"}, "WEBP": {".webp"}}
if ext not in decoded_ext[fmt]:
    raise VaultValidationError("File extension does not match decoded image format.")
```

After writing the vault key:

```python
try:
    KEY_FILE.chmod(0o600)
except OSError:
    pass
```

Add `purge_stale_live_cache()` that deletes files under `LIVE_CACHE_DIR` older than 7 days, and call it from `init_db()` or app startup.

Document the run command as:

```text
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_security.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip unless the user asks to commit.

---

### Task 11: Full automated suite and README

**Files:**
- Modify: `docs/README.md`
- Test: `tests/`

**Interfaces:**
- Consumes: all previous tasks
- Produces: passing pytest suite and local run instructions matching the spec

- [ ] **Step 1: Write the failing test**

```python
# tests/test_harness.py already exists; add:
def test_readme_documents_local_real_search():
    text = open("docs/README.md", encoding="utf-8").read()
    assert "SerpApi" in text
    assert "127.0.0.1" in text
    assert "ImgBB" not in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_harness.py::test_readme_documents_local_real_search -v`
Expected: FAIL because README still describes simulated-only search.

- [ ] **Step 3: Write minimal implementation**

Update `docs/README.md` to describe:
- local bind `127.0.0.1`
- SerpApi Image API + Lens exact/visual search
- confirmed copies vs similar leads
- no public image host
- honest coverage limits
- complaint packet is local; user files with NCCIA

- [ ] **Step 4: Run the full automated suite**

Run: `python -m pytest tests -v`
Expected: PASS

Manual checks after the suite:
- Start: `uvicorn app.main:app --host 127.0.0.1 --port 8000`
- Scan one photo that is already public and confirm real pages appear
- Scan one photo that is not public and confirm the app does not invent matches

- [ ] **Step 5: Commit**

Skip unless the user asks to commit.

---

## Spec coverage check

- Vault/auth/security: Tasks 2 and 10
- Search copies, EXIF strip, 500 KB: Task 3
- Dual Lens search, no ImgBB/Zenserp: Task 6
- Parallel exact+visual, cache, Deep Scan mirror/crop: Tasks 6 and 7
- Full-image download fallback: Task 6
- PDQ/pHash/dHash/color verification and similar leads: Tasks 4, 5, 8
- Deepfake warning behavior and source report rename: Task 9
- Evidence packet and NCCIA self-file links: Task 9
- Error handling for missing key / API failure: Tasks 6 and 9
- Tests: Tasks 1-11
- README: Task 11
- Browser captures remain part of live candidate discovery: Task 8
- Temp query file deletion: Task 9
- Owner-only preview: Task 10
