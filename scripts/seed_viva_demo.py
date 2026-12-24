"""Seed recognizable public-domain portraits from Wikimedia Commons / Openverse into the 4 simulated sections for viva demos.

Preserves all 100 original benchmark images untouched in `data/authorized_dataset/` and appends
new `viva_*` demo entries to `dataset_manifest.json`.

Usage:
    python scripts/seed_viva_demo.py
"""
from __future__ import annotations

import io
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image, ImageEnhance

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import DATASET_DIR, VAULT_DIR
from core.database import init_db, insert_vault_image, list_vault_images
from core.hashing import compute_phash_64, compute_sha256_bytes
from core.storage import save_encrypted_image

try:
    import piexif
    HAS_PIEXIF = True
except ImportError:
    piexif = None  # type: ignore
    HAS_PIEXIF = False

USER_AGENT = "SecureDigitalWallet/1.0 (CS426 Viva Demo Seeder)"

FIGURES = [
    ("Albert Einstein", "viva_einstein"),
    ("Marie Curie", "viva_curie"),
    ("Nikola Tesla", "viva_tesla"),
    ("Ada Lovelace", "viva_lovelace"),
    ("Alan Turing", "viva_turing"),
    ("Abraham Lincoln", "viva_lincoln"),
    ("Frida Kahlo", "viva_kahlo"),
    ("Charles Darwin", "viva_darwin"),
    ("Mahatma Gandhi", "viva_gandhi"),
    ("Nelson Mandela", "viva_mandela"),
    ("Amelia Earhart", "viva_earhart"),
    ("Carl Sagan", "viva_sagan"),
]


def _get_json(url: str) -> Optional[Dict]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            return json.loads(resp.read().decode("utf-8", "ignore"))
    except Exception:
        return None


def _download_bytes(url: str) -> Optional[bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            if not resp.headers.get("Content-Type", "").lower().startswith("image/"):
                return None
            data = resp.read(4 * 1024 * 1024)
            return data if data else None
    except Exception:
        return None


def fetch_portrait(name: str) -> Optional[tuple[bytes, str]]:
    """Fetch a public-domain/CC portrait from Openverse (primary) or Wikimedia Commons (fallback)."""
    # 1. Openverse (fast, reliable, zero key)
    ov_url = "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode({"q": f"{name} portrait", "page_size": 5})
    data = _get_json(ov_url)
    if data:
        for item in data.get("results", []):
            img_url = item.get("thumbnail") or item.get("url") or ""
            raw = _download_bytes(img_url)
            if raw:
                try:
                    with Image.open(io.BytesIO(raw)) as im:
                        im.verify()
                    page = item.get("foreign_landing_url") or img_url
                    return raw, page
                except Exception:
                    continue

    # 2. Wikimedia Commons fallback
    wm_url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query",
        "generator": "search",
        "gsrsearch": f"{name} portrait filetype:bitmap",
        "gsrnamespace": "6",
        "gsrlimit": "3",
        "prop": "imageinfo",
        "iiprop": "url|mime",
        "iiurlwidth": "512",
        "format": "json",
    })
    wdata = _get_json(wm_url)
    if wdata:
        pages = (wdata.get("query") or {}).get("pages") or {}
        for page in pages.values():
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            if str(info.get("mime", "")).lower() not in {"image/jpeg", "image/png", "image/webp"}:
                continue
            img_url = info.get("thumburl") or info.get("url") or ""
            raw = _download_bytes(img_url)
            if raw:
                try:
                    with Image.open(io.BytesIO(raw)) as im:
                        im.verify()
                    return raw, info.get("descriptionurl") or img_url
                except Exception:
                    continue
    return None


def _build_exif_bytes(software: str, make: str = "Canon", model: str = "EOS R6", with_gps: bool = False) -> Optional[bytes]:
    if not HAS_PIEXIF:
        return None
    zeroth = {
        piexif.ImageIFD.Make: make.encode("utf-8"),
        piexif.ImageIFD.Model: model.encode("utf-8"),
        piexif.ImageIFD.Software: software.encode("utf-8"),
        piexif.ImageIFD.DateTime: b"2026:12:20 14:30:00",
    }
    exif_ifd = {
        piexif.ExifIFD.DateTimeOriginal: b"2026:12:18 09:15:00",
    }
    exif_dict = {"0th": zeroth, "Exif": exif_ifd}
    if with_gps:
        # Mock Islamabad coordinates (redacted by default in UI!)
        exif_dict["GPS"] = {
            piexif.GPSIFD.GPSLatitudeRef: b"N",
            piexif.GPSIFD.GPSLatitude: ((33, 1), (41, 1), (4, 1)),
            piexif.GPSIFD.GPSLongitudeRef: b"E",
            piexif.GPSIFD.GPSLongitude: ((73, 1), (2, 1), (52, 1)),
        }
    return piexif.dump(exif_dict)


def _normalize_rgb(raw: bytes, max_side: int = 640) -> Image.Image:
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return im


def main() -> None:
    init_db()
    manifest_path = DATASET_DIR / "dataset_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"candidates": []}

    # Remove any previous viva_* entries so reruns stay idempotent
    manifest["candidates"] = [c for c in manifest.get("candidates", []) if not str(c.get("dataset_id", "")).startswith("VIVA-")]

    fetched: List[tuple[str, str, bytes, str]] = []
    for name, slug in FIGURES:
        res = fetch_portrait(name)
        if res:
            raw, page_url = res
            fetched.append((name, slug, raw, page_url))
            print(f"[OK] {name} ({len(raw)} bytes) <- {page_url}")
        else:
            print(f"[SKIP] {name}")

    if not fetched:
        raise SystemExit("No portraits could be downloaded. Check internet connection.")

    # Use first fetched portrait as the primary viva demo subject
    lead_name, lead_slug, lead_raw, lead_page = fetched[0]
    lead_img = _normalize_rgb(lead_raw)

    # Save exact query file for CLI / dashboard testing
    queries_dir = DATASET_DIR / "queries"
    queries_dir.mkdir(parents=True, exist_ok=True)
    lead_buf = io.BytesIO()
    lead_img.save(lead_buf, format="JPEG", quality=92)
    lead_bytes = lead_buf.getvalue()
    query_path = queries_dir / f"viva_query_{lead_slug}.jpg"
    query_path.write_bytes(lead_bytes)

    # Ensure it's inside the analyst vault so it's 1 click away in the UI
    lead_sha = compute_sha256_bytes(lead_bytes)
    existing_vault = [v for v in list_vault_images("analyst") if v["sha256"] == lead_sha]
    if not existing_vault:
        phash_hex = compute_phash_64(query_path)
        import uuid
        img_id = f"IMG-{uuid.uuid4().hex[:12].upper()}"
        enc_path = save_encrypted_image(img_id, lead_bytes)
        insert_vault_image(
            owner="analyst",
            original_filename=f"{lead_slug}_viva_demo.jpg",
            encrypted_path=str(enc_path),
            mime_type="image/jpeg",
            file_size=len(lead_bytes),
            width=lead_img.size[0],
            height=lead_img.size[1],
            sha256=lead_sha,
            phash=phash_hex,
            image_id=img_id,
        )
        print(f"[VAULT] Added {lead_name} as {img_id}")
    else:
        print(f"[VAULT] Already present as {existing_vault[0]['image_id']}")

    # 1. Surface Web: exact byte copy (100% SHA-256 match)
    sw_rel = f"surface_web/viva_{lead_slug}_exact.jpg"
    (DATASET_DIR / sw_rel).parent.mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / sw_rel).write_bytes(lead_bytes)
    manifest["candidates"].append({
        "dataset_id": "VIVA-SW-EXACT",
        "source_category": "surface_web",
        "source_url": lead_page,
        "public_post_ref": f"{lead_name} (exact copy)",
        "relative_path": sw_rel,
        "ground_truth": "exact_match_genuine",
        "provenance": "authorized_dataset",
    })

    # 2. Social Media: resized + brightened + JPEG re-encoded + stripped EXIF
    sm_img = ImageEnhance.Brightness(lead_img).enhance(1.06)
    sm_rel = f"social_media/viva_{lead_slug}_reencoded.jpg"
    (DATASET_DIR / sm_rel).parent.mkdir(parents=True, exist_ok=True)
    sm_img.save(DATASET_DIR / sm_rel, format="JPEG", quality=72)
    manifest["candidates"].append({
        "dataset_id": "VIVA-SM-EDIT",
        "source_category": "social_media",
        "source_url": f"https://sim.social-media.authorized.local/u/viva_demo/{lead_slug}",
        "public_post_ref": f"{lead_name} (re-encoded social post, EXIF stripped)",
        "relative_path": sm_rel,
        "ground_truth": "near_match_edited",
        "provenance": "authorized_dataset",
    })

    # 3. Deep Web: mild contrast edit + Adobe Photoshop Software tag + mock GPS (redacted by default!)
    dw_img = ImageEnhance.Contrast(lead_img).enhance(1.08)
    dw_rel = f"deep_web/viva_{lead_slug}_photoshop_gps.jpg"
    (DATASET_DIR / dw_rel).parent.mkdir(parents=True, exist_ok=True)
    exif_gps = _build_exif_bytes("Adobe Photoshop 2026 (Windows)", with_gps=True)
    if exif_gps:
        dw_img.save(DATASET_DIR / dw_rel, format="JPEG", quality=88, exif=exif_gps)
    else:
        dw_img.save(DATASET_DIR / dw_rel, format="JPEG", quality=88)
    manifest["candidates"].append({
        "dataset_id": "VIVA-DW-GPS",
        "source_category": "deep_web",
        "source_url": f"https://sim.deep-web.authorized.local/archive/viva-{lead_slug}",
        "public_post_ref": f"{lead_name} (edited archive copy with mock GPS)",
        "relative_path": dw_rel,
        "ground_truth": "near_match_manipulated_gps",
        "provenance": "authorized_dataset",
    })

    # 4. Dark Web: simulated leak copy (excluded when dark_web is marked offline)
    dk_img = ImageEnhance.Sharpness(lead_img).enhance(0.85)
    dk_rel = f"dark_web/viva_{lead_slug}_sim_leak.jpg"
    (DATASET_DIR / dk_rel).parent.mkdir(parents=True, exist_ok=True)
    dk_img.save(DATASET_DIR / dk_rel, format="JPEG", quality=68)
    manifest["candidates"].append({
        "dataset_id": "VIVA-DK-LEAK",
        "source_category": "dark_web",
        "source_url": f"http://sim-tor-threatintel.onion.authorized.local/leak/{lead_slug}",
        "public_post_ref": f"{lead_name} (simulated leak artifact)",
        "relative_path": dk_rel,
        "ground_truth": "near_match_missing_exif",
        "provenance": "simulated_threat_intel",
    })

    # Distribute remaining public figures evenly as realistic unrelated distractors
    cats = ["surface_web", "social_media", "deep_web", "dark_web"]
    for idx, (name, slug, raw, page_url) in enumerate(fetched[1:], start=1):
        cat = cats[(idx - 1) % 4]
        rel = f"{cat}/viva_{slug}.jpg"
        im = _normalize_rgb(raw)
        (DATASET_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
        im.save(DATASET_DIR / rel, format="JPEG", quality=85)
        prov = "simulated_threat_intel" if cat == "dark_web" else "authorized_dataset"
        manifest["candidates"].append({
            "dataset_id": f"VIVA-{cat[:2].upper()}-{idx:02d}",
            "source_category": cat,
            "source_url": page_url,
            "public_post_ref": f"{name} (public-domain distractor)",
            "relative_path": rel,
            "ground_truth": "unrelated",
            "provenance": prov,
        })

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE: Seeded {len(fetched)} public figures ({len(manifest['candidates'])} total manifest entries).")
    print(f"LEAD_QUERY: {query_path}")


if __name__ == "__main__":
    main()
