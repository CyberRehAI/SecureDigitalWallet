"""
Generate a clean, authorized synthetic test dataset for SecureDigitalWallet (CS426 Assignment 3).

Creates:
  - 100 candidate images (25 each in surface_web, social_media, deep_web, dark_web) at 512x512
    so MPI distributed search across 1, 2, and 4 ranks exhibits realistic decode/hash/DCT workload.
  - Known ground-truth matches across all 4 categories:
      1. Exact SHA-256 copy (surface_web) with authentic camera EXIF.
      2. Near match: slight crop + JPEG recompression + brightness shift (social_media) with editing-software EXIF.
      3. Manipulated-style near match with synthetic GPS EXIF + mismatched timestamps (deep_web).
      4. Missing-metadata (stripped EXIF) near match (dark_web).
  - 96 visually distinct unrelated synthetic images across all 4 categories.
  - Query images in `queries/`: `query_subject.jpg`, `query_no_match.jpg`, and `query_corrupted.jpg`.
  - `dataset_manifest.json` recording source URLs, dataset IDs, and ground-truth labels.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import DATASET_DIR, SOURCE_CATEGORIES
from core.hashing import compute_phash_64, compute_sha256_file

try:
    import piexif
    HAS_PIEXIF = True
except ImportError:
    piexif = None  # type: ignore
    HAS_PIEXIF = False


def _make_subject_image(size: int = 512) -> Image.Image:
    """Create a distinctive, structured synthetic portrait-like reference image."""
    rng = np.random.default_rng(242368)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    # Smooth gradient background + structured geometric silhouette (stable low-freq DCT)
    r = np.clip(35 + 110 * (y / size) + 40 * np.sin(x / 65.0), 0, 255)
    g = np.clip(55 + 90 * (x / size) + 30 * np.cos(y / 70.0), 0, 255)
    b = np.clip(120 + 85 * ((size - y) / size), 0, 255)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Stylized head & shoulders + high-contrast collar & frame
    draw.ellipse((160, 75, 352, 275), fill=(224, 182, 152), outline=(45, 30, 25), width=4)
    draw.ellipse((205, 145, 232, 168), fill=(30, 35, 50))
    draw.ellipse((280, 145, 307, 168), fill=(30, 35, 50))
    draw.arc((215, 190, 297, 235), start=15, end=165, fill=(140, 50, 50), width=4)
    draw.polygon([(95, 512), (165, 295), (347, 295), (417, 512)], fill=(28, 52, 92))
    draw.rectangle((18, 18, size - 18, size - 18), outline=(240, 240, 245), width=6)
    # Subtle sensor noise
    noise = rng.integers(-4, 5, size=(size, size, 3), dtype=np.int16)
    noisy = np.clip(np.asarray(img, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy, mode="RGB")


def _make_unrelated_image(seed: int, size: int = 512) -> Image.Image:
    """Create a visually distinct synthetic scene whose 64-bit pHash is far from the subject."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    fx = rng.uniform(18.0, 95.0)
    fy = rng.uniform(18.0, 95.0)
    phase = rng.uniform(0.0, 6.28)
    c_base = rng.integers(20, 210, size=3)

    r = np.clip(c_base[0] + 75 * np.sin(x / fx + phase) * np.cos(y / fy), 0, 255)
    g = np.clip(c_base[1] + 75 * np.cos(x / fy - phase), 0, 255)
    b = np.clip(c_base[2] + 75 * np.sin((x + y) / (fx + 10.0)), 0, 255)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    for _ in range(int(rng.integers(3, 8))):
        x0, y0 = int(rng.integers(0, size - 80)), int(rng.integers(0, size - 80))
        x1, y1 = int(rng.integers(x0 + 40, size)), int(rng.integers(y0 + 40, size))
        color = tuple(int(v) for v in rng.integers(10, 245, size=3))
        if rng.random() > 0.5:
            draw.rectangle((x0, y0, x1, y1), fill=color)
        else:
            draw.ellipse((x0, y0, x1, y1), fill=color)
    return img


def _build_exif_bytes(
    make: str = "Canon",
    model: str = "EOS R6",
    software: str = "Canon Firmware 1.8",
    dt_orig: str = "2026:03:15 10:22:11",
    dt_mod: str = "2026:03:15 10:22:11",
    include_gps: bool = False,
) -> bytes:
    if HAS_PIEXIF:
        zeroth = {
            piexif.ImageIFD.Make: make.encode("utf-8"),
            piexif.ImageIFD.Model: model.encode("utf-8"),
            piexif.ImageIFD.Software: software.encode("utf-8"),
            piexif.ImageIFD.DateTime: dt_mod.encode("utf-8"),
        }
        exif_ifd = {
            piexif.ExifIFD.DateTimeOriginal: dt_orig.encode("utf-8"),
            piexif.ExifIFD.DateTimeDigitized: dt_orig.encode("utf-8"),
        }
        gps_ifd = {}
        if include_gps:
            # Synthetic Islamabad reference coordinates (33.6844 N, 73.0479 E)
            gps_ifd = {
                piexif.GPSIFD.GPSLatitudeRef: b"N",
                piexif.GPSIFD.GPSLatitude: ((33, 1), (41, 1), (384, 100)),
                piexif.GPSIFD.GPSLongitudeRef: b"E",
                piexif.GPSIFD.GPSLongitude: ((73, 1), (2, 1), (5244, 100)),
            }
        return piexif.dump({"0th": zeroth, "Exif": exif_ifd, "GPS": gps_ifd, "1st": {}, "thumbnail": None})

    # Native Pillow EXIF fallback (zero external dependencies)
    exif = Image.Exif()
    exif[271] = make        # Make
    exif[272] = model       # Model
    exif[305] = software    # Software
    exif[306] = dt_mod      # DateTime
    exif[36867] = dt_orig   # DateTimeOriginal
    if include_gps:
        exif[34853] = {
            1: "N",
            2: (33.0, 41.0, 3.84),
            3: "E",
            4: (73.0, 2.0, 52.44),
        }
    return exif.tobytes()


def generate_dataset(dataset_dir: Path = DATASET_DIR, per_category: int = 25) -> Dict[str, Any]:
    """Generate the full authorized dataset and manifest."""
    queries_dir = dataset_dir / "queries"
    queries_dir.mkdir(parents=True, exist_ok=True)
    for cat in SOURCE_CATEGORIES:
        (dataset_dir / cat).mkdir(parents=True, exist_ok=True)

    # 1. Create Query Subject Image (authentic EXIF)
    subject_img = _make_subject_image(512)
    q_subject_path = queries_dir / "query_subject.jpg"
    exif_clean = _build_exif_bytes()
    if exif_clean:
        subject_img.save(q_subject_path, format="JPEG", quality=92, exif=exif_clean)
    else:
        subject_img.save(q_subject_path, format="JPEG", quality=92)

    # 2. Placeholder for Query No-Match Image (selected after candidates to guarantee 0-match test)
    q_nomatch_path = queries_dir / "query_no_match.jpg"

    # 3. Create Corrupted Image for error-handling test
    q_corrupt_path = queries_dir / "query_corrupted.jpg"
    q_corrupt_path.write_bytes(b"NOT_A_VALID_JPEG_BINARY_HEADER_TEST_242368")

    candidates: List[Dict[str, Any]] = []

    # --- Known Match 1: Exact SHA-256 copy in surface_web ---
    p_exact = dataset_dir / "surface_web" / "sw_001_exact_match.jpg"
    p_exact.write_bytes(q_subject_path.read_bytes())
    candidates.append(
        {
            "source_category": "surface_web",
            "dataset_id": "SW-0001",
            "source_url": "https://sim.surface-web.authorized.local/gallery/post-1001",
            "public_post_ref": "sw-post-1001",
            "relative_path": "surface_web/sw_001_exact_match.jpg",
            "ground_truth": "exact_match_genuine",
        }
    )

    # --- Known Match 2: Near match (slight crop + brightness + editing EXIF) in social_media ---
    p_near = dataset_dir / "social_media" / "sm_001_near_match_edited.jpg"
    near_img = ImageEnhance.Brightness(subject_img.crop((10, 10, 502, 502)).resize((512, 512))).enhance(1.08)
    exif_edited = _build_exif_bytes(
        make="Apple",
        model="iPhone 15 Pro",
        software="Adobe Photoshop 25.0 (Synthetic Edit)",
        dt_orig="2026:03:15 10:22:11",
        dt_mod="2026:03:18 21:05:44",
        include_gps=False,
    )
    if exif_edited:
        near_img.save(p_near, format="JPEG", quality=78, exif=exif_edited)
    else:
        near_img.save(p_near, format="JPEG", quality=78)
    candidates.append(
        {
            "source_category": "social_media",
            "dataset_id": "SM-0001",
            "source_url": "https://sim.social-media.authorized.local/u/mock_acct/status/88412",
            "public_post_ref": "sm-status-88412",
            "relative_path": "social_media/sm_001_near_match_edited.jpg",
            "ground_truth": "near_match_edited",
        }
    )

    # --- Known Match 3: Manipulated-style composite + synthetic GPS EXIF in deep_web ---
    p_manip = dataset_dir / "deep_web" / "dw_001_manipulated_gps.jpg"
    manip_img = subject_img.copy()
    d = ImageDraw.Draw(manip_img)
    # Subtle localized manipulation band on face region (keeps pHash >= 60% while altering pixels)
    d.rectangle((200, 172, 312, 206), fill=(195, 145, 128))
    exif_gps = _build_exif_bytes(
        make="SyntheticCam",
        model="DeepSwap Studio",
        software="DeepFaceLab Synthetic Pipeline",
        dt_orig="2026:03:15 10:22:11",
        dt_mod="2026:03:20 03:14:09",
        include_gps=True,
    )
    if exif_gps:
        manip_img.save(p_manip, format="JPEG", quality=85, exif=exif_gps)
    else:
        manip_img.save(p_manip, format="JPEG", quality=85)
    candidates.append(
        {
            "source_category": "deep_web",
            "dataset_id": "DW-0001",
            "source_url": "https://sim.deep-web.authorized.local/repo/archive-774/item-01",
            "public_post_ref": "dw-repo-774-01",
            "relative_path": "deep_web/dw_001_manipulated_gps.jpg",
            "ground_truth": "near_match_manipulated_gps",
        }
    )

    # --- Known Match 4: Stripped-EXIF (missing metadata) near match in dark_web ---
    p_stripped = dataset_dir / "dark_web" / "dk_001_missing_exif.jpg"
    stripped_img = ImageEnhance.Contrast(subject_img).enhance(1.06)
    stripped_img.save(p_stripped, format="JPEG", quality=75)  # Intentionally NO EXIF
    candidates.append(
        {
            "source_category": "dark_web",
            "dataset_id": "DK-0001",
            "source_url": "http://sim-tor-threatintel.onion.authorized.local/leak/bundle-91",
            "public_post_ref": "dk-threat-bundle-91",
            "relative_path": "dark_web/dk_001_missing_exif.jpg",
            "ground_truth": "near_match_missing_exif",
        }
    )

    # --- Fill remaining unrelated images (per_category - 1 per category) ---
    prefix_map = {
        "surface_web": "sw",
        "social_media": "sm",
        "deep_web": "dw",
        "dark_web": "dk",
    }
    seed_counter = 1000
    for cat in SOURCE_CATEGORIES:
        pref = prefix_map[cat]
        for idx in range(2, per_category + 1):
            seed_counter += 17
            fname = f"{pref}_{idx:03d}_unrelated.jpg"
            fpath = dataset_dir / cat / fname
            _make_unrelated_image(seed_counter, 512).save(fpath, format="JPEG", quality=82)
            candidates.append(
                {
                    "source_category": cat,
                    "dataset_id": f"{pref.upper()}-{idx:04d}",
                    "source_url": f"https://sim.{cat.replace('_', '-')}.authorized.local/item/{pref}-{idx:04d}",
                    "public_post_ref": f"{pref}-ref-{idx:04d}",
                    "relative_path": f"{cat}/{fname}",
                    "ground_truth": "unrelated",
                }
            )

    # Select a guaranteed 0-match query image (max pHash similarity < 60% against all candidates)
    from core.hashing import phash_similarity
    cand_phashes = [compute_phash_64(dataset_dir / c["relative_path"]) for c in candidates]
    for nm_seed in range(500000, 500200):
        cand_nm = _make_unrelated_image(nm_seed, 512)
        nm_hash = compute_phash_64(cand_nm)
        if all(phash_similarity(nm_hash, cp) < 60.0 for cp in cand_phashes):
            cand_nm.save(q_nomatch_path, format="JPEG", quality=90)
            break
    else:
        _make_unrelated_image(999999, 512).save(q_nomatch_path, format="JPEG", quality=90)

    manifest = {
        "description": "Authorized synthetic dataset for CS426 Assignment 3 (SecureDigitalWallet)",
        "total_candidates": len(candidates),
        "per_category": per_category,
        "queries": {
            "subject": {
                "path": "queries/query_subject.jpg",
                "sha256": compute_sha256_file(q_subject_path),
                "phash": compute_phash_64(q_subject_path),
            },
            "no_match": {
                "path": "queries/query_no_match.jpg",
                "sha256": compute_sha256_file(q_nomatch_path),
                "phash": compute_phash_64(q_nomatch_path),
            },
            "corrupted": {"path": "queries/query_corrupted.jpg"},
        },
        "candidates": candidates,
    }
    manifest_path = dataset_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(candidates)} authorized dataset images at {dataset_dir}")
    print(f"Query Subject SHA-256: {manifest['queries']['subject']['sha256']}")
    print(f"Query Subject 64-bit pHash: {manifest['queries']['subject']['phash']}")
    return manifest


if __name__ == "__main__":
    generate_dataset()
