"""Cryptographic (SHA-256) and 64-bit Perceptual Hashing (pHash) utilities."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
from PIL import Image

from core.config import (
    COLOR_HIST_VERIFY_THRESHOLD,
    DHASH_VERIFY_THRESHOLD,
    PHASH_SIMILARITY_THRESHOLD,
)
from core.pdqhashing import compute_pdq, pdq_hamming
from core.face_consistency import faces_consistent


def compute_sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Union[str, Path]) -> str:
    """Return lowercase hex SHA-256 digest for a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dct_1d(matrix: np.ndarray) -> np.ndarray:
    """Compute Type-II 1D DCT along axis=1 using pure NumPy (no SciPy dependency)."""
    n = matrix.shape[1]
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    basis = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    return matrix @ basis.T


def _dct_2d(img_32x32: np.ndarray) -> np.ndarray:
    """Compute 2D Type-II DCT of a 32x32 float64 array."""
    return _dct_1d(_dct_1d(img_32x32).T).T


def compute_phash_64(image_input: Union[str, Path, Image.Image]) -> str:
    """
    Compute a 64-bit DCT perceptual hash (16-char lowercase hex string).

    Algorithm:
    1. Convert image to grayscale and resize to 32x32 using LANCZOS resampling.
    2. Compute 2D Discrete Cosine Transform (DCT).
    3. Extract top-left 8x8 low-frequency coefficients.
    4. Compute median of the 63 AC coefficients (excluding DC term [0, 0]).
    5. Encode each of the 64 coefficients as 1 if > median else 0.
    """
    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as img:
            gray = img.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
            pixels = np.asarray(gray, dtype=np.float64)
    else:
        gray = image_input.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.float64)

    dct = _dct_2d(pixels)
    low_freq = dct[:8, :8]
    ac_coeffs = low_freq.flatten()[1:]
    median_val = float(np.median(ac_coeffs))

    bits = (low_freq.flatten() > median_val).astype(np.uint8)
    hash_int = 0
    for b in bits:
        hash_int = (hash_int << 1) | int(b)
    return f"{hash_int:016x}"


def hamming_distance_64(phash_a: str, phash_b: str) -> int:
    """Return Hamming distance (0..64) between two 16-char hex 64-bit perceptual hashes."""
    val_a = int(phash_a, 16)
    val_b = int(phash_b, 16)
    return (val_a ^ val_b).bit_count()


def phash_similarity(phash_a: str, phash_b: str) -> float:
    """
    Compute perceptual similarity percentage:
        similarity = 100 * (1 - Hamming_distance / 64)
    """
    dist = hamming_distance_64(phash_a, phash_b)
    return round(100.0 * (1.0 - dist / 64.0), 2)


def evaluate_match(
    query_sha256: str,
    query_phash: str,
    cand_sha256: str,
    cand_phash: str,
    threshold: float = PHASH_SIMILARITY_THRESHOLD,
) -> Dict[str, object]:
    """
    Apply CS426 Assignment 3 matching rule:
      - Exact match if SHA-256 digests are identical.
      - Perceptual match if pHash similarity >= threshold (default 60%).
      - Either condition qualifies the candidate for GPU deepfake analysis.
    """
    exact = query_sha256 == cand_sha256
    dist = hamming_distance_64(query_phash, cand_phash)
    sim = round(100.0 * (1.0 - dist / 64.0), 2)
    qualifies = exact or (sim >= threshold)

    if exact:
        match_type = "exact_sha256"
    elif sim >= threshold:
        match_type = "perceptual_phash"
    else:
        match_type = "no_match"

    return {
        "exact_match": exact,
        "hamming_distance": dist,
        "phash_similarity": sim,
        "qualifies_for_deepfake": qualifies,
        "match_type": match_type,
    }


def compute_dhash_64(image_input: Union[str, Path, Image.Image]) -> str:
    """
    Compute a 64-bit horizontal gradient difference hash (dHash).
    Orthogonal to DCT pHash; used as Stage-2 verification to reject spurious ~60% collisions.
    """
    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as img:
            gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            pixels = np.asarray(gray, dtype=np.int16)
    else:
        gray = image_input.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.int16)

    diff = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    hash_int = 0
    for b in diff:
        hash_int = (hash_int << 1) | int(b)
    return f"{hash_int:016x}"


def compute_color_hist(image_input: Union[str, Path, Image.Image], bins: int = 16) -> np.ndarray:
    """Compute a normalized RGB color histogram vector (length 3*bins) for cosine comparison."""
    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as img:
            rgb = np.asarray(img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    else:
        rgb = np.asarray(image_input.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)

    parts = [np.histogram(rgb[:, :, ch], bins=bins, range=(0.0, 256.0))[0].astype(np.float32) for ch in range(3)]
    vec = np.concatenate(parts)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def cosine_similarity_vec(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Cosine similarity in [0.0, 1.0] for L2-normalized non-negative histogram vectors."""
    val = float(np.dot(vec_a, vec_b))
    return round(max(0.0, min(1.0, val)), 4)


def verify_visual_candidate(
    query_dhash: str,
    query_hist: np.ndarray,
    cand_path: Union[str, Path],
    phash_sim: float,
    exact_match: bool,
    dhash_threshold: float = DHASH_VERIFY_THRESHOLD,
    color_threshold: float = COLOR_HIST_VERIFY_THRESHOLD,
) -> Dict[str, object]:
    """
    Stage-2 visual verification for pHash >= 60% candidates.
    Rules:
      - Exact SHA-256 or high pHash (>= 80%) passes immediately.
      - Borderline pHash (60-79.9%) must ALSO agree on gradient structure (dHash)
        AND color distribution (cosine histogram similarity).
    """
    cand_dhash = compute_dhash_64(cand_path)
    cand_hist = compute_color_hist(cand_path)
    dhash_sim = phash_similarity(query_dhash, cand_dhash)
    color_sim = cosine_similarity_vec(query_hist, cand_hist)

    if exact_match:
        verified = True
        tier = "exact"
    elif phash_sim >= 80.0:
        verified = True
        tier = "high"
    elif dhash_sim >= dhash_threshold and color_sim >= color_threshold:
        verified = True
        tier = "moderate"
    else:
        verified = False
        tier = "filtered_collision"

    return {
        "dhash": cand_dhash,
        "dhash_similarity": dhash_sim,
        "color_similarity": color_sim,
        "verified": verified,
        "confidence_tier": tier,
    }


def fingerprint_image(path: Union[str, Path]) -> Tuple[str, str]:
    """Return (sha256_hex, phash_64_hex) for an image file."""
    return compute_sha256_file(path), compute_phash_64(path)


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
