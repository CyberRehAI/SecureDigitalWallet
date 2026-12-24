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
