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
