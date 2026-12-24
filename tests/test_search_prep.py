# tests/test_search_prep.py
import io
from PIL import Image
from core.search_prep import build_search_jpeg, mirror_search_jpeg, search_jpeg_has_exif

def _jpeg_with_exif() -> bytes:
    img = Image.new("RGB", (1200, 800), (40, 90, 140))
    # Asymmetric mark so horizontal mirror changes encoded bytes (solid fills are mirror-invariant).
    img.putpixel((0, 0), (255, 10, 20))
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