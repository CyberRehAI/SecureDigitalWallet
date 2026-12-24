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