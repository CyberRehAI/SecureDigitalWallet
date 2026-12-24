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
