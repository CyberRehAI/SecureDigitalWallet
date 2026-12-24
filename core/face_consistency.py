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
