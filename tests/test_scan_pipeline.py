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

def test_empty_scan_copy_constant():
    from app.main import EMPTY_CONFIRMED_COPY
    assert EMPTY_CONFIRMED_COPY == "No verified copies found on the indexed public web."
