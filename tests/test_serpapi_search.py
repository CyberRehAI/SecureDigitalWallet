# tests/test_serpapi_search.py
from core import source_providers as sp

def test_reverse_search_uses_image_id_and_both_lens_types(monkeypatch, tmp_path):
    query = tmp_path / "q.jpg"
    query.write_bytes(b"not-a-real-image")
    calls = []

    def fake_build(raw):
        return b"jpeg-bytes"

    def fake_upload(jpeg_bytes):
        assert jpeg_bytes == b"jpeg-bytes"
        return "img123"

    def fake_search(image_id, lens_type, max_results):
        calls.append((image_id, lens_type))
        return [{
            "source_category": "surface_web",
            "source_url": f"https://example.com/{lens_type}",
            "dataset_id": lens_type,
            "public_post_ref": lens_type,
            "candidate_path": str(query),
            "ground_truth": "live_reverse_image",
            "provenance": "live_serpapi",
        }]

    monkeypatch.setattr(sp, "SERPAPI_KEY", "test-key")
    monkeypatch.setattr(sp, "build_search_jpeg", fake_build)
    monkeypatch.setattr(sp, "upload_serpapi_image", fake_upload)
    monkeypatch.setattr(sp, "search_lens_by_image_id", fake_search)
    monkeypatch.setattr(sp, "load_cached_search", lambda jpeg: None)
    monkeypatch.setattr(sp, "store_cached_search", lambda jpeg, rows: None)
    monkeypatch.setattr(sp, "_upload_ephemeral_imgbb", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ImgBB used")))

    result = sp.reverse_search_by_image(query, ["surface_web", "social_media"], deep_mode=False)
    assert ("img123", "exact_matches") in calls
    assert ("img123", "visual_matches") in calls
    assert "serpapi_google_lens" in result["providers_used"]
    assert all("ibb.co" not in c["source_url"] for c in result["candidates"])
