# tests/test_search_cache.py
from core.search_cache import load_cached_search, store_cached_search

def test_cache_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr("core.search_cache.CACHE_DIR", tmp_path)
    jpeg = b"abc123"
    assert load_cached_search(jpeg) is None
    store_cached_search(jpeg, [{"source_url": "https://example.com"}])
    rows = load_cached_search(jpeg)
    assert rows[0]["source_url"] == "https://example.com"
