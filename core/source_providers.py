"""Real-world candidate source providers for SecureDigitalWallet.

Unifies four lawful, provenance-tagged candidate pools so MPI ranks can hash and
verify real web/social artifacts in parallel without rate-limit abuse or live dark-web scraping:
  1. Browser Extension Captures (`browser_capture`) — real page/image URLs captured by the analyst.
  2. Free Live Open-Web APIs (`live_open_api`) — Openverse & Wikimedia Commons (zero API key needed).
     Hits from known social domains are automatically routed to `social_media`.
  3. Opt-in SerpApi Google Lens (`live_serpapi`) — activates only when `SDW_SERPAPI_KEY` is set.
  4. Offline Authorized Corpus & Simulated Threat-Intel Feed (`authorized_dataset` / `simulated_threat_intel`)
     — keeps deterministic MPI 1/2/4-rank scaling benchmarks working offline.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.config import (
    GCV_API_KEY,
    IMGBB_API_KEY,
    LIVE_CACHE_DIR,
    LIVE_WEB_ENABLED,
    LIVE_WEB_MAX_PER_PROVIDER,
    LIVE_WEB_TIMEOUT_S,
    SERPAPI_KEY,
    SOCIAL_DOMAINS,
    ZENSERP_KEY,
)
from core.search_cache import load_cached_search, store_cached_search
from core.search_prep import build_search_jpeg, crop_face_search_jpeg, mirror_search_jpeg

USER_AGENT = "SecureDigitalWallet/1.0 (CS426 Academic Forensic Prototype)"
_IMAGE_EXT_BY_CT = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}


def classify_source_category(url: str, fallback: str = "surface_web") -> str:
    """Route URLs hosted on social platforms into `social_media` automatically."""
    if not url:
        return fallback
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except Exception:
        return fallback
    if any(host == d or host.endswith("." + d) for d in SOCIAL_DOMAINS):
        return "social_media"
    return fallback


def _safe_filename(prefix: str, url: str, content_type: str = "image/jpeg") -> str:
    digest = hashlib.sha256(url.encode("utf-8", "ignore")).hexdigest()[:12]
    ext = _IMAGE_EXT_BY_CT.get(content_type.split(";")[0].strip().lower())
    if not ext:
        suffix = Path(urllib.parse.urlparse(url).path).suffix.lower()
        ext = suffix if suffix in {".jpg", ".jpeg", ".png", ".webp"} else ".jpg"
    return f"{prefix}_{digest}{ext}"


def _download_image(url: str, dest_dir: Path, prefix: str) -> Optional[Path]:
    """Download a candidate image safely with size and timeout caps."""
    if not url.startswith(("http://", "https://")):
        return None
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=LIVE_WEB_TIMEOUT_S) as resp:
            ctype = resp.headers.get("Content-Type", "image/jpeg")
            if not ctype.lower().startswith("image/"):
                return None
            data = resp.read(5 * 1024 * 1024 + 1)
            if not data or len(data) > 5 * 1024 * 1024:
                return None
            dest_dir.mkdir(parents=True, exist_ok=True)
            out_path = dest_dir / _safe_filename(prefix, url, ctype)
            out_path.write_bytes(data)
            return out_path
    except Exception:
        return None


def _http_get_json(url: str) -> Optional[Dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=LIVE_WEB_TIMEOUT_S) as resp:
            return json.loads(resp.read().decode("utf-8", "ignore"))
    except urllib.error.HTTPError as exc:
        try:
            return json.loads(exc.read().decode("utf-8", "ignore"))
        except Exception:
            return {"error": f"HTTP {exc.code}"}
    except Exception:
        return None


def fetch_openverse_candidates(query: str, max_results: int = LIVE_WEB_MAX_PER_PROVIDER) -> List[Dict[str, Any]]:
    """Zero-key real public-web image search via Openverse API (CC / public web)."""
    q = query.strip()
    if not q:
        return []
    cache_dir = LIVE_CACHE_DIR / ("ov_" + hashlib.sha256(q.lower().encode("utf-8")).hexdigest()[:10])
    params = urllib.parse.urlencode({"q": q, "page_size": max_results})
    data = _http_get_json(f"https://api.openverse.org/v1/images/?{params}")
    if not data:
        return []

    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(data.get("results", [])[:max_results], start=1):
        img_url = item.get("thumbnail") or item.get("url") or ""
        page_url = item.get("foreign_landing_url") or item.get("url") or img_url
        saved = _download_image(img_url, cache_dir, f"ov{idx:02d}")
        if not saved:
            continue
        cat = classify_source_category(page_url, fallback=classify_source_category(img_url, "surface_web"))
        out.append(
            {
                "source_category": cat,
                "source_url": page_url,
                "dataset_id": f"OV-{saved.stem.upper()}",
                "public_post_ref": str(item.get("title") or "")[:80],
                "candidate_path": str(saved),
                "ground_truth": "live_web",
                "provenance": "live_open_api",
            }
        )
    return out


def fetch_wikimedia_candidates(query: str, max_results: int = LIVE_WEB_MAX_PER_PROVIDER) -> List[Dict[str, Any]]:
    """Zero-key real public-domain/CC web image search via Wikimedia Commons API."""
    q = query.strip()
    if not q:
        return []
    cache_dir = LIVE_CACHE_DIR / ("wm_" + hashlib.sha256(q.lower().encode("utf-8")).hexdigest()[:10])
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"{q} filetype:bitmap",
            "gsrnamespace": "6",
            "gsrlimit": str(max_results),
            "prop": "imageinfo",
            "iiprop": "url|mime",
            "iiurlwidth": "640",
            "format": "json",
        }
    )
    data = _http_get_json(f"https://commons.wikimedia.org/w/api.php?{params}")
    if not data:
        return []

    pages = (data.get("query") or {}).get("pages") or {}
    out: List[Dict[str, Any]] = []
    for idx, page in enumerate(pages.values(), start=1):
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = str(info.get("mime") or "").lower()
        if mime not in {"image/jpeg", "image/png", "image/webp"}:
            continue
        img_url = info.get("thumburl") or info.get("url") or ""
        page_url = info.get("descriptionurl") or img_url
        saved = _download_image(img_url, cache_dir, f"wm{idx:02d}")
        if not saved:
            continue
        out.append(
            {
                "source_category": classify_source_category(page_url, "surface_web"),
                "source_url": page_url,
                "dataset_id": f"WM-{saved.stem.upper()}",
                "public_post_ref": str(page.get("title") or "")[:80],
                "candidate_path": str(saved),
                "ground_truth": "live_web",
                "provenance": "live_open_api",
            }
        )
        if len(out) >= max_results:
            break
    return out


def fetch_serpapi_lens_candidates(
    image_url: str,
    max_results: int = LIVE_WEB_MAX_PER_PROVIDER,
    deep_mode: bool = False,
) -> List[Dict[str, Any]]:
    """Live Google Lens reverse-image search via SerpApi (when SDW_SERPAPI_KEY is set)."""
    if not SERPAPI_KEY or not image_url.startswith(("http://", "https://")):
        return []
    cache_dir = LIVE_CACHE_DIR / ("sa_" + hashlib.sha256(image_url.encode("utf-8")).hexdigest()[:10])
    params_dict: Dict[str, Any] = {"engine": "google_lens", "url": image_url, "api_key": SERPAPI_KEY}
    if deep_mode:
        params_dict["type"] = "all"
    params = urllib.parse.urlencode(params_dict)
    data = _http_get_json(f"https://serpapi.com/search.json?{params}")
    if not data or data.get("error"):
        return []

    raw_pool: List[Dict[str, Any]] = []
    if deep_mode:
        raw_pool.extend(data.get("exact_matches") or [])
    raw_pool.extend(data.get("visual_matches") or [])

    seen_links = set()
    out: List[Dict[str, Any]] = []
    for idx, match in enumerate(raw_pool, start=1):
        thumb_url = match.get("thumbnail") or ""
        link = match.get("link") or thumb_url
        if not thumb_url or link in seen_links:
            continue
        seen_links.add(link)
        saved = _download_image(thumb_url, cache_dir, f"sa{idx:02d}")
        if not saved:
            continue
        title = str(match.get("title") or "")[:90]
        publisher = str(match.get("source") or "").strip()[:60]
        post_ref = f"{publisher} — {title}" if (publisher and title) else (publisher or title)
        out.append(
            {
                "source_category": classify_source_category(link, "surface_web"),
                "source_url": link,
                "dataset_id": f"GL-{saved.stem.upper()}",
                "public_post_ref": post_ref[:110],
                "candidate_path": str(saved),
                "ground_truth": "live_web",
                "provenance": "live_serpapi",
            }
        )
        if len(out) >= max_results:
            break
    return out


def sanitize_keywords_from_filename(filename: str) -> str:
    """Extract clean optional search words from a filename if user didn't enter explicit keywords."""
    stem = Path(filename).stem
    tokens = [t for t in re.split(r"[^a-zA-Z]+", stem) if len(t) >= 3]
    stop = {"img", "image", "photo", "pic", "scan", "upload", "query", "test", "copy", "final", "edit"}
    cleaned = [t for t in tokens if t.lower() not in stop]
    return " ".join(cleaned[:3])


def load_browser_sighting_candidates(available_sources: List[str]) -> List[Dict[str, Any]]:
    """Load real images previously captured via the browser extension from SQLite."""
    try:
        from core.database import list_web_sightings
        rows = list_web_sightings(limit=250)
    except Exception:
        return []

    out: List[Dict[str, Any]] = []
    for r in rows:
        cat = r.get("source_category") or "surface_web"
        if cat not in available_sources:
            continue
        spath = Path(r.get("saved_path") or "")
        if not spath.is_file():
            continue
        out.append(
            {
                "source_category": cat,
                "source_url": r.get("page_url") or r.get("image_url") or "browser://capture",
                "dataset_id": r["sighting_id"],
                "public_post_ref": r.get("filename") or "",
                "candidate_path": str(spath),
                "ground_truth": "browser_capture",
                "provenance": "browser_capture",
            }
        )
    return out


def fetch_live_web_candidates(
    available_sources: List[str],
    live_query: str = "",
    max_per_provider: int = LIVE_WEB_MAX_PER_PROVIDER,
) -> Dict[str, Any]:
    """Fetch real zero-cost public-web candidates and auto-route social domains to `social_media`."""
    if not LIVE_WEB_ENABLED or not live_query.strip():
        return {"candidates": [], "providers_used": [], "errors": []}
    if not any(s in available_sources for s in ("surface_web", "social_media")):
        return {"candidates": [], "providers_used": [], "errors": []}

    fetched: List[Dict[str, Any]] = []
    providers_used: List[str] = []
    errors: List[str] = []

    for name, fn in (
        ("openverse", fetch_openverse_candidates),
        ("wikimedia", fetch_wikimedia_candidates),
    ):
        try:
            items = fn(live_query, max_results=max_per_provider)
            if items:
                providers_used.append(name)
                for item in items:
                    if item["source_category"] in available_sources:
                        fetched.append(item)
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    return {"candidates": fetched, "providers_used": providers_used, "errors": errors}


def _http_post_json(url: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=LIVE_WEB_TIMEOUT_S) as resp:
            return json.loads(resp.read().decode("utf-8", "ignore"))
    except Exception:
        return None


def fetch_gcv_web_detection_by_image(
    image_bytes: bytes,
    max_results: int = 6,
) -> List[Dict[str, Any]]:
    """
    True reverse-image search by raw image bytes (NO keywords, NO public image host)
    via Google Cloud Vision WEB_DETECTION REST API when SDW_GCV_API_KEY is set.
    """
    if not GCV_API_KEY or not image_bytes:
        return []
    digest = hashlib.sha256(image_bytes).hexdigest()[:10]
    cache_dir = LIVE_CACHE_DIR / f"gcv_{digest}"
    b64 = base64.b64encode(image_bytes).decode("ascii")
    url = f"https://vision.googleapis.com/v1/images:annotate?key={urllib.parse.quote(GCV_API_KEY)}"
    payload = {
        "requests": [
            {
                "image": {"content": b64},
                "features": [{"type": "WEB_DETECTION", "maxResults": max_results * 2}],
            }
        ]
    }
    data = _http_post_json(url, payload)
    if not data:
        return []

    responses = data.get("responses") or []
    web_det = (responses[0].get("webDetection") if responses else None) or {}
    out: List[Dict[str, Any]] = []

    # 1. Exact/partial pages containing the image
    for idx, page in enumerate(web_det.get("pagesWithMatchingImages") or [], start=1):
        page_url = page.get("url") or ""
        title = str(page.get("pageTitle") or "")[:100]
        full_imgs = page.get("fullMatchingImages") or []
        part_imgs = page.get("partialMatchingImages") or []
        img_list = full_imgs or part_imgs
        if not img_list:
            continue
        img_url = img_list[0].get("url") or ""
        saved = _download_image(img_url, cache_dir, f"gcv{idx:02d}")
        if not saved:
            continue
        out.append(
            {
                "source_category": classify_source_category(page_url, "surface_web"),
                "source_url": page_url or img_url,
                "dataset_id": f"GCV-{saved.stem.upper()}",
                "public_post_ref": title,
                "candidate_path": str(saved),
                "ground_truth": "live_reverse_image",
                "provenance": "live_gcv_vision",
            }
        )
        if len(out) >= max_results:
            return out

    # 2. Visually similar fallback from Web Detection
    for idx, sim in enumerate(web_det.get("visuallySimilarImages") or [], start=len(out) + 1):
        img_url = sim.get("url") or ""
        saved = _download_image(img_url, cache_dir, f"gcvsim{idx:02d}")
        if not saved:
            continue
        out.append(
            {
                "source_category": classify_source_category(img_url, "surface_web"),
                "source_url": img_url,
                "dataset_id": f"GCV-{saved.stem.upper()}",
                "public_post_ref": "Visually similar web image",
                "candidate_path": str(saved),
                "ground_truth": "live_reverse_image",
                "provenance": "live_gcv_vision",
            }
        )
        if len(out) >= max_results:
            break
    return out


def _upload_ephemeral_imgbb(image_bytes: bytes, expiration_s: int = 120) -> Optional[str]:
    """Upload temporary image to ImgBB (auto-expires in 120s) for SerpApi Google Lens queries."""
    if not IMGBB_API_KEY or not image_bytes:
        return None
    form = urllib.parse.urlencode(
        {
            "key": IMGBB_API_KEY,
            "expiration": str(expiration_s),
            "image": base64.b64encode(image_bytes).decode("ascii"),
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://api.imgbb.com/1/upload",
        data=form,
        method="POST",
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/x-www-form-urlencoded"},
    )
    try:
        with urllib.request.urlopen(req, timeout=LIVE_WEB_TIMEOUT_S) as resp:
            res = json.loads(resp.read().decode("utf-8", "ignore"))
            return ((res.get("data") or {}).get("url") or "").strip() or None
    except Exception:
        return None


def upload_serpapi_image(jpeg_bytes: bytes) -> str:
    if not SERPAPI_KEY:
        raise RuntimeError("SDW_SERPAPI_KEY is required for live search")
    if len(jpeg_bytes) > 500 * 1024:
        raise RuntimeError("Search copy exceeds SerpApi 500 KB limit")
    boundary = "----SDWBoundary7MA4YWxkTrZu0gW"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="api_key"\r\n\r\n'
        f"{SERPAPI_KEY}\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="image"; filename="search.jpg"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode("utf-8") + jpeg_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    req = urllib.request.Request(
        "https://serpapi.com/image",
        data=body,
        method="POST",
        headers={"User-Agent": USER_AGENT, "Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=LIVE_WEB_TIMEOUT_S) as resp:
        payload = json.loads(resp.read().decode("utf-8", "ignore"))
    image_id = str(payload.get("image_id") or "").strip()
    if not image_id:
        raise RuntimeError(payload.get("error") or "SerpApi image upload failed")
    return image_id


def _candidate_from_lens_item(match: dict, cache_dir: Path, prefix: str, idx: int) -> dict | None:
    image_url = match.get("image") or match.get("thumbnail") or ""
    page_url = match.get("link") or image_url
    saved = _download_image(image_url, cache_dir, f"{prefix}{idx:02d}")
    if not saved and match.get("thumbnail") and match.get("thumbnail") != image_url:
        saved = _download_image(match.get("thumbnail"), cache_dir, f"{prefix}{idx:02d}t")
    if not saved:
        return None
    title = str(match.get("title") or "")[:90]
    publisher = str(match.get("source") or "").strip()[:60]
    return {
        "source_category": classify_source_category(page_url, "surface_web"),
        "source_url": page_url,
        "dataset_id": f"GL-{saved.stem.upper()}",
        "public_post_ref": f"{publisher} — {title}".strip(" —")[:110],
        "candidate_path": str(saved),
        "ground_truth": "live_reverse_image",
        "provenance": "live_serpapi",
        "lens_type": prefix,
    }


def search_lens_by_image_id(image_id: str, lens_type: str, max_results: int) -> list:
    params = urllib.parse.urlencode({
        "engine": "google_lens",
        "image_id": image_id,
        "type": lens_type,
        "api_key": SERPAPI_KEY,
        "auto_crop": "false",
    })
    data = _http_get_json(f"https://serpapi.com/search.json?{params}")
    if not data or data.get("error"):
        raise RuntimeError((data or {}).get("error") or f"Lens {lens_type} search failed")
    pool = data.get("exact_matches") if lens_type == "exact_matches" else data.get("visual_matches")
    cache_dir = LIVE_CACHE_DIR / f"sa_{image_id[:10]}_{lens_type[:2]}"
    out = []
    for idx, match in enumerate(pool or [], start=1):
        item = _candidate_from_lens_item(match, cache_dir, lens_type[:2], idx)
        if item:
            out.append(item)
        if len(out) >= max_results:
            break
    return out


def reverse_search_by_image(query_path: Path, available_sources: List[str], max_results: int = 6, deep_mode: bool = False) -> Dict[str, Any]:
    if not LIVE_WEB_ENABLED or not query_path.is_file():
        return {"candidates": [], "providers_used": [], "errors": []}
    if not SERPAPI_KEY:
        return {"candidates": [], "providers_used": [], "errors": ["SDW_SERPAPI_KEY is required for live search"]}

    raw_bytes = query_path.read_bytes()
    copies = [("full", build_search_jpeg(raw_bytes))]
    if deep_mode:
        copies.append(("mirror", mirror_search_jpeg(copies[0][1])))
        face = crop_face_search_jpeg(copies[0][1])
        if face:
            copies.append(("face", face))

    fetched, seen, errors = [], set(), []
    limit = 12 if deep_mode else 8
    for label, jpeg in copies:
        cached = load_cached_search(jpeg)
        if cached is None:
            try:
                image_id = upload_serpapi_image(jpeg)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_exact = pool.submit(search_lens_by_image_id, image_id, "exact_matches", limit)
                    fut_visual = pool.submit(search_lens_by_image_id, image_id, "visual_matches", limit)
                    exact_items = fut_exact.result()
                    visual_items = fut_visual.result()
                cached = exact_items + visual_items
                store_cached_search(jpeg, cached)
            except Exception as exc:
                errors.append(f"{label}: {exc}")
                cached = []
        for item in cached:
            url = item.get("source_url", "")
            if url in seen:
                continue
            if item["source_category"] in available_sources or deep_mode or item["source_category"] == "surface_web":
                seen.add(url)
                fetched.append(item)
    providers = ["serpapi_google_lens"] if fetched or not errors else []
    return {"candidates": fetched, "providers_used": providers, "errors": errors}


def fetch_zenserp_reverse_candidates(
    image_url: str, max_results: int = LIVE_WEB_MAX_PER_PROVIDER
) -> List[Dict[str, Any]]:
    """Automatic failover reverse-image search via Zenserp API (when SDW_ZENSERP_KEY is set)."""
    if not ZENSERP_KEY or not image_url.startswith(("http://", "https://")):
        return []
    cache_dir = LIVE_CACHE_DIR / ("zs_" + hashlib.sha256(image_url.encode("utf-8")).hexdigest()[:10])
    params = urllib.parse.urlencode({"image_url": image_url, "apikey": ZENSERP_KEY})
    data = _http_get_json(f"https://app.zenserp.com/api/v2/search?{params}")
    if not data or data.get("error"):
        return []

    pool: List[Dict[str, Any]] = []
    rev = data.get("reverse_image_results") or {}
    if isinstance(rev, dict):
        for bucket in ("pages_with_matching_images", "inline_images", "organic"):
            pool.extend(rev.get(bucket) or [])
    elif isinstance(rev, list):
        pool.extend(rev)
    pool.extend(data.get("image_results") or [])

    out: List[Dict[str, Any]] = []
    for idx, match in enumerate(pool, start=1):
        thumb_url = match.get("thumbnail") or match.get("sourceUrl") or ""
        link = match.get("url") or match.get("link") or thumb_url
        if not thumb_url:
            continue
        saved = _download_image(thumb_url, cache_dir, f"zs{idx:02d}")
        if not saved:
            continue
        title = str(match.get("title") or "")[:95]
        out.append(
            {
                "source_category": classify_source_category(link, "surface_web"),
                "source_url": link,
                "dataset_id": f"ZS-{saved.stem.upper()}",
                "public_post_ref": title,
                "candidate_path": str(saved),
                "ground_truth": "live_web",
                "provenance": "live_zenserp",
            }
        )
        if len(out) >= max_results:
            break
    return out
