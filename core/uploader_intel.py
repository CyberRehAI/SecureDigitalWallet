"""Uploader & source intelligence extraction for the Scammer / Uploader Report.

Extracts strictly verifiable public signals from matched URLs, live webpage HTML headers
(when reachable over HTTP/HTTPS within a strict 4s timeout), and EXIF metadata:
  - Website domain & full source URL
  - Public uploader handle / author (URL patterns + HTML meta/OpenGraph tags)
  - Upload / published / last-modified timestamp (HTML meta, HTTP Last-Modified, EXIF)
  - Page title / post reference & forensic anomaly summary

Never fabricates private identities when a platform does not expose an uploader handle.
"""
from __future__ import annotations

from html.parser import HTMLParser
import re
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

USER_AGENT = "SecureDigitalWallet/1.0 (Forensic Provenance Inspector)"

_SOCIAL_HANDLE_PATTERNS = [
    re.compile(r"(?:instagram\.com|threads\.net)/([A-Za-z0-9._]{2,40})(?:/|$)", re.I),
    re.compile(r"(?:x\.com|twitter\.com)/([A-Za-z0-9_]{2,30})(?:/status/|/|$)", re.I),
    re.compile(r"reddit\.com/(?:u|user)/([A-Za-z0-9_-]{2,30})(?:/|$)", re.I),
    re.compile(r"reddit\.com/(r/[A-Za-z0-9_]{2,30})(?:/|$)", re.I),
    re.compile(r"tiktok\.com/@([A-Za-z0-9._]{2,40})(?:/|$)", re.I),
    re.compile(r"flickr\.com/photos/([A-Za-z0-9@._-]{2,45})(?:/|$)", re.I),
    re.compile(r"pinterest\.com/([A-Za-z0-9_]{2,40})(?:/|$)", re.I),
    re.compile(r"facebook\.com/([A-Za-z0-9._]{3,50})(?:/|$)", re.I),
    re.compile(r"/u/([A-Za-z0-9._-]{2,40})(?:/|$)", re.I),
    re.compile(r"/@([A-Za-z0-9._-]{2,40})(?:/|$)", re.I),
]

_RESERVED_SEGMENTS = {
    "p", "reel", "reels", "stories", "explore", "share", "sharer", "photo",
    "photos", "watch", "home", "search", "login", "i", "intent", "hashtag",
}


class _MetaExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_title = False
        self.title_parts: List[str] = []
        self.meta: Dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list) -> None:
        t = tag.lower()
        if t == "title":
            self.in_title = True
        elif t == "meta":
            ad = {str(k).lower(): str(v or "") for k, v in attrs if k}
            key = (ad.get("property") or ad.get("name") or ad.get("itemprop") or "").strip().lower()
            val = ad.get("content", "").strip()
            if key and val and key not in self.meta:
                self.meta[key] = val[:160]

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self.in_title = False

    def handle_data(self, data: str) -> None:
        if self.in_title and len(self.title_parts) < 5:
            self.title_parts.append(data)


def parse_domain(url: str) -> str:
    if not url:
        return "unknown"
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        return host[4:] if host.startswith("www.") else (host or "local-source")
    except Exception:
        return "unknown"


def extract_handle_from_url(url: str) -> Optional[str]:
    if not url:
        return None
    for pat in _SOCIAL_HANDLE_PATTERNS:
        m = pat.search(url)
        if m:
            cand = m.group(1).strip("/")
            if cand.lower() not in _RESERVED_SEGMENTS:
                return cand if cand.startswith(("r/", "@")) else f"@{cand}"
    return None


def _probe_live_page_meta(url: str, timeout_s: int = 4) -> Dict[str, Optional[str]]:
    """Lightweight metadata probe for public http/https pages (skips .local / simulated hosts)."""
    out: Dict[str, Optional[str]] = {"author": None, "published": None, "title": None}
    if not url.startswith(("http://", "https://")):
        return out
    host = parse_domain(url)
    if host.endswith(".local") or "authorized.local" in host or host in {"127.0.0.1", "localhost"}:
        return out

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,*/*;q=0.8"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            last_mod = resp.headers.get("Last-Modified")
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if last_mod:
                out["published"] = last_mod.strip()[:64]
            if "html" not in ctype:
                return out
            raw_html = resp.read(96 * 1024).decode("utf-8", "ignore")
    except Exception:
        return out

    parser = _MetaExtractor()
    try:
        parser.feed(raw_html)
    except Exception:
        pass

    title = " ".join("".join(parser.title_parts).split()).strip()
    out["title"] = (parser.meta.get("og:title") or parser.meta.get("twitter:title") or title or "")[:140] or None
    out["author"] = (
        parser.meta.get("author")
        or parser.meta.get("article:author")
        or parser.meta.get("twitter:creator")
        or parser.meta.get("og:site_name")
        or None
    )
    pub = (
        parser.meta.get("article:published_time")
        or parser.meta.get("og:updated_time")
        or parser.meta.get("date")
        or parser.meta.get("pubdate")
        or out["published"]
    )
    out["published"] = pub[:64] if pub else None
    return out


def build_scammer_report(
    source_url: str,
    source_category: str,
    public_post_ref: str = "",
    provenance: str = "authorized_dataset",
    exif: Optional[Dict[str, Any]] = None,
    metadata_flags: Optional[List[str]] = None,
    collected_at_utc: str = "",
    probe_network: bool = True,
) -> Dict[str, Any]:
    """Assemble structured uploader/website intelligence for a matched image."""
    exif_d = exif or {}
    flags = metadata_flags or []
    domain = parse_domain(source_url)
    url_handle = extract_handle_from_url(source_url)

    live_meta = _probe_live_page_meta(source_url) if probe_network else {"author": None, "published": None, "title": None}

    uploader = url_handle or live_meta.get("author")
    if not uploader:
        if public_post_ref and not public_post_ref.lower().startswith(("post-", "sw-ref-", "sm-ref-", "dk-ref-")):
            uploader = public_post_ref
        else:
            uploader = "Not publicly exposed on page"

    upload_time = (
        live_meta.get("published")
        or exif_d.get("datetime_original")
        or exif_d.get("datetime_modified")
    )
    upload_time_source = (
        "Webpage published header"
        if live_meta.get("published")
        else ("Embedded EXIF timestamp" if upload_time else "First detected during scan")
    )
    if not upload_time:
        upload_time = collected_at_utc or "Recorded at scan time"

    page_title = live_meta.get("title") or public_post_ref or domain

    return {
        "website_domain": domain,
        "page_url": source_url,
        "source_category": source_category,
        "provenance": provenance,
        "page_title": page_title,
        "uploader_identity": uploader,
        "upload_timestamp": upload_time,
        "timestamp_basis": upload_time_source,
        "editing_software": exif_d.get("software") or "None detected in EXIF",
        "camera_device": (f"{exif_d.get('make') or ''} {exif_d.get('model') or ''}").strip() or "Stripped / Unknown",
        "gps_status": (
            "GPS coordinates embedded (redacted by default)"
            if exif_d.get("gps_present") and exif_d.get("gps_redacted")
            else (f"GPS: {exif_d.get('gps_coordinates')}" if exif_d.get("gps_present") else "No GPS tags")
        ),
        "anomaly_count": len(flags),
        "note": "Derived strictly from public URL/page metadata and image EXIF; hidden platform identities are never fabricated.",
    }
