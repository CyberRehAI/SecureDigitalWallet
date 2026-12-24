"""Centralized configuration for SecureDigitalWallet."""
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent

# Auto-load key=value pairs from local .env file if present (zero extra dependencies)
_ENV_FILE = BASE_DIR / ".env"
if _ENV_FILE.is_file():
    for _raw in _ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
        _line = _raw.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _k, _v = _line.split("=", 1)
        _k = _k.strip()
        _v = _v.strip().strip('"').strip("'")
        if _k and _v and _k not in os.environ:
            os.environ[_k] = _v
DATA_DIR = BASE_DIR / "data"
VAULT_DIR = DATA_DIR / "vault_encrypted"
DATASET_DIR = DATA_DIR / "authorized_dataset"
EVIDENCE_DIR = DATA_DIR / "evidence_packages"
TAENET_PANELS_DIR = DATA_DIR / "taenet_panels"
WEB_SIGHTINGS_DIR = DATA_DIR / "web_sightings"
LIVE_CACHE_DIR = DATA_DIR / "live_cache"
RESULTS_DIR = BASE_DIR / "results"
DB_PATH = DATA_DIR / "wallet.db"
KEY_FILE = DATA_DIR / ".vault_fernet.key"

for _d in (DATA_DIR, VAULT_DIR, DATASET_DIR, EVIDENCE_DIR, TAENET_PANELS_DIR, WEB_SIGHTINGS_DIR, LIVE_CACHE_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Upload validation constraints
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_SEARCH_UPLOAD_BYTES = 500 * 1024
MAX_IMAGE_PIXELS = 40_000_000
LENS_CACHE_TTL_S = 3600
LIVE_CACHE_RETENTION_DAYS = 7

# Authorized / simulated source categories for distributed search
SOURCE_CATEGORIES = {
    "surface_web": {
        "label": "Surface Web (Public Authorized Sites)",
        "coverage_note": "Simulated authorized public-web snapshot; does not claim exhaustive internet coverage.",
    },
    "social_media": {
        "label": "Social Media (Approved Mock API / Dataset)",
        "coverage_note": "Simulated social-media platform dataset using approved synthetic posts.",
    },
    "deep_web": {
        "label": "Deep Web (Authorized Non-Indexed Repositories)",
        "coverage_note": "Simulated authorized non-indexed archive repository.",
    },
    "dark_web": {
        "label": "Dark Web (Synthetic Threat-Intelligence / Simulated Tor)",
        "coverage_note": "Approved synthetic threat-intelligence dataset simulating Tor hidden-service artifacts; no live dark-web scraping performed.",
    },
}

# Matching & Deepfake Detection Thresholds
PHASH_SIMILARITY_THRESHOLD = 60.0  # >= 60% qualifies for Stage-2 visual verification
DHASH_VERIFY_THRESHOLD = 62.0  # Stage-2 gradient-structure check to drop low-60% pHash collisions
COLOR_HIST_VERIFY_THRESHOLD = 0.70  # Stage-2 RGB histogram cosine similarity (0..1)
DEFAULT_DEEPFAKE_THRESHOLD = 50.0  # Configurable classification threshold (0-100%)
UNCERTAIN_BAND_LOW = 40.0
UNCERTAIN_BAND_HIGH = 60.0

# Pretrained Deepfake Classifier Provenance
PRIMARY_DEEPFAKE_MODEL = os.environ.get(
    "SDW_DEEPFAKE_MODEL", "prithivMLmods/Deep-Fake-Detector-v2-Model"
)
FALLBACK_DEEPFAKE_MODEL = "dima806/deepfake_vs_real_image_detection"
ENSEMBLE_DEEPFAKE_MODELS = [
    ("prithivMLmods/Deep-Fake-Detector-v2-Model", 0.55),
    ("umm-maybe/AI-image-detector", 0.35),
    ("dima806/deepfake_vs_real_image_detection", 0.10),
]
ENSEMBLE_ENABLED = os.environ.get("SDW_ENABLE_ENSEMBLE", "1") == "1"
ENSEMBLE_DISAGREE_SPREAD = 85.0  # Only override consensus on extreme disagreement (>= 85% spread)
MODEL_INPUT_SIZE = 224

# Optional Stage-2 TAENet Spatial Explainer (DigitalForensics / TAENet-Implementation)
# Off by default for general web images (enable via SDW_ENABLE_TAENET=1 for cropped face portraits)
TAENET_ENABLED = os.environ.get("SDW_ENABLE_TAENET", "0") == "1"
TAENET_REPO_DIR = Path(
    os.environ.get(
        "SDW_TAENET_REPO",
        str(BASE_DIR.parent / "DigitalForensics" / "TAENet-Implementation"),
    )
)
TAENET_CHECKPOINT_PATH = Path(
    os.environ.get(
        "SDW_TAENET_CHECKPOINT",
        str(TAENET_REPO_DIR / "runs" / "taenet_ffpp" / "best.pt"),
    )
)
# Fake-probability threshold (p_fake_pct = 0..100%):
# >= 50% => FORGED, < 50% => SOMEWHAT_AUTHENTIC
TAENET_FAKE_THRESHOLD = float(os.environ.get("SDW_TAENET_FAKE_THRESHOLD", "50.0"))

# Optional Live Web Search Adapters (Real-World Mode by default)
LIVE_WEB_ENABLED = os.environ.get("SDW_ENABLE_LIVE_WEB", "1") == "1"
INCLUDE_SIMULATED_DATASET = os.environ.get("SDW_INCLUDE_SIMULATED_DATASET", "0") == "1"
LIVE_WEB_TIMEOUT_S = int(os.environ.get("SDW_LIVE_WEB_TIMEOUT", "25"))
LIVE_WEB_MAX_PER_PROVIDER = int(os.environ.get("SDW_LIVE_WEB_MAX", "8"))
SERPAPI_KEY = os.environ.get("SDW_SERPAPI_KEY", "").strip()
ZENSERP_KEY = os.environ.get("SDW_ZENSERP_KEY", "").strip()
IMGBB_API_KEY = os.environ.get("SDW_IMGBB_KEY", "").strip()
GCV_API_KEY = os.environ.get("SDW_GCV_API_KEY", "").strip()
TOP_RESULTS_DISPLAY_LIMIT = 3

# Social domains auto-routed from surface_web discoveries into social_media
SOCIAL_DOMAINS = (
    "instagram.com",
    "facebook.com",
    "fb.com",
    "x.com",
    "twitter.com",
    "reddit.com",
    "tiktok.com",
    "pinterest.com",
    "linkedin.com",
    "threads.net",
    "youtube.com",
    "youtu.be",
    "flickr.com",
)

# Disclaimers
DEEPFAKE_DISCLAIMER = (
    "DISCLAIMER: This score is a probabilistic deep-learning model output (0-100%). "
    "It does NOT represent the percentage of pixels manipulated and does NOT constitute "
    "definitive forensic or legal proof of authenticity or fabrication."
)
METADATA_DISCLAIMER = (
    "DISCLAIMER: EXIF and source metadata can be stripped, altered, or forged. "
    "Metadata alone cannot establish the real-world identity or current physical location of an uploader."
)
COVERAGE_DISCLAIMER = (
    "COVERAGE NOTICE: Reverse-image search inspects indexed public web pages, social platforms, "
    "and analyst-captured browser sightings via configured search APIs. Results reflect indexed web "
    "coverage at scan time and do not guarantee exhaustive coverage of private or unindexed sites."
)
NCCIA_SIMULATION_DISCLAIMER = (
    "REPORTING PACKET: Generates a ready-to-file Cybercrime Complaint and DMCA Takedown packet "
    "containing verified SHA-256 hashes, timestamps, matched URLs, and deepfake analysis for manual "
    "submission to platform abuse forms or official cybercrime portals (e.g., NCCIA / FIA)."
)

# Session secret for FastAPI cookie signing
SESSION_SECRET = os.environ.get("SDW_SESSION_SECRET", "").strip()
if not SESSION_SECRET:
    raise RuntimeError("SDW_SESSION_SECRET is required")
