# SecureDigitalWallet Real-World Local Photo Protection Design

**Date:** 2026-12-24  
**Status:** Approved in conversation; awaiting written-spec review  
**Scope:** First real-world version, personal local use

## Goal

Turn the current CS426 prototype into a private local photo-protection app.

The user uploads **their own** photos. The app stores them encrypted, searches the public indexed web for copies and similar versions, verifies candidates locally, checks confirmed copies for likely AI edits, and shows the source page plus public uploader signals.

Success means:

- A photo can be vaulted and scanned without putting the original on a public image host.
- Search returns verified copies and a separate similar-leads list.
- Empty results are reported honestly.
- Vault images stay owner-only and encrypted at rest.

## Out of scope for this version

- Public hosting, billing, or multi-user internet launch
- Scheduled monitoring and email alerts
- Live dark-web or Tor search
- Face-identity search against a people database
- Automatic NCCIA or platform complaint submission
- Paid extra engines: TinEye, official Yandex Cloud, Lenso.ai
- A self-built web crawler

## Product rules

- Search only the user's own uploaded photos.
- Coverage is the public indexed web, including social pages search engines can already see.
- Private accounts, DMs, closed groups, and in-app-only posts are unreachable.
- "Uploader data" means public page signals: URL, domain, handle if exposed, timestamps, and EXIF flags.
- Deepfake scores are review warnings, not legal verdicts.
- Evidence export prepares a packet. The user files reports themselves.

## Architecture

Keep the existing FastAPI + Jinja2 + SQLite app and replace the live search path.

```text
Login
  -> Upload / validate / hash / Fernet-encrypt
  -> Scan
       -> decrypt original in memory
       -> build stripped search copies
       -> SerpApi Image API upload
       -> Lens exact_matches + visual_matches
       -> download candidates
       -> local verification
       -> deepfake check on confirmed copies
       -> source report + evidence ZIP
```

Default bind address is `127.0.0.1`. MPI remains available for CS426 benchmarks and is not the main real-world search path.

## Components

### Vault and auth

Files: `core/storage.py`, `core/database.py`, `app/main.py`, login templates.

- Keep Fernet encryption, SHA-256, and pHash on upload.
- Require `SDW_SESSION_SECRET` from `.env`. If it is missing, the app refuses to start.
- Remove the demo password from the login page.
- Keep PBKDF2 password hashing.
- Rate-limit login to 5 failed attempts per username per 15 minutes.
- Session cookies stay `HttpOnly` and `SameSite=Lax`.
- Every image, scan, preview, cache file, and evidence ZIP is owner-checked.

### Search adapter

File: `core/source_providers.py`.

- Remove ImgBB upload and Zenserp from the live path.
- Upload a compressed search copy to `POST https://serpapi.com/image`.
- Search Google Lens with `image_id`.
- Always request both `type=exact_matches` and `type=visual_matches`.
- Do not fall back to a simulated dataset when live search fails.

### Scan pipeline

Files: `app/main.py`, `core/mpi_search.py`.

- Simple Scan and Deep Scan use live Lens results plus optional browser captures.
- Compare candidates against the original vault image, not the compressed search copy.
- Keep confirmed copies and similar leads in separate lists.

### Local verifier

Files: `core/hashing.py` plus a PDQ helper.

- SHA-256 for exact files.
- PDQ as the main perceptual hash.
- pHash, dHash, color, palette, and background as supporting checks.
- If the query photo contains a face, run a local face-consistency check only to confirm "same photo," not to identify strangers.

### Deepfake check

File: `core/cuda_deepfake.py`.

- Run on confirmed copies.
- Show score, uncertain band, model name, and "needs human review."
- Similar leads may be scored, but the UI must say the image is not confirmed as the user's photo.
- If the model is unavailable, mark the AI check unavailable and keep search results.

### Source report and evidence

Files: `core/uploader_intel.py`, `core/metadata.py`, scan templates.

- Rename "scammer report" to source/uploader report.
- Show page URL, domain, public handle if present, timestamps, and EXIF flags.
- GPS stays hidden unless authorized evidence mode is enabled.
- Evidence ZIP contains hashes, timestamps, URLs, matched images, and coverage disclaimer.
- Buttons open official platform report pages and `https://complaint.nccia.gov.pk`. The app does not submit a complaint.

### UI

- Dashboard flow: upload, scan, results.
- Hide simulated dark-web controls from the normal scan flow.
- Keep benchmarks and audit log as optional local tools.

## Search pipeline

This is the highest-priority part of the version.

### 1. Prepare search copies

- Decrypt the vault original in memory.
- Strip EXIF/GPS.
- Keep original aspect ratio.
- Convert to JPEG and compress under SerpApi's 500 KB limit.
- Simple Scan uses the full photo only.
- Deep Scan also builds a mirrored copy.
- Deep Scan adds a subject crop only when a face is detected; the crop is the face box padded by 20% on each side. If no face is detected, the crop query is skipped.

### 2. Upload and search

- Upload each search copy to SerpApi Image API. Upload is free.
- `image_id` currently works with `engine=google_lens` only.
- Run exact and visual searches in parallel.
- `auto_crop` stays off.
- Simple Scan: full photo, 2 credits.
- Deep Scan: full + mirror + optional crop, up to 6 credits.

### 3. Cache

- Cache Lens results locally by vault SHA-256 for 1 hour.
- Repeat scans of the same photo reuse cache and save credits.

### 4. Download candidates

- Prefer the full `image` URL.
- Fall back to `thumbnail` only if the full image cannot be fetched.
- Cap download size at 5 MB and keep the existing timeout.
- Deduplicate by page URL before download.
- Store downloads in the local live cache.

### 5. Verify locally

Lens labels are leads, not matches.

- SHA-256 identical: confirmed exact copy.
- PDQ Hamming distance `<= 31` and PDQ quality `>= 50`, or pHash similarity `>= 80%`: confirmed near-copy.
- pHash similarity `60%` to `79.9%`: keep as confirmed only if dHash similarity `>= 62%` and color-histogram cosine `>= 0.70`.
- Downloaded Lens hit that fails the rules above: similar lead, not a confirmed copy.
- Unrelated photos: drop.
- Face-consistency, when used, can confirm a borderline same-photo candidate. It cannot by itself turn an unrelated photo into a match.

### 6. Rank and display

1. Confirmed exact copies
2. Confirmed near-copies
3. Similar leads

Each card shows source page, preview, match type, similarity, and public uploader signals. Social URLs are tagged as social media.

### 7. Empty states

No confirmed copies means: "No verified copies found on the indexed public web." It does not mean the photo is nowhere online.

## Data flow

1. User signs in locally.
2. Upload is validated, hashed, encrypted, and stored.
3. Scan decrypts the original in memory and builds search copies.
4. Search copies go to SerpApi; originals stay in the vault.
5. Candidate URLs are merged, downloaded, and verified locally.
6. Confirmed copies get deepfake scoring and source extraction.
7. Results page shows confirmed copies, similar leads, warnings, and evidence export.
8. Temp search files are deleted after success or failure.

## Security

Threat model: another person on the same machine, a stolen laptop, a malicious upload, a leaked API key, or a reverse-search provider seeing more of the photo than needed.

- Vault key stays in `data/.vault_fernet.key` with owner-only permissions.
- Decrypted originals are never written back into the vault folder.
- Search copies exist only in memory or a temp file deleted after the scan.
- API keys stay in `.env` and never appear in HTML or logs.
- Uploads keep extension, MIME, size, and Pillow checks, and reject extension/format mismatch.
- Dimension caps prevent decompression bombs.
- Preview and download routes block path traversal.
- Live-cache files older than 7 days are deleted on app start. Temp search files are deleted at the end of each scan.
- Audit log remains hash-linked.

## Error handling

- Missing SerpApi key, exhausted credits, or API error: stop the live scan with a plain message. No ImgBB, Zenserp, or simulated-dataset fallback.
- Partial success: if exact search works and visual search fails, show exact results and a warning.
- Candidate download failure: skip that hit and count skipped candidates.
- Corrupt download: skip it.
- Deepfake model failure: mark AI check unavailable; keep search results.
- Bad upload: reject before encryption.
- Decrypt error: abort that scan; vault photo stays intact.
- Missing session: redirect to login.
- Rate-limited login: show a wait message.

## Testing

### Automated

- Search adapter: mock SerpApi; assert 500 KB upload, no ImgBB, both Lens types, URL merge, and hard fail on API error.
- Verifier: identical, resized, mirrored, cropped, recolored, and unrelated pairs.
- Privacy/security: no EXIF on search copies; owner isolation; login rate limit; demo password removed; default bind remains local.
- Scan flow: upload, encrypt, scan, report; temp files deleted on success and failure; deepfake failure still leaves search results; evidence ZIP contains hashes, URLs, and disclaimer.

### Manual

- Scan one of the user's own photos that is already public and confirm real pages appear.
- Scan one photo that is not public and confirm the app does not invent matches.

## Later options, not in this version

- TinEye API for edited-copy detection with direct upload
- Official Yandex Cloud reverse image search with image bytes
- Lenso.ai duplicates/similar API
- Google Cloud Vision, if billing can be enabled
- Scheduled re-scans and alerts
- Hosted private beta
