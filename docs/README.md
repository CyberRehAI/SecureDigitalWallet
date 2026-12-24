# SecureDigitalWallet — Local Photo Protection

SecureDigitalWallet is a personal local app. You vault your own photos, search the indexed public web for copies, and review source signals. It is not a public hosted service.

## Local run

Set `SDW_SESSION_SECRET` and `SDW_SERPAPI_KEY` in `.env`, then:

```text
python -m pip install -r requirements.txt
python -m pytest tests -v
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The default bind address is local only.

## What a scan does

1. Upload a photo you own. The original is hashed and Fernet-encrypted in the vault.
2. Simple Scan builds one EXIF-stripped JPEG search copy under 500 KB.
3. Deep Scan also searches a mirrored copy, plus a face crop when a face is found.
4. The search copy is uploaded to the SerpApi Image API. The vault original is never posted to a public image host.
5. Google Lens is queried twice with the returned `image_id`: `exact_matches` and `visual_matches`.
6. Downloaded candidates are verified locally:
   - SHA-256 identical files are confirmed exact copies.
   - PDQ Hamming distance `<= 31` with quality `>= 50`, or pHash similarity `>= 80%`, is a confirmed near-copy.
   - Borderline pHash `60%` to `79.9%` stays confirmed only with dHash `>= 62%` and color cosine `>= 0.70`.
   - Other downloaded hits stay in **Similar leads**. They are not treated as your photo.
7. Confirmed copies get an AI-edit warning score. That score is a review aid, not a legal verdict.

If no confirmed copies are found, the app says:

> No verified copies found on the indexed public web.

That sentence does not mean the photo is nowhere online.

## Coverage limits

- Search covers indexed public pages, including social pages a search engine can already see.
- Private accounts, DMs, closed groups, and in-app-only posts are unreachable.
- Uploader data means public page signals: URL, domain, handle if exposed, timestamps, and EXIF flags.

## Reports

The evidence ZIP and complaint packet stay on this machine. You file reports yourself, including at [complaint.nccia.gov.pk](https://complaint.nccia.gov.pk) or helpline 1799. The app does not submit a complaint.

## Security notes

- `SDW_SESSION_SECRET` is required. The app refuses to start without it.
- Login is rate-limited after repeated failures.
- Previews and evidence downloads are owner-checked.
- Live-cache files older than 7 days are deleted on startup.
- Temporary decrypted scan files are deleted after success or failure.

## CS426 benchmark tools

MPI General/Custom scans, the authorized dataset, CUDA deepfake benchmarks, and the hash-linked audit log remain available as local advanced tools. They are not the live photo-protection search path.
