"""
SecureDigitalWallet — Authenticated FastAPI Web Application (CS426 Assignment 3).

Run locally:
    uvicorn app.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import html
import io
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import (
    COVERAGE_DISCLAIMER,
    DATASET_DIR,
    DEEPFAKE_DISCLAIMER,
    DEFAULT_DEEPFAKE_THRESHOLD,
    GCV_API_KEY,
    IMGBB_API_KEY,
    METADATA_DISCLAIMER,
    NCCIA_SIMULATION_DISCLAIMER,
    PHASH_SIMILARITY_THRESHOLD,
    RESULTS_DIR,
    SERPAPI_KEY,
    SESSION_SECRET,
    SOURCE_CATEGORIES,
    TAENET_PANELS_DIR,
    TOP_RESULTS_DISPLAY_LIMIT,
    WEB_SIGHTINGS_DIR,
    ZENSERP_KEY,
)
from core.login_limit import clear_failures, record_failure, too_many_failures
from core.cuda_deepfake import DeepfakeDetector, get_cuda_device_info
from core.source_providers import classify_source_category
from core.taenet_explainer import get_taenet_explainer, get_taenet_status
from core.database import (
    append_audit_log,
    complete_scan_job,
    create_scan_job,
    create_user,
    demo_tamper_detection,
    find_vault_matches_for_sighting,
    get_scan_job,
    get_scan_match,
    get_vault_image,
    init_db,
    insert_scan_match,
    insert_vault_image,
    insert_web_sighting,
    list_audit_logs,
    list_nccia_reports,
    list_scan_jobs,
    list_scan_matches,
    list_vault_images,
    list_web_sightings,
    record_nccia_report,
    soft_delete_vault_image,
    verify_audit_chain,
    verify_user_credentials,
)
from core.hashing import compute_dhash_64, compute_phash_64, compute_sha256_bytes
from core.metadata import build_evidence_package, extract_exif_metadata
from core.mpi_search import resolve_sources_for_mode, run_single_process_search
from core.uploader_intel import build_scammer_report
from core.storage import (
    VaultValidationError,
    delete_encrypted_image,
    load_decrypted_image_bytes,
    purge_stale_live_cache,
    save_encrypted_image,
    validate_uploaded_image,
)

init_db()
purge_stale_live_cache()

app = FastAPI(title="SecureDigitalWallet — CS426 Assignment 3")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^(chrome-extension|moz-extension)://.*",
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
APP_DIR = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))

# Lazy-loaded GPU deepfake detector instance so startup is instantaneous
_DETECTOR_CACHE: Optional[DeepfakeDetector] = None
EMPTY_CONFIRMED_COPY = "No verified copies found on the indexed public web."


def get_detector() -> DeepfakeDetector:
    global _DETECTOR_CACHE
    if _DETECTOR_CACHE is None:
        _DETECTOR_CACHE = DeepfakeDetector(mode="gpu")
    return _DETECTOR_CACHE


# --- Signed Session Cookie Helpers ---

def _sign_session(username: str) -> str:
    sig = hmac.new(SESSION_SECRET.encode("utf-8"), username.encode("utf-8"), hashlib.sha256).hexdigest()
    token = f"{username}:{sig}"
    return base64.urlsafe_b64encode(token.encode("utf-8")).decode("ascii")


def _verify_session(cookie_val: Optional[str]) -> Optional[str]:
    if not cookie_val:
        return None
    try:
        decoded = base64.urlsafe_b64decode(cookie_val.encode("ascii")).decode("utf-8")
        username, sig = decoded.rsplit(":", 1)
        expected = hmac.new(SESSION_SECRET.encode("utf-8"), username.encode("utf-8"), hashlib.sha256).hexdigest()
        if hmac.compare_digest(sig, expected):
            return username
    except Exception:
        return None
    return None


def _current_user(request: Request) -> Optional[str]:
    return _verify_session(request.cookies.get("sdw_session"))


def _require_user(request: Request) -> str:
    user = _current_user(request)
    if not user:
        raise HTTPException(status_code=303, headers={"Location": "/login"})
    return user


# --- Auth & Utility Routes ---

FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="8" fill="#0F766E"/>'
    '<path d="M16 5L7 9v6.5c0 5.8 3.8 11.1 9 12.5 5.2-1.4 9-6.7 9-12.5V9l-9-4zm0 6a3 3 0 013 3c0 1.3-.8 2.4-2 2.8V21h-2v-4.2c-1.2-.4-2-1.5-2-2.8a3 3 0 013-3z" fill="#FFFFFF"/>'
    '</svg>'
)


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(
        content=FAVICON_SVG,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request, error: str = "", info: str = ""):
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={"error": error, "info": info},
    )


@app.post("/login")
def login_submit(username: str = Form(...), password: str = Form(...)):
    if too_many_failures(username):
        return RedirectResponse(url="/login?error=Too+many+failed+attempts.+Wait+15+minutes.", status_code=303)
    user = verify_user_credentials(username, password)
    if not user:
        record_failure(username)
        return RedirectResponse(url="/login?error=Invalid+credentials", status_code=303)
    clear_failures(username)
    append_audit_log(user["username"], "USER_LOGIN", {"role": user["role"]})
    resp = RedirectResponse(url="/", status_code=303)
    resp.set_cookie("sdw_session", _sign_session(user["username"]), httponly=True, samesite="lax")
    return resp


@app.post("/register")
def register_submit(username: str = Form(...), password: str = Form(...)):
    if len(username.strip()) < 3 or len(password) < 6:
        return RedirectResponse(
            url="/login?error=Username+must+be+3%2B+chars+and+password+6%2B+chars",
            status_code=303,
        )
    ok = create_user(username.strip(), password)
    if not ok:
        return RedirectResponse(url="/login?error=Username+already+exists", status_code=303)
    return RedirectResponse(url="/login?info=Account+created.+Please+sign+in.", status_code=303)


@app.post("/logout")
def logout(request: Request):
    user = _current_user(request)
    if user:
        append_audit_log(user, "USER_LOGOUT", {})
    resp = RedirectResponse(url="/login?info=Signed+out", status_code=303)
    resp.delete_cookie("sdw_session")
    return resp


# --- Vault Dashboard ---

def _load_benchmark_summaries() -> Dict[str, Any]:
    """Load real measured MPI and CUDA benchmark CSVs for the frontend."""
    mpi_rows: List[Dict[str, Any]] = []
    mpi_csv = RESULTS_DIR / "mpi_benchmark.csv"
    if mpi_csv.is_file():
        with mpi_csv.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                try:
                    mpi_rows.append({
                        "ranks": int(r["mpi_ranks"]),
                        "wall_s": round(float(r["median_wall_time_s"]), 4),
                        "compute_s": round(float(r["median_max_compute_s"]), 4),
                        "comm_s": round(float(r["median_comm_overhead_s"]), 4),
                        "speedup": round(float(r["speedup"]), 2),
                        "efficiency": round(float(r["efficiency_pct"]), 1),
                        "candidates": int(r["total_candidates"]),
                        "per_rank": r["candidates_per_rank"],
                    })
                except Exception:
                    continue
    max_wall = max((r["wall_s"] for r in mpi_rows), default=1.0) or 1.0
    for r in mpi_rows:
        r["bar_pct"] = round(max(12.0, (r["wall_s"] / max_wall) * 100.0), 1)

    cuda_rows: List[Dict[str, Any]] = []
    cuda_csv = RESULTS_DIR / "cuda_benchmark.csv"
    if cuda_csv.is_file():
        with cuda_csv.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                try:
                    cuda_rows.append({
                        "image": r["image"],
                        "cpu_ms": round(float(r["cpu_total_ms"]), 1),
                        "gpu_pre_ms": round(float(r["gpu_preprocess_ms"]), 2),
                        "gpu_inf_ms": round(float(r["gpu_inference_ms"]), 2),
                        "gpu_total_ms": round(float(r["gpu_total_ms"]), 2),
                        "speedup": round(float(r["speedup_x"]), 2),
                    })
                except Exception:
                    continue
    cuda_summary = None
    if cuda_rows:
        avg_cpu = sum(r["cpu_ms"] for r in cuda_rows) / len(cuda_rows)
        avg_gpu = sum(r["gpu_total_ms"] for r in cuda_rows) / len(cuda_rows)
        avg_sp = sum(r["speedup"] for r in cuda_rows) / len(cuda_rows)
        peak_sp = max(r["speedup"] for r in cuda_rows)
        cuda_summary = {
            "count": len(cuda_rows),
            "avg_cpu_ms": round(avg_cpu, 1),
            "avg_gpu_ms": round(avg_gpu, 1),
            "avg_speedup": round(avg_sp, 2),
            "peak_speedup": round(peak_sp, 2),
            "gpu_bar_pct": round(max(5.0, (avg_gpu / avg_cpu) * 100.0), 1) if avg_cpu else 10.0,
        }

    return {
        "mpi_rows": mpi_rows,
        "cuda_rows": cuda_rows,
        "cuda_summary": cuda_summary,
        "has_mpi_plot": (RESULTS_DIR / "mpi_scaling.png").is_file(),
        "has_cuda_plot": (RESULTS_DIR / "cuda_speedup.png").is_file(),
    }


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request, msg: str = "", error: str = ""):
    user = _current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    images = list_vault_images(user)
    scans = list_scan_jobs(user)
    cuda_info = get_cuda_device_info()
    audit_status = verify_audit_chain()
    bench = _load_benchmark_summaries()
    if SERPAPI_KEY:
        reverse_api_mode = "SerpApi Google Lens (Image API)"
    else:
        reverse_api_mode = "SerpApi key missing"
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "user": user,
            "images": images,
            "scans": scans,
            "source_categories": SOURCE_CATEGORIES,
            "cuda_info": cuda_info,
            "taenet_status": get_taenet_status(),
            "reverse_api_mode": reverse_api_mode,
            "sightings_count": len(list_web_sightings(limit=500)),
            "audit_status": audit_status,
            "mpi_rows": bench["mpi_rows"],
            "cuda_summary": bench["cuda_summary"],
            "default_threshold": DEFAULT_DEEPFAKE_THRESHOLD,
            "phash_threshold": PHASH_SIMILARITY_THRESHOLD,
            "coverage_disclaimer": COVERAGE_DISCLAIMER,
            "msg": msg,
            "error": error,
        },
    )


@app.get("/benchmarks", response_class=HTMLResponse)
def benchmarks_page(request: Request):
    user = _current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    bench = _load_benchmark_summaries()
    return templates.TemplateResponse(
        request=request,
        name="benchmarks.html",
        context={
            "user": user,
            "mpi_rows": bench["mpi_rows"],
            "cuda_rows": bench["cuda_rows"],
            "cuda_summary": bench["cuda_summary"],
            "has_mpi_plot": bench["has_mpi_plot"],
            "has_cuda_plot": bench["has_cuda_plot"],
        },
    )


@app.get("/benchmark-plots/{filename}")
def get_benchmark_plot(request: Request, filename: str):
    _require_user(request)
    allowed = {"mpi_scaling.png", "cuda_speedup.png"}
    safe_name = Path(filename).name
    if safe_name != filename or safe_name not in allowed:
        raise HTTPException(status_code=400, detail="Invalid plot filename")
    plot_path = (RESULTS_DIR / safe_name).resolve()
    if not plot_path.is_file():
        raise HTTPException(status_code=404, detail="Plot not found")
    return FileResponse(path=str(plot_path), media_type="image/png")


@app.post("/upload")
async def upload_image(request: Request, file: UploadFile = File(...)):
    user = _require_user(request)
    raw_bytes = await file.read()
    try:
        mime, size, (w, h) = validate_uploaded_image(
            file.filename or "upload.jpg", file.content_type or "", raw_bytes
        )
    except VaultValidationError as exc:
        return RedirectResponse(url=f"/?error={str(exc).replace(' ', '+')}", status_code=303)

    sha256_hex = compute_sha256_bytes(raw_bytes)
    with tempfile.NamedTemporaryFile(suffix=Path(file.filename or ".jpg").suffix, delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)
    try:
        phash_hex = compute_phash_64(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    import uuid
    img_id = f"IMG-{uuid.uuid4().hex[:12].upper()}"
    enc_path = save_encrypted_image(img_id, raw_bytes)
    insert_vault_image(
        owner=user,
        original_filename=file.filename or "image.jpg",
        encrypted_path=str(enc_path),
        mime_type=mime,
        file_size=size,
        width=w,
        height=h,
        sha256=sha256_hex,
        phash=phash_hex,
        image_id=img_id,
    )
    return RedirectResponse(url=f"/?msg=Uploaded+and+encrypted+{img_id}", status_code=303)


@app.post("/upload-and-scan")
async def upload_and_scan(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Form("simple"),
    sources: List[str] = Form(default=[]),
    simulate_unavailable: str = Form(default=""),
    mpi_ranks: int = Form(default=2),
    deepfake_threshold: float = Form(default=DEFAULT_DEEPFAKE_THRESHOLD),
):
    """One-step flow: validate, Fernet-encrypt, index, and scan a newly dropped photo immediately."""
    user = _require_user(request)
    raw_bytes = await file.read()
    try:
        mime, size, (w, h) = validate_uploaded_image(
            file.filename or "upload.jpg", file.content_type or "", raw_bytes
        )
    except VaultValidationError as exc:
        return RedirectResponse(url=f"/?error={str(exc).replace(' ', '+')}", status_code=303)

    sha256_hex = compute_sha256_bytes(raw_bytes)
    with tempfile.NamedTemporaryFile(suffix=Path(file.filename or ".jpg").suffix, delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)
    try:
        phash_hex = compute_phash_64(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    import uuid
    img_id = f"IMG-{uuid.uuid4().hex[:12].upper()}"
    enc_path = save_encrypted_image(img_id, raw_bytes)
    insert_vault_image(
        owner=user,
        original_filename=file.filename or "image.jpg",
        encrypted_path=str(enc_path),
        mime_type=mime,
        file_size=size,
        width=w,
        height=h,
        sha256=sha256_hex,
        phash=phash_hex,
        image_id=img_id,
    )
    return start_scan(
        request=request,
        image_id=img_id,
        mode=mode,
        sources=sources,
        simulate_unavailable=simulate_unavailable,
        live_query="",
        mpi_ranks=mpi_ranks,
        deepfake_threshold=deepfake_threshold,
    )


@app.get("/images/{image_id}/preview")
def vault_image_preview(request: Request, image_id: str):
    """Serve decrypted owner-only thumbnail for the visual gallery picker."""
    from PIL import Image

    user = _require_user(request)
    vault_img = get_vault_image(image_id)
    if not vault_img or vault_img["owner"] != user:
        raise HTTPException(status_code=404, detail="Image not found")
    raw_bytes = load_decrypted_image_bytes(vault_img["encrypted_path"])
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((280, 280))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=84)
    return Response(
        content=buf.getvalue(),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=300"},
    )


@app.get("/matches/{match_id}/preview")
def match_image_preview(request: Request, match_id: str):
    """Serve owner-verified thumbnail for a matched candidate image."""
    from PIL import Image

    user = _require_user(request)
    match = get_scan_match(match_id)
    if not match:
        raise HTTPException(status_code=404, detail="Match not found")
    scan_job = get_scan_job(match["scan_id"])
    if not scan_job or scan_job["owner"] != user:
        raise HTTPException(status_code=404, detail="Not authorized")
    cpath = Path(match["candidate_path"])
    if not cpath.is_file():
        raise HTTPException(status_code=404, detail="Candidate image missing")
    with Image.open(cpath) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((320, 320))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=84)
    return Response(
        content=buf.getvalue(),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=300"},
    )


@app.post("/images/{image_id}/delete")
def delete_image(request: Request, image_id: str):
    user = _require_user(request)
    img = get_vault_image(image_id)
    if img and img["owner"] == user:
        delete_encrypted_image(img["encrypted_path"])
        soft_delete_vault_image(image_id, user)
        return RedirectResponse(url=f"/?msg=Deleted+{image_id}+from+encrypted+vault", status_code=303)
    return RedirectResponse(url="/?error=Image+not+found", status_code=303)


@app.post("/images/{image_id}/deepfake-check")
def direct_deepfake_check(request: Request, image_id: str):
    """Run pretrained ViT deepfake detection directly on a single vaulted image."""
    user = _require_user(request)
    vault_img = get_vault_image(image_id)
    if not vault_img or vault_img["owner"] != user:
        raise HTTPException(status_code=404, detail="Image not found")

    raw_bytes = load_decrypted_image_bytes(vault_img["encrypted_path"])
    suffix = Path(vault_img["original_filename"]).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        res = get_detector().analyze_image(tmp_path, threshold=DEFAULT_DEEPFAKE_THRESHOLD)
    finally:
        tmp_path.unlink(missing_ok=True)

    append_audit_log(
        user,
        "DIRECT_DEEPFAKE_CHECK",
        {
            "image_id": image_id,
            "deepfake_score": res.get("deepfake_score"),
            "deepfake_label": res.get("deepfake_label"),
            "model_name": res.get("model_name"),
        },
    )
    return {
        "image_id": image_id,
        "filename": vault_img["original_filename"],
        "deepfake_score": res.get("deepfake_score"),
        "deepfake_label": res.get("deepfake_label"),
        "is_uncertain": bool(res.get("is_uncertain", False)),
        "model_name": res.get("model_name"),
        "cuda_device_name": res.get("cuda_device_name"),
        "using_pretrained_weights": bool(res.get("using_pretrained_weights", False)),
    }


# --- Distributed MPI Search + CUDA Deepfake Scan Execution ---

def _execute_mpi_or_fallback(
    query_path: Path,
    mode: str,
    sources: List[str],
    unavailable: List[str],
    mpi_ranks: int,
    live_query: str = "",
) -> Dict[str, Any]:
    mpiexec = shutil.which("mpiexec")
    if mpiexec:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as out_f:
            out_path = Path(out_f.name)
        cmd = [mpiexec]
        if platform.system().lower() == "linux":
            cmd += ["--allow-run-as-root", "--oversubscribe"]
        cmd += [
            "-n",
            str(mpi_ranks),
            sys.executable,
            str(PROJECT_ROOT / "core" / "mpi_search.py"),
            "--query",
            str(query_path),
            "--mode",
            mode,
            "--dataset",
            str(DATASET_DIR),
            "--out",
            str(out_path),
        ]
        if mode == "custom" and sources:
            cmd += ["--sources"] + sources
        if unavailable:
            cmd += ["--simulate-unavailable"] + unavailable
        if live_query.strip():
            cmd += ["--live-query", live_query.strip()]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if proc.returncode == 0 and out_path.exists():
                data = json.loads(out_path.read_text(encoding="utf-8"))
                out_path.unlink(missing_ok=True)
                return data
        except Exception:
            pass
        out_path.unlink(missing_ok=True)

    return run_single_process_search(
        query_path=query_path,
        mode=mode,
        sources=sources,
        unavailable_sources=unavailable,
        dataset_dir=DATASET_DIR,
        live_query=live_query,
    )


@app.post("/scan")
def start_scan(
    request: Request,
    image_id: str = Form(...),
    mode: str = Form("simple"),
    sources: List[str] = Form(default=[]),
    simulate_unavailable: str = Form(default=""),
    live_query: str = Form(default=""),
    mpi_ranks: int = Form(default=2),
    deepfake_threshold: float = Form(default=DEFAULT_DEEPFAKE_THRESHOLD),
):
    user = _require_user(request)
    vault_img = get_vault_image(image_id)
    if not vault_img or vault_img["owner"] != user:
        return RedirectResponse(url="/?error=Selected+image+not+found", status_code=303)

    try:
        selected_sources = resolve_sources_for_mode(mode, sources)
    except ValueError:
        return RedirectResponse(
            url="/?error=Custom+Scan+requires+at+least+one+source+category",
            status_code=303,
        )

    unavail_list = [simulate_unavailable] if simulate_unavailable in selected_sources else []
    ranks = max(1, min(4, int(mpi_ranks)))
    threshold = max(1.0, min(99.0, float(deepfake_threshold)))

    scan_id = create_scan_job(
        image_id=image_id,
        owner=user,
        mode=mode,
        selected_sources=selected_sources,
        unavailable_sources=unavail_list,
        mpi_ranks=ranks,
        deepfake_threshold=threshold,
    )

    # Decrypt query image temporarily for search. Always delete the temp file.
    raw_bytes = load_decrypted_image_bytes(vault_img["encrypted_path"])
    suffix = Path(vault_img["original_filename"]).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_query_path = Path(tmp.name)

    try:
        mpi_res = _execute_mpi_or_fallback(
            query_path=tmp_query_path,
            mode=mode,
            sources=selected_sources,
            unavailable=unavail_list,
            mpi_ranks=ranks,
            live_query=live_query,
        )
        live_errors = list((mpi_res.get("discovery_meta") or {}).get("live_errors") or [])
        if live_errors and not mpi_res.get("matches") and not mpi_res.get("similar_leads"):
            return RedirectResponse(
                url="/?error=" + str(live_errors[0]).replace(" ", "+"),
                status_code=303,
            )
        raw_matches = list(mpi_res.get("matches", []))
        similar_leads = list(mpi_res.get("similar_leads", []))

        detector = get_detector()
        taenet = get_taenet_explainer()

        def _persist_row(idx: int, m: Dict[str, Any], *, similar_lead: bool) -> None:
            if similar_lead:
                df_res = {
                    "deepfake_score": None,
                    "deepfake_label": "SIMILAR_LEAD_UNCONFIRMED",
                    "is_uncertain": False,
                    "model_name": None,
                    "cuda_device_name": None,
                }
                taenet_res = None
            else:
                df_res = detector.analyze_image(m["candidate_path"], threshold=threshold)
                taenet_res = None
                if df_res.get("is_uncertain") or df_res.get("deepfake_label") == "LIKELY_DEEPFAKE":
                    panel_out = TAENET_PANELS_DIR / f"{scan_id}_{m['dataset_id']}_taenet.png"
                    taenet_res = taenet.explain_image(
                        m["candidate_path"],
                        save_panel_path=panel_out,
                        title=f"{scan_id} | {m['dataset_id']}",
                    )
            meta_res = extract_exif_metadata(
                m["candidate_path"],
                source_url=m["source_url"],
                public_post_ref=m.get("public_post_ref", ""),
                authorized_evidence_mode=False,
            )
            uploader_rep = build_scammer_report(
                source_url=m["source_url"],
                source_category=m["source_category"],
                public_post_ref=m.get("public_post_ref", ""),
                provenance=m.get("provenance", "authorized_dataset"),
                exif=meta_res["exif"],
                metadata_flags=meta_res["metadata_flags"],
                collected_at_utc=meta_res["collected_at_utc"],
                probe_network=(not similar_lead and idx < TOP_RESULTS_DISPLAY_LIMIT),
            )
            insert_scan_match(
                {
                    "scan_id": scan_id,
                    "source_category": m["source_category"],
                    "source_url": m["source_url"],
                    "dataset_id": m["dataset_id"],
                    "candidate_path": m["candidate_path"],
                    "cand_sha256": m["cand_sha256"],
                    "cand_phash": m["cand_phash"],
                    "exact_match": m["exact_match"],
                    "phash_similarity": m["phash_similarity"],
                    "match_type": m["match_type"],
                    "deepfake_score": df_res.get("deepfake_score"),
                    "deepfake_label": df_res.get("deepfake_label"),
                    "is_uncertain": df_res.get("is_uncertain", False),
                    "model_name": df_res.get("model_name"),
                    "threshold_used": threshold,
                    "cuda_device": df_res.get("cuda_device_name"),
                    "exif": meta_res["exif"],
                    "metadata_flags": meta_res["metadata_flags"],
                    "evidence_sha256": meta_res["evidence_sha256"],
                    "taenet": taenet_res,
                    "provenance": m.get("provenance", "authorized_dataset"),
                    "dhash_similarity": m.get("dhash_similarity"),
                    "color_similarity": m.get("color_similarity"),
                    "verified": False if similar_lead else m.get("verified", True),
                    "uploader_report": uploader_rep,
                    "collected_at_utc": meta_res["collected_at_utc"],
                }
            )

        for idx, m in enumerate(raw_matches):
            _persist_row(idx, m, similar_lead=False)
        for idx, m in enumerate(similar_leads):
            _persist_row(idx, m, similar_lead=True)

        status = "completed_with_matches" if raw_matches else "completed_no_matches"
        complete_scan_job(
            scan_id=scan_id,
            owner=user,
            status=status,
            mpi_executed=bool(mpi_res.get("mpi_executed")),
            mpi_wall_time=float(mpi_res.get("wall_time_s", 0.0)),
            summary={
                "total_candidates_scanned": mpi_res.get("total_candidates_scanned", 0),
                "matches_found": len(raw_matches),
                "similar_leads_found": len(similar_leads),
                "filtered_collisions": mpi_res.get("filtered_collisions", 0),
                "discovery_meta": mpi_res.get("discovery_meta", {}),
                "active_sources": mpi_res.get("active_sources", []),
                "unavailable_sources": mpi_res.get("unavailable_sources", []),
                "rank_telemetry": mpi_res.get("rank_telemetry", []),
                "comm_and_overhead_s": mpi_res.get("comm_and_overhead_s", 0.0),
            },
        )
        return RedirectResponse(url=f"/scans/{scan_id}", status_code=303)
    finally:
        tmp_query_path.unlink(missing_ok=True)


@app.get("/scans/{scan_id}", response_class=HTMLResponse)
def scan_detail(
    request: Request,
    scan_id: str,
    authorized_gps: int = 0,
    msg: str = "",
    error: str = "",
):
    user = _current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    scan_job = get_scan_job(scan_id)
    if not scan_job or scan_job["owner"] != user:
        return RedirectResponse(url="/?error=Scan+not+found", status_code=303)
    vault_img = get_vault_image(scan_job["image_id"])
    all_rows = list_scan_matches(scan_id)
    matches = [m for m in all_rows if m.get("verified")]
    similar_leads = [m for m in all_rows if not m.get("verified")]

    # Re-evaluate GPS visibility & backfill uploader_report for legacy scans
    for m in matches + similar_leads:
        if authorized_gps == 1 and m.get("exif", {}).get("gps_present"):
            refreshed = extract_exif_metadata(
                m["candidate_path"],
                source_url=m["source_url"],
                authorized_evidence_mode=True,
            )
            m["exif"] = refreshed["exif"]
        if not m.get("uploader_report") or authorized_gps == 1:
            m["uploader_report"] = build_scammer_report(
                source_url=m["source_url"],
                source_category=m["source_category"],
                public_post_ref="",
                provenance=m.get("provenance", "authorized_dataset"),
                exif=m.get("exif", {}),
                metadata_flags=m.get("metadata_flags", []),
                collected_at_utc=m.get("collected_at_utc", ""),
                probe_network=False,
            )

    # Sort matches so exact and highest perceptual similarity appear first
    live_provs = {"live_serpapi", "live_gcv_vision", "live_zenserp", "browser_capture", "live_open_api"}
    matches.sort(
        key=lambda m: (
            int((m.get("provenance") or "") in live_provs),
            int(bool(m.get("exact_match"))),
            float(m.get("phash_similarity") or 0.0),
            float(m.get("deepfake_score") or 0.0),
        ),
        reverse=True,
    )
    top_matches = matches[:TOP_RESULTS_DISPLAY_LIMIT]
    extra_matches = matches[TOP_RESULTS_DISPLAY_LIMIT:]

    match_stats = {
        "total": len(matches),
        "exact": sum(1 for m in matches if m.get("exact_match")),
        "high_conf": sum(
            1 for m in matches if m.get("exact_match") or float(m.get("phash_similarity") or 0.0) >= 80.0
        ),
        "borderline": sum(
            1 for m in matches if not m.get("exact_match") and float(m.get("phash_similarity") or 0.0) < 80.0
        ),
        "flagged_deepfake": sum(
            1 for m in matches if m.get("deepfake_label") == "LIKELY_DEEPFAKE" or m.get("is_uncertain")
        ),
    }

    ai_count = sum(1 for m in matches if m.get("deepfake_label") == "LIKELY_DEEPFAKE")
    uncertain_count = sum(1 for m in matches if m.get("is_uncertain"))
    max_df = max((float(m.get("deepfake_score") or 0.0) for m in matches), default=0.0)
    if not matches:
        plain_summary = {
            "tone": "ok",
            "headline": EMPTY_CONFIRMED_COPY,
            "detail": "Search covered indexed public pages only. Private accounts, DMs, and unindexed apps are not visible.",
        }
    elif ai_count > 0:
        plain_summary = {
            "tone": "err",
            "headline": f"Action recommended — {len(matches)} website(s) found, {ai_count} look AI-edited",
            "detail": f"Highest manipulation score is {max_df:.0f}%. Review the source links below and print the Source Report if needed.",
        }
    elif uncertain_count > 0:
        plain_summary = {
            "tone": "warn",
            "headline": f"Manual review — {len(matches)} website(s) found, {uncertain_count} uncertain",
            "detail": "Some scores fell in the borderline 40–60% range. Compare the matched photos below visually.",
        }
    else:
        plain_summary = {
            "tone": "ok",
            "headline": f"{len(matches)} matching website(s) found — no strong signs of AI editing",
            "detail": "The matched images look authentic. Review the website links and upload dates below.",
        }

    nccia_reports = list_nccia_reports(scan_id)
    return templates.TemplateResponse(
        request=request,
        name="scan_detail.html",
        context={
            "user": user,
            "scan": scan_job,
            "vault_img": vault_img,
            "matches": matches,
            "confirmed_matches": matches,
            "similar_leads": similar_leads,
            "top_matches": top_matches,
            "extra_matches": extra_matches,
            "match_stats": match_stats,
            "plain_summary": plain_summary,
            "empty_confirmed_copy": EMPTY_CONFIRMED_COPY,
            "source_categories": SOURCE_CATEGORIES,
            "authorized_gps": authorized_gps == 1,
            "nccia_reports": nccia_reports,
            "deepfake_disclaimer": DEEPFAKE_DISCLAIMER,
            "metadata_disclaimer": METADATA_DISCLAIMER,
            "coverage_disclaimer": COVERAGE_DISCLAIMER,
            "nccia_disclaimer": NCCIA_SIMULATION_DISCLAIMER,
            "msg": msg,
            "error": error,
        },
    )


@app.get("/scans/{scan_id}/scammer-report.html", response_class=HTMLResponse)
def printable_scammer_report(request: Request, scan_id: str, authorized_gps: int = 0):
    """Printable standalone Scammer / Uploader Report for the top matched results."""
    user = _require_user(request)
    scan_job = get_scan_job(scan_id)
    if not scan_job or scan_job["owner"] != user:
        raise HTTPException(status_code=404, detail="Scan not found")
    vault_img = get_vault_image(scan_job["image_id"])
    matches = [m for m in list_scan_matches(scan_id) if m.get("verified")]
    live_provs = {"live_serpapi", "live_gcv_vision", "live_zenserp", "browser_capture", "live_open_api"}
    matches.sort(
        key=lambda m: (
            int((m.get("provenance") or "") in live_provs),
            int(bool(m.get("exact_match"))),
            float(m.get("phash_similarity") or 0.0),
            float(m.get("deepfake_score") or 0.0),
        ),
        reverse=True,
    )
    cards = []
    for idx, m in enumerate(matches[:TOP_RESULTS_DISPLAY_LIMIT], start=1):
        exif_d = m.get("exif", {})
        if authorized_gps == 1 and exif_d.get("gps_present"):
            exif_d = extract_exif_metadata(
                m["candidate_path"], source_url=m["source_url"], authorized_evidence_mode=True
            )["exif"]
        rep = m.get("uploader_report") or build_scammer_report(
            source_url=m["source_url"],
            source_category=m["source_category"],
            provenance=m.get("provenance", "authorized_dataset"),
            exif=exif_d,
            metadata_flags=m.get("metadata_flags", []),
            collected_at_utc=m.get("collected_at_utc", ""),
            probe_network=False,
        )
        cards.append(
            f"<div class='card'>"
            f"<h3>Result #{idx} &mdash; {html.escape(str(rep['website_domain']))} ({html.escape(str(m['source_category']))})</h3>"
            f"<p><strong>Match Similarity:</strong> {m['phash_similarity']}% ({html.escape(str(m['match_type']))}) &nbsp;|&nbsp; "
            f"<strong>Deepfake Likelihood:</strong> {m.get('deepfake_score')}% ({html.escape(str(m.get('deepfake_label')))})</p>"
            f"<table>"
            f"<tr><th>Page / Image URL</th><td><code>{html.escape(str(rep['page_url']))}</code></td></tr>"
            f"<tr><th>Uploader / Handle</th><td>{html.escape(str(rep['uploader_identity']))}</td></tr>"
            f"<tr><th>Upload / Seen Date</th><td>{html.escape(str(rep['upload_timestamp']))} ({html.escape(str(rep['timestamp_basis']))})</td></tr>"
            f"<tr><th>Camera / Software</th><td>{html.escape(str(rep['camera_device']))} &bull; {html.escape(str(rep['editing_software']))}</td></tr>"
            f"<tr><th>GPS Status</th><td>{html.escape(str(rep['gps_status']))}</td></tr>"
            f"<tr><th>Evidence SHA-256</th><td><code>{html.escape(str(m.get('evidence_sha256')))}</code></td></tr>"
            f"</table></div>"
        )
    body = "".join(cards) or "<p>No qualifying matches found for this scan.</p>"
    qname = html.escape(vault_img["original_filename"]) if vault_img else html.escape(scan_job["image_id"])
    doc_html = f"""<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>
<title>Scammer / Uploader Report &mdash; {html.escape(scan_id)}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; max-width: 860px; margin: 32px auto; color: #13222B; line-height: 1.5; padding: 0 16px; }}
  h1 {{ margin-bottom: 4px; }}
  .sub {{ color: #60727D; font-size: 13.5px; margin-bottom: 20px; }}
  .note {{ background: #FEF5E7; border-left: 3px solid #B45309; padding: 10px 14px; font-size: 12.5px; margin-bottom: 20px; }}
  .card {{ border: 1px solid #D7E1E0; border-radius: 8px; padding: 16px 18px; margin-bottom: 16px; }}
  .card h3 {{ margin: 0 0 8px; color: #0F766E; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
  th, td {{ border-top: 1px solid #E5ECEB; padding: 7px 8px; text-align: left; vertical-align: top; }}
  th {{ width: 175px; color: #60727D; font-weight: 600; }}
  code {{ font-size: 12px; word-break: break-all; }}
  @media print {{ .no-print {{ display: none; }} }}
</style></head><body>
<div class='no-print' style='margin-bottom:14px;'><button onclick='window.print()'>Print / Save PDF</button></div>
<h1>Scammer / Uploader Forensic Report</h1>
<div class='sub'>Scan <code>{html.escape(scan_id)}</code> &bull; Reference Photo: <strong>{qname}</strong> &bull; Mode: {html.escape(str(scan_job['mode']).upper())}</div>
<div class='note'><strong>Forensic Notice:</strong> {html.escape(METADATA_DISCLAIMER)} {html.escape(DEEPFAKE_DISCLAIMER)}</div>
{body}
</body></html>"""
    return HTMLResponse(content=doc_html)


@app.get("/scans/{scan_id}/evidence.zip")
def download_evidence(request: Request, scan_id: str, authorized_gps: int = 0):
    user = _require_user(request)
    scan_job = get_scan_job(scan_id)
    if not scan_job or scan_job["owner"] != user:
        raise HTTPException(status_code=404, detail="Scan not found")
    vault_img = get_vault_image(scan_job["image_id"])
    matches = [m for m in list_scan_matches(scan_id) if m.get("verified")]
    audit_records = list_audit_logs(limit=200)
    audit_verification = verify_audit_chain()

    zip_path = build_evidence_package(
        scan_job=scan_job,
        vault_image=vault_img,  # type: ignore
        matches=matches,
        audit_records=audit_records,
        audit_verification=audit_verification,
        include_gps_authorized=(authorized_gps == 1),
    )
    append_audit_log(
        user,
        "EVIDENCE_PACKAGE_EXPORTED",
        {"scan_id": scan_id, "package": zip_path.name, "authorized_gps": authorized_gps == 1},
    )
    return FileResponse(path=str(zip_path), filename=zip_path.name, media_type="application/zip")


@app.post("/scans/{scan_id}/report-nccia")
def report_nccia(
    request: Request,
    scan_id: str,
    consent_confirmed: Optional[str] = Form(default=None),
    analyst_notes: str = Form(default=""),
):
    user = _require_user(request)
    scan_job = get_scan_job(scan_id)
    if not scan_job or scan_job["owner"] != user:
        return RedirectResponse(url="/?error=Scan+not+found", status_code=303)
    if consent_confirmed != "yes":
        return RedirectResponse(
            url=f"/scans/{scan_id}?error=Explicit+review+and+consent+checkbox+is+required+before+simulated+NCCIA+handoff",
            status_code=303,
        )

    vault_img = get_vault_image(scan_job["image_id"])
    matches = [m for m in list_scan_matches(scan_id) if m.get("verified")]
    zip_path = build_evidence_package(
        scan_job=scan_job,
        vault_image=vault_img,  # type: ignore
        matches=matches,
        audit_records=list_audit_logs(limit=200),
        audit_verification=verify_audit_chain(),
        include_gps_authorized=False,
    )
    rec = record_nccia_report(
        scan_id=scan_id,
        actor=user,
        consent_confirmed=True,
        package_path=str(zip_path),
        payload={
            "agency": "National Cyber Crime Investigation Agency (NCCIA) — SIMULATED CHANNEL",
            "mode": "SIMULATED_ONLY",
            "scan_id": scan_id,
            "matches_count": len(matches),
            "unavailable_sources": scan_job.get("unavailable_sources", []),
            "analyst_notes": analyst_notes.strip(),
            "disclaimer": NCCIA_SIMULATION_DISCLAIMER,
        },
    )
    return RedirectResponse(
        url=f"/scans/{scan_id}?msg=Simulated+NCCIA+report+recorded:+{rec['report_id']}",
        status_code=303,
    )


# --- Hash-Linked Audit Log & Tamper-Detection Demo ---

@app.get("/audit", response_class=HTMLResponse)
def audit_page(request: Request, run_demo: int = 0):
    user = _current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    logs = list_audit_logs(limit=150)
    verification = verify_audit_chain()
    tamper_demo = demo_tamper_detection() if run_demo == 1 else None
    return templates.TemplateResponse(
        request=request,
        name="audit.html",
        context={
            "user": user,
            "logs": logs,
            "verification": verification,
            "tamper_demo": tamper_demo,
        },
    )


# --- Stage-2 TAENet Panels & Browser Extension Intake API ---

@app.get("/taenet-panels/{filename}")
def get_taenet_panel(request: Request, filename: str):
    _require_user(request)
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid panel filename")
    panel_path = (TAENET_PANELS_DIR / safe_name).resolve()
    if panel_path.parent != TAENET_PANELS_DIR.resolve() or not panel_path.is_file():
        raise HTTPException(status_code=404, detail="Panel not found")
    return FileResponse(path=str(panel_path), media_type="image/png")


@app.post("/api/analyze")
async def api_analyze_extension(request: Request):
    """Authenticated intake endpoint for the TAENet/SecureDigitalWallet browser extension."""
    user = _current_user(request)
    if not user:
        return JSONResponse(
            status_code=401,
            content={"error": "Sign in at http://127.0.0.1:8000/login before inspecting images."},
        )

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid JSON body."})

    image_b64 = str(payload.get("image_b64") or "").strip()
    filename = Path(str(payload.get("filename") or "browser_specimen.png")).name
    image_url = str(payload.get("image_url") or "")[:500]
    page_url = str(payload.get("page_url") or image_url or "browser://capture")[:500]
    source = str(payload.get("source") or "Browser Extension")[:64]
    if not image_b64:
        return JSONResponse(status_code=400, content={"error": "Missing image_b64 field."})

    try:
        raw_bytes = base64.b64decode(image_b64, validate=False)
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid base64 image payload."})

    import io
    from PIL import Image, UnidentifiedImageError

    if len(raw_bytes) > 10 * 1024 * 1024:
        return JSONResponse(status_code=400, content={"error": "Image exceeds 10 MB limit."})

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            decoded_fmt = (img.format or "").upper()
            if decoded_fmt not in {"JPEG", "PNG", "WEBP"}:
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="PNG")
                raw_bytes = buf.getvalue()
                decoded_fmt = "PNG"
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return JSONResponse(status_code=400, content={"error": f"Unsupported or invalid image: {exc}"})

    ext_by_fmt = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
    mime_by_fmt = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
    suffix = ext_by_fmt[decoded_fmt]
    filename = f"{Path(filename).stem or 'browser_specimen'}{suffix}"
    mime_guess = mime_by_fmt[decoded_fmt]

    try:
        validate_uploaded_image(filename, mime_guess, raw_bytes)
    except VaultValidationError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})

    sha256_hex = compute_sha256_bytes(raw_bytes)
    saved_path = WEB_SIGHTINGS_DIR / f"cap_{sha256_hex[:16]}{suffix}"
    saved_path.write_bytes(raw_bytes)

    phash_hex = compute_phash_64(saved_path)
    dhash_hex = compute_dhash_64(saved_path)
    source_cat = classify_source_category(page_url, fallback=classify_source_category(image_url, "surface_web"))

    sighting = insert_web_sighting(
        owner=user,
        source_category=source_cat,
        page_url=page_url,
        image_url=image_url,
        saved_path=str(saved_path),
        filename=filename,
        sha256=sha256_hex,
        phash=phash_hex,
        dhash=dhash_hex,
    )
    vault_matches = find_vault_matches_for_sighting(
        owner=user,
        cand_sha256=sha256_hex,
        cand_phash=phash_hex,
        cand_path=saved_path,
    )

    df_res = get_detector().analyze_image(saved_path, threshold=DEFAULT_DEEPFAKE_THRESHOLD)
    taenet_res = None
    if df_res.get("is_uncertain") or df_res.get("deepfake_label") == "LIKELY_DEEPFAKE":
        panel_name = f"ext_{sha256_hex[:12]}_taenet.png"
        taenet_res = get_taenet_explainer().explain_image(
            saved_path,
            save_panel_path=TAENET_PANELS_DIR / panel_name,
            title=f"Browser Extension | {filename}",
        )

    score_pct = float(df_res.get("deepfake_score") or 0.0)
    if df_res.get("is_uncertain"):
        verdict = "UNCERTAIN"
    elif df_res.get("deepfake_label") == "LIKELY_DEEPFAKE":
        verdict = "FAKE"
    else:
        verdict = "REAL"

    append_audit_log(
        user,
        "BROWSER_EXTENSION_ANALYZE",
        {
            "sighting_id": sighting["sighting_id"],
            "source_category": source_cat,
            "page_url": page_url,
            "filename": filename,
            "source": source,
            "sha256": sha256_hex,
            "verdict": verdict,
            "deepfake_score": score_pct,
            "vault_matches_count": len(vault_matches),
            "taenet_available": bool(taenet_res and taenet_res.get("available")),
        },
    )

    return {
        "status": "ok",
        "entry": {
            "sighting_id": sighting["sighting_id"],
            "source_category": source_cat,
            "provenance": "browser_capture",
            "page_url": page_url,
            "filename": filename,
            "verdict": verdict,
            "p_fake": round(score_pct / 100.0, 4),
            "sha256": sha256_hex,
            "phash": phash_hex,
            "label": df_res.get("deepfake_label"),
            "vault_matches": vault_matches,
            "stage2_taenet": taenet_res,
        },
        "studio_url": "http://127.0.0.1:8000",
        "taenet_status": get_taenet_status(),
    }
