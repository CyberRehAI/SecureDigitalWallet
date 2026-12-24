"""EXIF forensic metadata extraction, anomaly flagging, GPS restriction, and ZIP evidence packaging."""
from __future__ import annotations

import html
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import ExifTags, Image

from core.config import (
    COVERAGE_DISCLAIMER,
    DEEPFAKE_DISCLAIMER,
    EVIDENCE_DIR,
    METADATA_DISCLAIMER,
    NCCIA_SIMULATION_DISCLAIMER,
)
from core.hashing import compute_sha256_file

try:
    import piexif
    HAS_PIEXIF = True
except ImportError:
    piexif = None  # type: ignore
    HAS_PIEXIF = False

EDITING_SOFTWARE_KEYWORDS = (
    "photoshop",
    "gimp",
    "lightroom",
    "canva",
    "stable diffusion",
    "midjourney",
    "deepfacelab",
    "faceswap",
    "ffmpeg",
    "snapseed",
    "pillow",
    "synthetic",
)


def _rational_to_float(val: Any) -> float:
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        return float(num) / float(den) if den else 0.0
    return float(val)


def _dms_to_decimal(dms: Any, ref: str) -> Optional[float]:
    try:
        deg = _rational_to_float(dms[0])
        minute = _rational_to_float(dms[1])
        sec = _rational_to_float(dms[2])
        dec = deg + (minute / 60.0) + (sec / 3600.0)
        if ref in ("S", "W"):
            dec = -dec
        return round(dec, 6)
    except Exception:
        return None


def extract_exif_metadata(
    image_path: str | Path,
    source_url: str = "",
    public_post_ref: str = "",
    authorized_evidence_mode: bool = False,
) -> Dict[str, Any]:
    """
    Extract EXIF properties (timestamps, camera make/model, editing software, GPS),
    flag missing/inconsistent metadata, enforce GPS redaction unless authorized_evidence_mode=True,
    and attach evidence SHA-256 + forensic disclaimer.
    """
    path = Path(image_path)
    collected_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    evidence_sha256 = compute_sha256_file(path)

    exif_fields: Dict[str, Any] = {
        "make": None,
        "model": None,
        "software": None,
        "datetime_original": None,
        "datetime_modified": None,
        "gps_present": False,
        "gps_coordinates": None,
        "gps_redacted": False,
        "raw_tag_count": 0,
    }
    flags: List[str] = []

    try:
        with Image.open(path) as img:
            exif_obj = img.getexif()
            raw_bytes = img.info.get("exif")
            if exif_obj:
                exif_fields["raw_tag_count"] = len(exif_obj)
                tag_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif_obj.items()}
                exif_fields["make"] = str(tag_map.get("Make")).strip("\x00 ") if tag_map.get("Make") else None
                exif_fields["model"] = str(tag_map.get("Model")).strip("\x00 ") if tag_map.get("Model") else None
                exif_fields["software"] = str(tag_map.get("Software")).strip("\x00 ") if tag_map.get("Software") else None
                exif_fields["datetime_modified"] = str(tag_map.get("DateTime")).strip("\x00 ") if tag_map.get("DateTime") else None
                exif_fields["datetime_original"] = (
                    str(tag_map.get("DateTimeOriginal")).strip("\x00 ")
                    if tag_map.get("DateTimeOriginal")
                    else None
                )
                # Pillow native ExifIFD (0x8769) & GPSIFD (0x8825) support (works even without piexif)
                try:
                    exif_ifd_pil = exif_obj.get_ifd(0x8769)
                    if exif_ifd_pil and 36867 in exif_ifd_pil and not exif_fields["datetime_original"]:
                        exif_fields["datetime_original"] = str(exif_ifd_pil[36867]).strip("\x00 ")
                except Exception:
                    pass
                try:
                    gps_ifd_pil = exif_obj.get_ifd(0x8825)
                    if gps_ifd_pil and 2 in gps_ifd_pil and 4 in gps_ifd_pil:
                        lat_ref = str(gps_ifd_pil.get(1, "N"))
                        lon_ref = str(gps_ifd_pil.get(3, "E"))
                        lat = _dms_to_decimal(gps_ifd_pil[2], lat_ref)
                        lon = _dms_to_decimal(gps_ifd_pil[4], lon_ref)
                        if lat is not None and lon is not None:
                            exif_fields["gps_present"] = True
                            if authorized_evidence_mode:
                                exif_fields["gps_coordinates"] = {"lat": lat, "lon": lon}
                                exif_fields["gps_redacted"] = False
                            else:
                                exif_fields["gps_coordinates"] = "RESTRICTED (Enable Authorized Evidence Mode)"
                                exif_fields["gps_redacted"] = True
                except Exception:
                    pass

            # Use piexif for deep ExifIFD / GPSIFD extraction when available and not already extracted
            if HAS_PIEXIF and raw_bytes and not exif_fields["gps_present"]:
                try:
                    parsed = piexif.load(raw_bytes)
                    exif_ifd = parsed.get("Exif", {})
                    if piexif.ExifIFD.DateTimeOriginal in exif_ifd and not exif_fields["datetime_original"]:
                        exif_fields["datetime_original"] = exif_ifd[piexif.ExifIFD.DateTimeOriginal].decode("utf-8", "ignore").strip("\x00 ")

                    gps_ifd = parsed.get("GPS", {})
                    if gps_ifd:
                        lat_ref = gps_ifd.get(piexif.GPSIFD.GPSLatitudeRef, b"").decode("ascii", "ignore")
                        lat_dms = gps_ifd.get(piexif.GPSIFD.GPSLatitude)
                        lon_ref = gps_ifd.get(piexif.GPSIFD.GPSLongitudeRef, b"").decode("ascii", "ignore")
                        lon_dms = gps_ifd.get(piexif.GPSIFD.GPSLongitude)
                        if lat_dms and lon_dms:
                            lat = _dms_to_decimal(lat_dms, lat_ref)
                            lon = _dms_to_decimal(lon_dms, lon_ref)
                            if lat is not None and lon is not None:
                                exif_fields["gps_present"] = True
                                if authorized_evidence_mode:
                                    exif_fields["gps_coordinates"] = {"lat": lat, "lon": lon}
                                    exif_fields["gps_redacted"] = False
                                else:
                                    exif_fields["gps_coordinates"] = "RESTRICTED (Enable Authorized Evidence Mode)"
                                    exif_fields["gps_redacted"] = True
                except Exception:
                    pass
    except Exception as exc:
        flags.append(f"EXIF_PARSE_ERROR: {exc}")

    # Forensic consistency & missing-metadata flags
    if exif_fields["raw_tag_count"] == 0:
        flags.append("MISSING_EXIF_METADATA: No EXIF headers present (commonly stripped by social platforms or re-encoding).")
    else:
        if not exif_fields["make"] and not exif_fields["model"]:
            flags.append("MISSING_CAMERA_DEVICE: Camera Make/Model absent.")
        if not exif_fields["datetime_original"] and not exif_fields["datetime_modified"]:
            flags.append("MISSING_CAPTURE_TIMESTAMP: No EXIF timestamp recorded.")

    if exif_fields["software"]:
        sw_lower = exif_fields["software"].lower()
        if any(kw in sw_lower for kw in EDITING_SOFTWARE_KEYWORDS):
            flags.append(f"EDITING_SOFTWARE_DETECTED: '{exif_fields['software']}' indicates post-processing or synthetic generation.")

    if exif_fields["datetime_original"] and exif_fields["datetime_modified"]:
        if exif_fields["datetime_original"] != exif_fields["datetime_modified"]:
            flags.append(
                f"TIMESTAMP_MISMATCH: Original ({exif_fields['datetime_original']}) differs from Modified ({exif_fields['datetime_modified']})."
            )

    if exif_fields["gps_present"]:
        flags.append("GPS_TAGS_PRESENT: Embedded GPS coordinates detected (restricted to authorized evidence handling).")

    return {
        "source_url": source_url,
        "public_post_ref": public_post_ref,
        "collected_at_utc": collected_at,
        "evidence_sha256": evidence_sha256,
        "exif": exif_fields,
        "metadata_flags": flags,
        "disclaimer": METADATA_DISCLAIMER,
    }


def build_evidence_package(
    scan_job: Dict[str, Any],
    vault_image: Dict[str, Any],
    matches: List[Dict[str, Any]],
    audit_records: List[Dict[str, Any]],
    audit_verification: Dict[str, Any],
    include_gps_authorized: bool = False,
) -> Path:
    """
    Create a downloadable ZIP evidence package containing:
      - report.json (structured forensic manifest)
      - report.html (human-readable forensic summary)
      - matched_images/* (copies of matched evidence candidates)
      - audit_chain.json (hash-linked audit records + verification proof)
    """
    scan_id = scan_job["scan_id"]
    zip_path = EVIDENCE_DIR / f"Evidence_{scan_id}.zip"

    sanitized_matches = []
    for m in matches:
        m_copy = dict(m)
        exif_copy = dict(m.get("exif", {}))
        if exif_copy.get("gps_present") and not include_gps_authorized:
            exif_copy["gps_coordinates"] = "RESTRICTED (Authorized Evidence Mode required)"
            exif_copy["gps_redacted"] = True
        m_copy["exif"] = exif_copy
        sanitized_matches.append(m_copy)

    manifest = {
        "package_generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scan_job": scan_job,
        "vault_query_image": {
            "image_id": vault_image["image_id"],
            "original_filename": vault_image["original_filename"],
            "sha256": vault_image["sha256"],
            "phash": vault_image["phash"],
            "uploaded_at_utc": vault_image["uploaded_at_utc"],
        },
        "matches_count": len(sanitized_matches),
        "matches": sanitized_matches,
        "audit_chain_verification": audit_verification,
        "disclaimers": {
            "deepfake": DEEPFAKE_DISCLAIMER,
            "metadata": METADATA_DISCLAIMER,
            "coverage": COVERAGE_DISCLAIMER,
            "nccia": NCCIA_SIMULATION_DISCLAIMER,
        },
    }

    # Build clean standalone HTML summary
    rows_html = []
    for m in sanitized_matches:
        flags_str = "; ".join(m.get("metadata_flags", [])) or "None"
        taenet = m.get("taenet") or {}
        if taenet.get("available"):
            taenet_str = "Spatial heatmap included (taenet_panels/)" if taenet.get("panel_path") else "Explainer ran"
        else:
            taenet_str = "Not triggered"
        rows_html.append(
            f"<tr>"
            f"<td>{html.escape(str(m.get('source_category')))}</td>"
            f"<td>{html.escape(str(m.get('source_url')))}</td>"
            f"<td>{m.get('phash_similarity')}% ({html.escape(str(m.get('match_type')))})</td>"
            f"<td>{m.get('deepfake_score')}% ({html.escape(str(m.get('deepfake_label')))})<br/><small>Stage-2 TAENet: {html.escape(taenet_str)}</small></td>"
            f"<td>{html.escape(flags_str)}</td>"
            f"</tr>"
        )
    if not rows_html:
        rows_html.append("<tr><td colspan='5'>No qualifying matches found across selected sources.</td></tr>")

    report_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>SecureDigitalWallet Forensic Evidence Report — {html.escape(scan_id)}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 32px; color: #1e293b; line-height: 1.5; }}
  h1, h2 {{ color: #0f172a; }}
  .meta-box {{ background: #f8fafc; border: 1px solid #cbd5e1; padding: 14px; border-radius: 6px; margin-bottom: 20px; }}
  .disclaimer {{ background: #fffbeb; border-left: 4px solid #d97706; padding: 10px 14px; margin: 12px 0; font-size: 0.92rem; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 12px; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #0f172a; color: #ffffff; }}
</style>
</head>
<body>
  <h1>SecureDigitalWallet — Forensic Evidence Package</h1>
  <div class="meta-box">
    <strong>Scan ID:</strong> {html.escape(scan_id)} |
    <strong>Mode:</strong> {html.escape(str(scan_job.get('mode')))} |
    <strong>MPI Ranks:</strong> {scan_job.get('mpi_ranks')} |
    <strong>Wall Time:</strong> {scan_job.get('mpi_wall_time', 0.0):.4f}s<br/>
    <strong>Query Image ID:</strong> {html.escape(vault_image['image_id'])} |
    <strong>SHA-256:</strong> <code>{html.escape(vault_image['sha256'])}</code> |
    <strong>64-bit pHash:</strong> <code>{html.escape(vault_image['phash'])}</code><br/>
    <strong>Audit Chain Valid:</strong> {audit_verification.get('valid')} ({audit_verification.get('total_records')} records verified)
  </div>
  <div class="disclaimer"><strong>Deepfake Limitation:</strong> {html.escape(DEEPFAKE_DISCLAIMER)}</div>
  <div class="disclaimer"><strong>Metadata Limitation:</strong> {html.escape(METADATA_DISCLAIMER)}</div>
  <div class="disclaimer"><strong>Coverage Notice:</strong> {html.escape(COVERAGE_DISCLAIMER)}</div>
  <h2>Matched Artifacts ({len(sanitized_matches)})</h2>
  <table>
    <thead>
      <tr><th>Source</th><th>Reference URL</th><th>Similarity</th><th>Deepfake Likelihood</th><th>Metadata Flags</th></tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
</body>
</html>"""

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("report.json", json.dumps(manifest, indent=2))
        zf.writestr("report.html", report_html)
        zf.writestr(
            "audit_chain.json",
            json.dumps({"verification": audit_verification, "records": audit_records}, indent=2),
        )
        for idx, m in enumerate(sanitized_matches, start=1):
            cpath = Path(m["candidate_path"])
            if cpath.exists():
                zf.write(cpath, arcname=f"matched_images/{idx:02d}_{cpath.name}")
            taenet = m.get("taenet") or {}
            if taenet.get("panel_path"):
                ppath = Path(taenet["panel_path"])
                if ppath.exists():
                    zf.write(ppath, arcname=f"taenet_panels/{idx:02d}_{ppath.name}")

    return zip_path
