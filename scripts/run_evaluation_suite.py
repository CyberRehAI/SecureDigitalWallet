"""
Automated Correctness & Integrity Evaluation Suite (CS426 Assignment 3).

Verifies all mandatory evaluation scenarios:
  1. Exact match (SHA-256 + pHash 100%)
  2. Near match (pHash >= 60%, cropped/compressed/edited EXIF)
  3. Unrelated / No-match query (0 false positives)
  4. Manipulated sample with synthetic GPS (GPS restricted by default, visible only in authorized mode)
  5. Missing-metadata (stripped EXIF) anomaly flagging
  6. Custom Scan source restriction + unavailable source handling
  7. Corrupted image graceful error handling
  8. Hash-linked audit log tamper-detection proof
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import DATASET_DIR, RESULTS_DIR
from core.cuda_deepfake import DeepfakeDetector
from core.database import demo_tamper_detection, init_db
from core.metadata import extract_exif_metadata
from core.mpi_search import run_single_process_search


def run_evaluation_suite() -> Dict[str, Any]:
    init_db()
    q_subject = DATASET_DIR / "queries" / "query_subject.jpg"
    q_nomatch = DATASET_DIR / "queries" / "query_no_match.jpg"
    q_corrupt = DATASET_DIR / "queries" / "query_corrupted.jpg"

    if not q_subject.exists():
        raise FileNotFoundError("Dataset missing. Run scripts/generate_dataset.py first.")

    # 1. General Scan on subject query
    gen_res = run_single_process_search(q_subject, mode="general", dataset_dir=DATASET_DIR)
    matched_gt = [m["ground_truth"] for m in gen_res["matches"]]
    fp_count = sum(1 for g in matched_gt if g == "unrelated")
    tp_count = sum(1 for g in matched_gt if g != "unrelated")
    expected_positives = 4  # exact + near + manipulated_gps + missing_exif
    fn_count = max(0, expected_positives - tp_count)

    # 2. Custom Scan restricting to surface_web + social_media with dark_web simulated unavailable
    custom_res = run_single_process_search(
        q_subject,
        mode="custom",
        sources=["surface_web", "social_media", "dark_web"],
        unavailable_sources=["dark_web"],
        dataset_dir=DATASET_DIR,
    )

    # 3. No-match query test
    nomatch_res = run_single_process_search(q_nomatch, mode="general", dataset_dir=DATASET_DIR)

    # 4. Metadata forensics tests (missing EXIF + GPS restriction)
    missing_exif_meta = extract_exif_metadata(
        DATASET_DIR / "dark_web" / "dk_001_missing_exif.jpg",
        source_url="http://sim-tor-threatintel.onion.authorized.local/leak/bundle-91",
        authorized_evidence_mode=False,
    )
    gps_restricted_meta = extract_exif_metadata(
        DATASET_DIR / "deep_web" / "dw_001_manipulated_gps.jpg",
        source_url="https://sim.deep-web.authorized.local/repo/archive-774/item-01",
        authorized_evidence_mode=False,
    )
    gps_authorized_meta = extract_exif_metadata(
        DATASET_DIR / "deep_web" / "dw_001_manipulated_gps.jpg",
        source_url="https://sim.deep-web.authorized.local/repo/archive-774/item-01",
        authorized_evidence_mode=True,
    )

    # 5. Deepfake detector corrupted-image error handling
    det = DeepfakeDetector(mode="gpu")
    corrupt_res = det.analyze_image(q_corrupt)

    # 6. Hash-linked audit log tamper detection proof
    tamper_proof = demo_tamper_detection()

    report = {
        "general_scan_matrix": {
            "total_candidates": gen_res["total_candidates_scanned"],
            "matches_found": gen_res["matches_found"],
            "true_positives": tp_count,
            "false_positives": fp_count,
            "false_negatives": fn_count,
            "matched_categories": [m["source_category"] for m in gen_res["matches"]],
            "similarities": [
                {"id": m["dataset_id"], "type": m["match_type"], "sim": m["phash_similarity"]}
                for m in gen_res["matches"]
            ],
        },
        "custom_scan_unavailable_test": {
            "selected_sources": custom_res["selected_sources"],
            "unavailable_sources": custom_res["unavailable_sources"],
            "active_sources": custom_res["active_sources"],
            "matches_found": custom_res["matches_found"],
            "restricted_correctly": all(
                m["source_category"] in ("surface_web", "social_media")
                for m in custom_res["matches"]
            ),
        },
        "no_match_query_test": {
            "matches_found": nomatch_res["matches_found"],
            "passed": nomatch_res["matches_found"] == 0,
        },
        "metadata_forensics_tests": {
            "missing_exif_flagged": any("MISSING_EXIF" in f for f in missing_exif_meta["metadata_flags"]),
            "gps_redacted_by_default": gps_restricted_meta["exif"]["gps_redacted"],
            "gps_visible_when_authorized": isinstance(gps_authorized_meta["exif"]["gps_coordinates"], dict),
            "editing_software_flagged": any("EDITING_SOFTWARE" in f for f in gps_restricted_meta["metadata_flags"]),
        },
        "corrupted_image_test": {
            "status": corrupt_res["status"],
            "label": corrupt_res["deepfake_label"],
            "passed": corrupt_res["status"] == "error",
        },
        "audit_tamper_detection": {
            "before_valid": tamper_proof["before_tamper"]["valid"],
            "after_valid": tamper_proof["after_tamper"]["valid"],
            "tampered_row_id": tamper_proof["tampered_row_id"],
            "detection_proven": tamper_proof["detection_proven"],
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "evaluation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved evaluation report to: {out_path}")
    return report


if __name__ == "__main__":
    run_evaluation_suite()
