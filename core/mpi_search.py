"""
Mandatory MPI Distributed Web Search Engine (CS426 Assignment 3).

Usage (Google Colab / Linux):
    mpiexec --allow-run-as-root --oversubscribe -n 4 python -m core.mpi_search \
        --query data/authorized_dataset/queries/query_exact.jpg \
        --mode general \
        --dataset data/authorized_dataset \
        --out results/mpi_scan_out.json

Usage (Custom Scan restricting MPI workers to chosen sources):
    mpiexec --allow-run-as-root --oversubscribe -n 4 python -m core.mpi_search \
        --query data/authorized_dataset/queries/query_near.jpg \
        --mode custom \
        --sources surface_web social_media \
        --simulate-unavailable dark_web \
        --dataset data/authorized_dataset \
        --out results/mpi_custom_out.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is on sys.path when invoked directly via mpiexec
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import (
    COVERAGE_DISCLAIMER,
    DATASET_DIR,
    INCLUDE_SIMULATED_DATASET,
    PHASH_SIMILARITY_THRESHOLD,
    SOURCE_CATEGORIES,
)
from core.hashing import (
    classify_candidate,
    compute_color_hist,
    compute_dhash_64,
    compute_phash_64,
    compute_sha256_file,
)
from core.source_providers import (
    fetch_live_web_candidates,
    load_browser_sighting_candidates,
    reverse_search_by_image,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_sources_for_mode(mode: str, custom_sources: Optional[List[str]] = None) -> List[str]:
    """Map Simple Scan / Deep Scan / General / Custom modes to concrete source categories."""
    m = (mode or "simple").lower()
    if m == "simple":
        return ["surface_web", "social_media"]
    if m == "deep":
        return ["surface_web", "social_media", "deep_web"]
    if m == "general":
        return list(SOURCE_CATEGORIES.keys())
    valid = set(SOURCE_CATEGORIES.keys())
    selected = [s for s in (custom_sources or []) if s in valid]
    if not selected:
        raise ValueError("Custom Scan requires at least 1 valid source category.")
    return selected


def _discover_candidates(
    dataset_dir: Path,
    selected_sources: List[str],
    unavailable_sources: List[str],
    query_path: Optional[Path] = None,
    live_query: str = "",
    include_browser_captures: bool = True,
    mode: str = "simple",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Enumerate candidate images:
      - In Real-World Mode (`simple` / `deep` with `SDW_INCLUDE_SIMULATED_DATASET=0`):
        uses ONLY real live reverse-image API results + real browser extension captures.
      - In benchmark modes (`general` / `custom`) or when `SDW_INCLUDE_SIMULATED_DATASET=1`:
        also includes the local dataset corpus for deterministic MPI scaling benchmarks.
    """
    available = [s for s in selected_sources if s not in unavailable_sources]
    manifest_path = dataset_dir / "dataset_manifest.json"
    candidates: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {
        "live_providers_used": [],
        "live_errors": [],
        "browser_captures_count": 0,
        "live_fetched_count": 0,
        "real_world_only": (mode in ("simple", "deep") and not INCLUDE_SIMULATED_DATASET),
    }

    load_local_corpus = INCLUDE_SIMULATED_DATASET or (mode in ("general", "custom"))
    if load_local_corpus:
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in manifest.get("candidates", []):
                cat = item.get("source_category")
                if cat in available:
                    full_path = dataset_dir / item["relative_path"]
                    if full_path.exists():
                        prov = "simulated_threat_intel" if cat == "dark_web" else "authorized_dataset"
                        candidates.append(
                            {
                                "source_category": cat,
                                "source_url": item["source_url"],
                                "dataset_id": item["dataset_id"],
                                "public_post_ref": item.get("public_post_ref", ""),
                                "candidate_path": str(full_path),
                                "ground_truth": item.get("ground_truth", "unknown"),
                                "provenance": item.get("provenance", prov),
                            }
                        )
        else:
            exts = {".jpg", ".jpeg", ".png", ".webp"}
            for cat in available:
                cat_dir = dataset_dir / cat
                if not cat_dir.exists():
                    continue
                prov = "simulated_threat_intel" if cat == "dark_web" else "authorized_dataset"
                for idx, p in enumerate(sorted(cat_dir.iterdir()), start=1):
                    if p.is_file() and p.suffix.lower() in exts:
                        candidates.append(
                            {
                                "source_category": cat,
                                "source_url": f"https://sim.{cat.replace('_', '-')}.authorized.local/item/{p.stem}",
                                "dataset_id": f"{cat.upper()}-{idx:04d}",
                                "public_post_ref": f"post-{cat}-{idx:04d}",
                                "candidate_path": str(p),
                                "ground_truth": "unknown",
                                "provenance": prov,
                            }
                        )

    if include_browser_captures:
        sightings = load_browser_sighting_candidates(available)
        meta["browser_captures_count"] = len(sightings)
        candidates.extend(sightings)

    # Image-based reverse search (NO text keywords needed!)
    if query_path is not None and query_path.is_file():
        rev_res = reverse_search_by_image(query_path, available, deep_mode=(mode == "deep"))
        if rev_res["candidates"]:
            meta["live_providers_used"].extend(rev_res["providers_used"])
            meta["live_fetched_count"] += len(rev_res["candidates"])
            candidates.extend(rev_res["candidates"])
        if rev_res["errors"]:
            meta["live_errors"].extend(rev_res["errors"])

    if live_query.strip():
        live_res = fetch_live_web_candidates(available, live_query=live_query)
        meta["live_providers_used"].extend(live_res["providers_used"])
        meta["live_errors"].extend(live_res["errors"])
        meta["live_fetched_count"] += len(live_res["candidates"])
        candidates.extend(live_res["candidates"])

    return candidates, meta


def _partition_list(items: List[Any], num_parts: int) -> List[List[Any]]:
    """Evenly partition candidates across MPI ranks (round-robin load balancing)."""
    parts: List[List[Any]] = [[] for _ in range(num_parts)]
    for i, item in enumerate(items):
        parts[i % num_parts].append(item)
    return parts


def _process_batch(
    query_sha256: str,
    query_phash: str,
    query_dhash: Optional[str],
    query_hist: Optional[List[float]],
    batch: List[Dict[str, Any]],
    threshold: float,
    rank: int,
    strict_verify: bool = True,
    query_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Worker routine executed by each MPI rank on its assigned candidate slice."""
    t_start = time.perf_counter()
    matches: List[Dict[str, Any]] = []
    similar_leads: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    filtered_collisions = 0

    for item in batch:
        cpath = item["candidate_path"]
        try:
            classified = classify_candidate(query_path, cpath, query_sha256, query_phash)
            if classified["bucket"] == "drop":
                filtered_collisions += 1
                continue
            record = {
                "source_category": item["source_category"],
                "source_url": item["source_url"],
                "dataset_id": item["dataset_id"],
                "public_post_ref": item.get("public_post_ref", ""),
                "candidate_path": cpath,
                "cand_sha256": classified["cand_sha256"],
                "cand_phash": classified["cand_phash"],
                "exact_match": classified["exact_match"],
                "phash_similarity": classified["phash_similarity"],
                "dhash_similarity": classified["dhash_similarity"],
                "color_similarity": classified["color_similarity"],
                "pdq_distance": classified["pdq_distance"],
                "verified": classified["verified"],
                "confidence_tier": classified["bucket"],
                "provenance": item.get("provenance", "authorized_dataset"),
                "match_type": classified["match_type"],
                "ground_truth": item.get("ground_truth", "unknown"),
                "worker_rank": rank,
                "collected_at_utc": _utc_now(),
            }
            if classified["verified"]:
                matches.append(record)
            else:
                similar_leads.append(record)
        except Exception as exc:
            errors.append({"candidate_path": cpath, "error": str(exc)})

    compute_time = time.perf_counter() - t_start
    return {
        "rank": rank,
        "processed_count": len(batch),
        "matched_count": len(matches),
        "filtered_collisions": filtered_collisions,
        "compute_time_s": round(compute_time, 6),
        "matches": matches,
        "similar_leads": similar_leads,
        "errors": errors,
    }


def _deduplicate_matches(all_matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate by (cand_sha256, source_url) keeping highest similarity record."""
    seen: Dict[tuple, Dict[str, Any]] = {}
    for m in all_matches:
        key = (m["cand_sha256"], m["source_url"])
        if key not in seen or m["phash_similarity"] > seen[key]["phash_similarity"]:
            seen[key] = m
    return sorted(seen.values(), key=lambda x: (-x["phash_similarity"], x["source_category"]))


def run_single_process_search(
    query_path: str | Path,
    mode: str = "general",
    sources: Optional[List[str]] = None,
    unavailable_sources: Optional[List[str]] = None,
    dataset_dir: str | Path = DATASET_DIR,
    threshold: float = PHASH_SIMILARITY_THRESHOLD,
    live_query: str = "",
    strict_verify: bool = True,
) -> Dict[str, Any]:
    """
    Local single-process fallback for UI testing on hosts without MPI runtime installed.
    Explicitly sets mpi_executed=False so benchmark/rubric verification stays transparent.
    """
    selected = resolve_sources_for_mode(mode, sources)
    unavail = [s for s in (unavailable_sources or []) if s in selected]

    t0 = time.perf_counter()
    q_sha = compute_sha256_file(query_path)
    q_phash = compute_phash_64(query_path)
    q_dhash = compute_dhash_64(query_path)
    q_hist = compute_color_hist(query_path).tolist()
    candidates, discovery_meta = _discover_candidates(
        Path(dataset_dir), selected, unavail, query_path=Path(query_path), live_query=live_query, mode=mode
    )
    worker_res = _process_batch(
        q_sha, q_phash, q_dhash, q_hist, candidates, threshold, rank=0, strict_verify=strict_verify, query_path=query_path
    )
    deduped = _deduplicate_matches(worker_res["matches"])
    similar_leads = _deduplicate_matches(worker_res.get("similar_leads") or [])
    wall_time = time.perf_counter() - t0

    return {
        "mpi_executed": False,
        "mpi_ranks": 1,
        "mode": mode,
        "selected_sources": selected,
        "unavailable_sources": unavail,
        "active_sources": [s for s in selected if s not in unavail],
        "query_path": str(query_path),
        "query_sha256": q_sha,
        "query_phash": q_phash,
        "threshold_percent": threshold,
        "strict_verify": strict_verify,
        "filtered_collisions": worker_res["filtered_collisions"],
        "discovery_meta": discovery_meta,
        "total_candidates_scanned": len(candidates),
        "matches_found": len(deduped),
        "matches": deduped,
        "similar_leads": similar_leads,
        "wall_time_s": round(wall_time, 6),
        "max_worker_compute_s": worker_res["compute_time_s"],
        "comm_and_overhead_s": round(max(0.0, wall_time - worker_res["compute_time_s"]), 6),
        "rank_telemetry": [
            {
                "rank": 0,
                "processed_count": worker_res["processed_count"],
                "matched_count": worker_res["matched_count"],
                "filtered_collisions": worker_res["filtered_collisions"],
                "compute_time_s": worker_res["compute_time_s"],
            }
        ],
        "coverage_disclaimer": COVERAGE_DISCLAIMER,
        "completed_at_utc": _utc_now(),
    }


def run_mpi_search(
    query_path: str,
    mode: str,
    sources: List[str],
    unavailable_sources: List[str],
    dataset_dir: str,
    threshold: float,
    out_path: Optional[str] = None,
    live_query: str = "",
    strict_verify: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Execute mandatory MPI distributed search using mpi4py:
      - Rank 0 loads query image, computes SHA-256 + 64-bit pHash, discovers & partitions candidates.
      - comm.bcast distributes query fingerprint & threshold to all ranks.
      - comm.scatter distributes candidate image batches to ranks 0..P-1.
      - All ranks compute candidate SHA-256, 64-bit pHash, and similarity scores in parallel.
      - comm.gather collects matches and per-rank timing telemetry back to Rank 0.
      - MPI.Wtime() measures end-to-end distributed execution including result collection.
    """
    from mpi4py import MPI  # Mandatory MPI library

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    selected: List[str] = []
    unavail: List[str] = []
    query_info: Optional[Dict[str, Any]] = None
    partitions: Optional[List[List[Dict[str, Any]]]] = None
    total_candidates = 0

    if rank == 0:
        selected = resolve_sources_for_mode(mode, sources)
        unavail = [s for s in unavailable_sources if s in selected]

    comm.Barrier()
    t_total_start = MPI.Wtime()

    if rank == 0:
        q_sha = compute_sha256_file(query_path)
        q_phash = compute_phash_64(query_path)
        q_dhash = compute_dhash_64(query_path)
        q_hist = compute_color_hist(query_path).tolist()
        candidates, discovery_meta = _discover_candidates(
            Path(dataset_dir), selected, unavail, query_path=Path(query_path), live_query=live_query
        )
        total_candidates = len(candidates)
        partitions = _partition_list(candidates, size)
        query_info = {
            "query_path": str(query_path),
            "query_sha256": q_sha,
            "query_phash": q_phash,
            "query_dhash": q_dhash,
            "query_hist": q_hist,
            "threshold": threshold,
            "strict_verify": strict_verify,
        }
    else:
        discovery_meta = {}

    # Broadcast query fingerprint and scatter candidate partitions
    t_comm_start = MPI.Wtime()
    query_info = comm.bcast(query_info, root=0)
    local_batch = comm.scatter(partitions, root=0)
    t_after_scatter = MPI.Wtime()

    # Parallel worker computation
    local_result = _process_batch(
        query_info["query_sha256"],
        query_info["query_phash"],
        query_info["query_dhash"],
        query_info["query_hist"],
        local_batch,
        query_info["threshold"],
        rank=rank,
        strict_verify=bool(query_info.get("strict_verify", True)),
        query_path=query_info.get("query_path"),
    )

    # Gather matches and worker telemetry at Rank 0
    t_gather_start = MPI.Wtime()
    gathered = comm.gather(local_result, root=0)
    comm.Barrier()
    t_total_end = MPI.Wtime()

    if rank == 0:
        wall_time = t_total_end - t_total_start
        all_matches: List[Dict[str, Any]] = []
        all_similar: List[Dict[str, Any]] = []
        rank_telemetry: List[Dict[str, Any]] = []
        all_errors: List[Dict[str, str]] = []
        total_filtered = 0

        for g in gathered:
            all_matches.extend(g["matches"])
            all_similar.extend(g.get("similar_leads") or [])
            all_errors.extend(g["errors"])
            total_filtered += int(g.get("filtered_collisions", 0))
            rank_telemetry.append(
                {
                    "rank": g["rank"],
                    "processed_count": g["processed_count"],
                    "matched_count": g["matched_count"],
                    "filtered_collisions": int(g.get("filtered_collisions", 0)),
                    "compute_time_s": g["compute_time_s"],
                }
            )

        deduped = _deduplicate_matches(all_matches)
        similar_leads = _deduplicate_matches(all_similar)
        max_compute = max((r["compute_time_s"] for r in rank_telemetry), default=0.0)
        comm_overhead = max(0.0, wall_time - max_compute)

        report = {
            "mpi_executed": True,
            "mpi_ranks": size,
            "mode": mode,
            "selected_sources": selected,
            "unavailable_sources": unavail,
            "active_sources": [s for s in selected if s not in unavail],
            "query_path": str(query_path),
            "query_sha256": query_info["query_sha256"],
            "query_phash": query_info["query_phash"],
            "threshold_percent": threshold,
            "strict_verify": bool(query_info.get("strict_verify", True)),
            "filtered_collisions": total_filtered,
            "discovery_meta": discovery_meta,
            "total_candidates_scanned": total_candidates,
            "matches_found": len(deduped),
            "matches": deduped,
            "similar_leads": similar_leads,
            "errors_count": len(all_errors),
            "wall_time_s": round(wall_time, 6),
            "scatter_bcast_s": round(t_after_scatter - t_comm_start, 6),
            "gather_s": round(t_total_end - t_gather_start, 6),
            "max_worker_compute_s": round(max_compute, 6),
            "comm_and_overhead_s": round(comm_overhead, 6),
            "rank_telemetry": rank_telemetry,
            "coverage_disclaimer": COVERAGE_DISCLAIMER,
            "completed_at_utc": _utc_now(),
        }

        if out_path:
            out_file = Path(out_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        else:
            print(json.dumps(report, indent=2))
        return report

    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="SecureDigitalWallet MPI Distributed Search Engine")
    parser.add_argument("--query", required=True, help="Path to query image file")
    parser.add_argument("--mode", choices=["simple", "deep", "general", "custom"], default="general")
    parser.add_argument(
        "--sources",
        nargs="*",
        default=[],
        help="Selected sources for custom scan (surface_web social_media deep_web dark_web)",
    )
    parser.add_argument(
        "--simulate-unavailable",
        nargs="*",
        default=[],
        help="Optional source categories to simulate as unavailable",
    )
    parser.add_argument("--dataset", default=str(DATASET_DIR), help="Authorized dataset directory")
    parser.add_argument("--threshold", type=float, default=PHASH_SIMILARITY_THRESHOLD)
    parser.add_argument("--live-query", default="", help="Optional keywords for zero-cost Openverse + Wikimedia live web fetch")
    parser.add_argument("--no-strict-verify", action="store_true", help="Disable Stage-2 dHash+color collision filter")
    parser.add_argument("--out", default=None, help="Output JSON report path")
    parser.add_argument(
        "--single-process-fallback",
        action="store_true",
        help="Run without mpi4py (local non-MPI fallback only)",
    )
    args = parser.parse_args()

    if args.single_process_fallback:
        res = run_single_process_search(
            query_path=args.query,
            mode=args.mode,
            sources=args.sources,
            unavailable_sources=args.simulate_unavailable,
            dataset_dir=args.dataset,
            threshold=args.threshold,
            live_query=args.live_query,
            strict_verify=not args.no_strict_verify,
        )
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        else:
            print(json.dumps(res, indent=2))
    else:
        run_mpi_search(
            query_path=args.query,
            mode=args.mode,
            sources=args.sources,
            unavailable_sources=args.simulate_unavailable,
            dataset_dir=args.dataset,
            threshold=args.threshold,
            out_path=args.out,
            live_query=args.live_query,
            strict_verify=not args.no_strict_verify,
        )


if __name__ == "__main__":
    main()
