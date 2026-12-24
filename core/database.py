"""SQLite persistence layer with hash-linked tamper-evident audit log."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.config import DB_PATH

GENESIS_HASH = "0" * 64


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create all SecureDigitalWallet tables and seed the default analyst user."""
    conn = _connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'analyst',
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS vault_images (
                image_id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                encrypted_path TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                phash TEXT NOT NULL,
                uploaded_at_utc TEXT NOT NULL,
                deleted INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (owner) REFERENCES users(username)
            );

            CREATE TABLE IF NOT EXISTS scan_jobs (
                scan_id TEXT PRIMARY KEY,
                image_id TEXT NOT NULL,
                owner TEXT NOT NULL,
                mode TEXT NOT NULL,
                selected_sources_json TEXT NOT NULL,
                unavailable_sources_json TEXT NOT NULL,
                status TEXT NOT NULL,
                mpi_ranks INTEGER NOT NULL DEFAULT 1,
                mpi_executed INTEGER NOT NULL DEFAULT 0,
                mpi_wall_time REAL NOT NULL DEFAULT 0.0,
                deepfake_threshold REAL NOT NULL DEFAULT 50.0,
                started_at_utc TEXT NOT NULL,
                completed_at_utc TEXT,
                summary_json TEXT,
                FOREIGN KEY (image_id) REFERENCES vault_images(image_id)
            );

            CREATE TABLE IF NOT EXISTS scan_matches (
                match_id TEXT PRIMARY KEY,
                scan_id TEXT NOT NULL,
                source_category TEXT NOT NULL,
                source_url TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                candidate_path TEXT NOT NULL,
                cand_sha256 TEXT NOT NULL,
                cand_phash TEXT NOT NULL,
                exact_match INTEGER NOT NULL,
                phash_similarity REAL NOT NULL,
                match_type TEXT NOT NULL,
                deepfake_score REAL,
                deepfake_label TEXT,
                is_uncertain INTEGER NOT NULL DEFAULT 0,
                model_name TEXT,
                threshold_used REAL,
                cuda_device TEXT,
                exif_json TEXT,
                metadata_flags_json TEXT,
                evidence_sha256 TEXT,
                taenet_json TEXT,
                provenance TEXT,
                dhash_similarity REAL,
                color_similarity REAL,
                verified INTEGER NOT NULL DEFAULT 1,
                uploader_report_json TEXT,
                collected_at_utc TEXT NOT NULL,
                FOREIGN KEY (scan_id) REFERENCES scan_jobs(scan_id)
            );

            CREATE TABLE IF NOT EXISTS web_sightings (
                sighting_id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                source_category TEXT NOT NULL,
                page_url TEXT NOT NULL,
                image_url TEXT,
                saved_path TEXT NOT NULL,
                filename TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                phash TEXT NOT NULL,
                dhash TEXT,
                captured_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                details_json TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                curr_hash TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS nccia_reports (
                report_id TEXT PRIMARY KEY,
                scan_id TEXT NOT NULL,
                actor TEXT NOT NULL,
                consent_confirmed INTEGER NOT NULL,
                consent_timestamp_utc TEXT NOT NULL,
                status TEXT NOT NULL,
                package_path TEXT,
                payload_json TEXT NOT NULL,
                FOREIGN KEY (scan_id) REFERENCES scan_jobs(scan_id)
            );
            """
        )
        conn.commit()
        # Safe additive migrations for existing SQLite databases
        cols = {row[1] for row in conn.execute("PRAGMA table_info(scan_matches)").fetchall()}
        migrations = {
            "taenet_json": "TEXT",
            "provenance": "TEXT",
            "dhash_similarity": "REAL",
            "color_similarity": "REAL",
            "verified": "INTEGER NOT NULL DEFAULT 1",
            "uploader_report_json": "TEXT",
        }
        for col_name, col_def in migrations.items():
            if col_name not in cols:
                conn.execute(f"ALTER TABLE scan_matches ADD COLUMN {col_name} {col_def}")
        conn.commit()
    finally:
        conn.close()

    # Seed default demo analyst if absent
    if not get_user("analyst", db_path=db_path):
        create_user("analyst", "Wallet@2026!", role="analyst", db_path=db_path)


# --- User Authentication (PBKDF2-HMAC-SHA256) ---

def _hash_password(password: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 120_000
    )
    return dk.hex()


def create_user(
    username: str, password: str, role: str = "analyst", db_path: Path = DB_PATH
) -> bool:
    salt_hex = os.urandom(16).hex()
    pw_hash = _hash_password(password, salt_hex)
    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT INTO users (username, salt, password_hash, role, created_at_utc) VALUES (?, ?, ?, ?, ?)",
            (username.strip(), salt_hex, pw_hash, role, utc_now_iso()),
        )
        conn.commit()
        append_audit_log(username, "USER_REGISTERED", {"role": role}, db_path=db_path)
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def get_user(username: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT username, salt, password_hash, role, created_at_utc FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def verify_user_credentials(
    username: str, password: str, db_path: Path = DB_PATH
) -> Optional[Dict[str, Any]]:
    user = get_user(username, db_path=db_path)
    if not user:
        return None
    computed = _hash_password(password, user["salt"])
    if hmac.compare_digest(computed, user["password_hash"]):
        return user
    return None


# --- Hash-Linked Audit Log ---

def _compute_audit_entry_hash(
    timestamp_utc: str, actor: str, action: str, details_json: str, prev_hash: str
) -> str:
    payload = f"{timestamp_utc}|{actor}|{action}|{details_json}|{prev_hash}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def append_audit_log(
    actor: str, action: str, details: Dict[str, Any], db_path: Path = DB_PATH
) -> Dict[str, Any]:
    """Append a tamper-evident hash-linked record to audit_logs."""
    ts = utc_now_iso()
    details_json = json.dumps(details, sort_keys=True, separators=(",", ":"))
    conn = _connect(db_path)
    try:
        last = conn.execute(
            "SELECT curr_hash FROM audit_logs ORDER BY id DESC LIMIT 1"
        ).fetchone()
        prev_hash = last["curr_hash"] if last else GENESIS_HASH
        curr_hash = _compute_audit_entry_hash(ts, actor, action, details_json, prev_hash)
        cur = conn.execute(
            """
            INSERT INTO audit_logs (timestamp_utc, actor, action, details_json, prev_hash, curr_hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ts, actor, action, details_json, prev_hash, curr_hash),
        )
        conn.commit()
        return {
            "id": cur.lastrowid,
            "timestamp_utc": ts,
            "actor": actor,
            "action": action,
            "details_json": details_json,
            "prev_hash": prev_hash,
            "curr_hash": curr_hash,
        }
    finally:
        conn.close()


def list_audit_logs(limit: int = 100, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def verify_audit_chain(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """
    Walk the entire audit_logs table in ascending ID order and recompute every SHA-256 link.
    Returns verification status, total records checked, and any tampered row details.
    """
    conn = _connect(db_path)
    try:
        rows = conn.execute("SELECT * FROM audit_logs ORDER BY id ASC").fetchall()
    finally:
        conn.close()

    expected_prev = GENESIS_HASH
    tampered_entries: List[Dict[str, Any]] = []

    for row in rows:
        recomputed = _compute_audit_entry_hash(
            row["timestamp_utc"],
            row["actor"],
            row["action"],
            row["details_json"],
            row["prev_hash"],
        )
        prev_mismatch = row["prev_hash"] != expected_prev
        curr_mismatch = row["curr_hash"] != recomputed
        if prev_mismatch or curr_mismatch:
            tampered_entries.append(
                {
                    "id": row["id"],
                    "action": row["action"],
                    "actor": row["actor"],
                    "prev_hash_mismatch": prev_mismatch,
                    "curr_hash_mismatch": curr_mismatch,
                    "stored_curr_hash": row["curr_hash"],
                    "recomputed_curr_hash": recomputed,
                    "expected_prev_hash": expected_prev,
                    "stored_prev_hash": row["prev_hash"],
                }
            )
        expected_prev = row["curr_hash"]

    return {
        "valid": len(tampered_entries) == 0,
        "total_records": len(rows),
        "tampered_count": len(tampered_entries),
        "tampered_entries": tampered_entries,
        "verified_at_utc": utc_now_iso(),
    }


def demo_tamper_detection(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """
    Execute a non-destructive tamper-detection proof on an isolated temporary copy of wallet.db:
    1. Verify the clean chain -> valid=True.
    2. Deliberately alter a historical audit_logs row via raw SQL UPDATE.
    3. Re-run verify_audit_chain() -> valid=False, pinpointing the modified row and broken downstream link.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        copy_db = Path(tmpdir) / "wallet_tamper_test.db"
        if db_path.exists():
            shutil.copy2(db_path, copy_db)
        else:
            init_db(copy_db)

        # Ensure at least 3 rows exist so we can show both entry hash failure and downstream link break
        conn = _connect(copy_db)
        count = conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]
        conn.close()
        if count < 3:
            append_audit_log("analyst", "DEMO_IMAGE_UPLOADED", {"image_id": "demo-001"}, db_path=copy_db)
            append_audit_log("analyst", "DEMO_SCAN_COMPLETED", {"matches": 2}, db_path=copy_db)
            append_audit_log("analyst", "DEMO_EVIDENCE_EXPORTED", {"package": "demo.zip"}, db_path=copy_db)

        before_result = verify_audit_chain(copy_db)

        # Deliberately tamper with row #2 (or first available row)
        conn = _connect(copy_db)
        try:
            target = conn.execute("SELECT id, details_json FROM audit_logs ORDER BY id ASC LIMIT 1 OFFSET 1").fetchone()
            if not target:
                target = conn.execute("SELECT id, details_json FROM audit_logs ORDER BY id ASC LIMIT 1").fetchone()
            target_id = target["id"]
            original_details = target["details_json"]
            tampered_details = json.dumps({"TAMPERED": True, "original_hidden": "modified_by_attacker"})
            conn.execute(
                "UPDATE audit_logs SET details_json = ? WHERE id = ?",
                (tampered_details, target_id),
            )
            conn.commit()
        finally:
            conn.close()

        after_result = verify_audit_chain(copy_db)

    return {
        "before_tamper": before_result,
        "tampered_row_id": target_id,
        "original_details": original_details,
        "injected_details": tampered_details,
        "after_tamper": after_result,
        "detection_proven": before_result["valid"] and (not after_result["valid"]),
    }


# --- Vault Images CRUD ---

def insert_vault_image(
    owner: str,
    original_filename: str,
    encrypted_path: str,
    mime_type: str,
    file_size: int,
    width: int,
    height: int,
    sha256: str,
    phash: str,
    image_id: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    img_id = image_id or f"IMG-{uuid.uuid4().hex[:12].upper()}"
    ts = utc_now_iso()
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO vault_images (
                image_id, owner, original_filename, encrypted_path, mime_type,
                file_size, width, height, sha256, phash, uploaded_at_utc, deleted
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                img_id, owner, original_filename, encrypted_path, mime_type,
                file_size, width, height, sha256, phash, ts,
            ),
        )
        conn.commit()
        # Safe additive migrations for existing SQLite databases
        cols = {row[1] for row in conn.execute("PRAGMA table_info(scan_matches)").fetchall()}
        migrations = {
            "taenet_json": "TEXT",
            "provenance": "TEXT",
            "dhash_similarity": "REAL",
            "color_similarity": "REAL",
            "verified": "INTEGER NOT NULL DEFAULT 1",
            "uploader_report_json": "TEXT",
        }
        for col_name, col_def in migrations.items():
            if col_name not in cols:
                conn.execute(f"ALTER TABLE scan_matches ADD COLUMN {col_name} {col_def}")
        conn.commit()
    finally:
        conn.close()

    append_audit_log(
        owner,
        "IMAGE_UPLOADED",
        {"image_id": img_id, "filename": original_filename, "sha256": sha256, "phash": phash},
        db_path=db_path,
    )
    return get_vault_image(img_id, db_path=db_path)  # type: ignore


def list_vault_images(owner: str, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM vault_images WHERE owner = ? AND deleted = 0 ORDER BY uploaded_at_utc DESC",
            (owner,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_vault_image(image_id: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM vault_images WHERE image_id = ? AND deleted = 0",
            (image_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def soft_delete_vault_image(image_id: str, actor: str, db_path: Path = DB_PATH) -> bool:
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            "UPDATE vault_images SET deleted = 1 WHERE image_id = ? AND owner = ?",
            (image_id, actor),
        )
        conn.commit()
        changed = cur.rowcount > 0
    finally:
        conn.close()
    if changed:
        append_audit_log(actor, "IMAGE_DELETED", {"image_id": image_id}, db_path=db_path)
    return changed


# --- Scan Jobs & Matches ---

def create_scan_job(
    image_id: str,
    owner: str,
    mode: str,
    selected_sources: List[str],
    unavailable_sources: List[str],
    mpi_ranks: int,
    deepfake_threshold: float,
    db_path: Path = DB_PATH,
) -> str:
    scan_id = f"SCAN-{uuid.uuid4().hex[:10].upper()}"
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO scan_jobs (
                scan_id, image_id, owner, mode, selected_sources_json,
                unavailable_sources_json, status, mpi_ranks, mpi_executed,
                mpi_wall_time, deepfake_threshold, started_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?, 0, 0.0, ?, ?)
            """,
            (
                scan_id,
                image_id,
                owner,
                mode,
                json.dumps(selected_sources),
                json.dumps(unavailable_sources),
                mpi_ranks,
                deepfake_threshold,
                utc_now_iso(),
            ),
        )
        conn.commit()
        # Safe additive migrations for existing SQLite databases
        cols = {row[1] for row in conn.execute("PRAGMA table_info(scan_matches)").fetchall()}
        migrations = {
            "taenet_json": "TEXT",
            "provenance": "TEXT",
            "dhash_similarity": "REAL",
            "color_similarity": "REAL",
            "verified": "INTEGER NOT NULL DEFAULT 1",
            "uploader_report_json": "TEXT",
        }
        for col_name, col_def in migrations.items():
            if col_name not in cols:
                conn.execute(f"ALTER TABLE scan_matches ADD COLUMN {col_name} {col_def}")
        conn.commit()
    finally:
        conn.close()

    append_audit_log(
        owner,
        "SCAN_STARTED",
        {
            "scan_id": scan_id,
            "image_id": image_id,
            "mode": mode,
            "selected_sources": selected_sources,
            "unavailable_sources": unavailable_sources,
        },
        db_path=db_path,
    )
    return scan_id


def complete_scan_job(
    scan_id: str,
    owner: str,
    status: str,
    mpi_executed: bool,
    mpi_wall_time: float,
    summary: Dict[str, Any],
    db_path: Path = DB_PATH,
) -> None:
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            UPDATE scan_jobs
            SET status = ?, mpi_executed = ?, mpi_wall_time = ?, completed_at_utc = ?, summary_json = ?
            WHERE scan_id = ?
            """,
            (
                status,
                1 if mpi_executed else 0,
                mpi_wall_time,
                utc_now_iso(),
                json.dumps(summary),
                scan_id,
            ),
        )
        conn.commit()
        # Safe additive migrations for existing SQLite databases
        cols = {row[1] for row in conn.execute("PRAGMA table_info(scan_matches)").fetchall()}
        migrations = {
            "taenet_json": "TEXT",
            "provenance": "TEXT",
            "dhash_similarity": "REAL",
            "color_similarity": "REAL",
            "verified": "INTEGER NOT NULL DEFAULT 1",
            "uploader_report_json": "TEXT",
        }
        for col_name, col_def in migrations.items():
            if col_name not in cols:
                conn.execute(f"ALTER TABLE scan_matches ADD COLUMN {col_name} {col_def}")
        conn.commit()
    finally:
        conn.close()

    append_audit_log(
        owner,
        "SCAN_COMPLETED",
        {
            "scan_id": scan_id,
            "status": status,
            "mpi_executed": mpi_executed,
            "mpi_wall_time": round(mpi_wall_time, 6),
            "matches_found": summary.get("matches_found", 0),
        },
        db_path=db_path,
    )


def insert_scan_match(match: Dict[str, Any], db_path: Path = DB_PATH) -> str:
    match_id = match.get("match_id") or f"MCH-{uuid.uuid4().hex[:10].upper()}"
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO scan_matches (
                match_id, scan_id, source_category, source_url, dataset_id, candidate_path,
                cand_sha256, cand_phash, exact_match, phash_similarity, match_type,
                deepfake_score, deepfake_label, is_uncertain, model_name, threshold_used,
                cuda_device, exif_json, metadata_flags_json, evidence_sha256, taenet_json,
                provenance, dhash_similarity, color_similarity, verified, uploader_report_json, collected_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                match_id,
                match["scan_id"],
                match["source_category"],
                match["source_url"],
                match["dataset_id"],
                match["candidate_path"],
                match["cand_sha256"],
                match["cand_phash"],
                1 if match.get("exact_match") else 0,
                float(match["phash_similarity"]),
                match["match_type"],
                match.get("deepfake_score"),
                match.get("deepfake_label"),
                1 if match.get("is_uncertain") else 0,
                match.get("model_name"),
                match.get("threshold_used"),
                match.get("cuda_device"),
                json.dumps(match.get("exif", {})),
                json.dumps(match.get("metadata_flags", [])),
                match.get("evidence_sha256"),
                json.dumps(match["taenet"]) if match.get("taenet") else None,
                match.get("provenance") or "authorized_dataset",
                match.get("dhash_similarity"),
                match.get("color_similarity"),
                1 if match.get("verified", True) else 0,
                json.dumps(match["uploader_report"]) if match.get("uploader_report") else None,
                match.get("collected_at_utc") or utc_now_iso(),
            ),
        )
        conn.commit()
        # Safe additive migrations for existing SQLite databases
        cols = {row[1] for row in conn.execute("PRAGMA table_info(scan_matches)").fetchall()}
        migrations = {
            "taenet_json": "TEXT",
            "provenance": "TEXT",
            "dhash_similarity": "REAL",
            "color_similarity": "REAL",
            "verified": "INTEGER NOT NULL DEFAULT 1",
            "uploader_report_json": "TEXT",
        }
        for col_name, col_def in migrations.items():
            if col_name not in cols:
                conn.execute(f"ALTER TABLE scan_matches ADD COLUMN {col_name} {col_def}")
        conn.commit()
    finally:
        conn.close()
    return match_id


def get_scan_job(scan_id: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM scan_jobs WHERE scan_id = ?", (scan_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["selected_sources"] = json.loads(d["selected_sources_json"])
        d["unavailable_sources"] = json.loads(d["unavailable_sources_json"])
        d["summary"] = json.loads(d["summary_json"]) if d["summary_json"] else {}
        return d
    finally:
        conn.close()


def list_scan_jobs(owner: str, limit: int = 25, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM scan_jobs WHERE owner = ? ORDER BY started_at_utc DESC LIMIT ?",
            (owner, limit),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["selected_sources"] = json.loads(d["selected_sources_json"])
            d["unavailable_sources"] = json.loads(d["unavailable_sources_json"])
            d["summary"] = json.loads(d["summary_json"]) if d["summary_json"] else {}
            out.append(d)
        return out
    finally:
        conn.close()


def list_scan_matches(scan_id: str, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM scan_matches WHERE scan_id = ? ORDER BY phash_similarity DESC",
            (scan_id,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["exif"] = json.loads(d["exif_json"]) if d["exif_json"] else {}
            d["metadata_flags"] = (
                json.loads(d["metadata_flags_json"]) if d["metadata_flags_json"] else []
            )
            d["taenet"] = json.loads(d["taenet_json"]) if d.get("taenet_json") else None
            d["uploader_report"] = (
                json.loads(d["uploader_report_json"]) if d.get("uploader_report_json") else None
            )
            out.append(d)
        return out
    finally:
        conn.close()


def get_scan_match(match_id: str, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM scan_matches WHERE match_id = ?", (match_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


# --- Browser Extension Web Sightings & Vault Leak Matching ---

def insert_web_sighting(
    owner: str,
    source_category: str,
    page_url: str,
    image_url: str,
    saved_path: str,
    filename: str,
    sha256: str,
    phash: str,
    dhash: str = "",
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    sighting_id = f"WEB-{uuid.uuid4().hex[:10].upper()}"
    ts = utc_now_iso()
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO web_sightings (
                sighting_id, owner, source_category, page_url, image_url,
                saved_path, filename, sha256, phash, dhash, captured_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sighting_id,
                owner,
                source_category,
                page_url,
                image_url,
                saved_path,
                filename,
                sha256,
                phash,
                dhash,
                ts,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return {
        "sighting_id": sighting_id,
        "owner": owner,
        "source_category": source_category,
        "page_url": page_url,
        "image_url": image_url,
        "saved_path": saved_path,
        "filename": filename,
        "sha256": sha256,
        "phash": phash,
        "dhash": dhash,
        "captured_at_utc": ts,
    }


def list_web_sightings(limit: int = 200, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM web_sightings ORDER BY captured_at_utc DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def find_vault_matches_for_sighting(
    owner: str,
    cand_sha256: str,
    cand_phash: str,
    cand_path: Path,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Compare a browser-captured web image against the analyst's encrypted vault."""
    from core.hashing import compute_color_hist, compute_dhash_64, evaluate_match, verify_visual_candidate
    from core.storage import load_decrypted_image_bytes

    vault_imgs = list_vault_images(owner, db_path=db_path)
    hits: List[Dict[str, Any]] = []
    cand_dhash: Optional[str] = None
    cand_hist = None

    for v in vault_imgs:
        ev = evaluate_match(v["sha256"], v["phash"], cand_sha256, cand_phash)
        if not ev["qualifies_for_deepfake"]:
            continue
        if cand_dhash is None:
            cand_dhash = compute_dhash_64(cand_path)
            cand_hist = compute_color_hist(cand_path)
        verified = True
        tier = "exact" if ev["exact_match"] else "high"
        if not ev["exact_match"] and ev["phash_similarity"] < 80.0:
            try:
                raw = load_decrypted_image_bytes(v["encrypted_path"])
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    tmp.write(raw)
                    tmp_path = Path(tmp.name)
                try:
                    ver = verify_visual_candidate(
                        cand_dhash,
                        cand_hist,
                        tmp_path,
                        float(ev["phash_similarity"]),
                        False,
                    )
                    verified = bool(ver["verified"])
                    tier = str(ver["confidence_tier"])
                finally:
                    tmp_path.unlink(missing_ok=True)
            except Exception:
                verified = True
                tier = "moderate"
        if verified:
            hits.append(
                {
                    "image_id": v["image_id"],
                    "filename": v["original_filename"],
                    "phash_similarity": ev["phash_similarity"],
                    "match_type": ev["match_type"],
                    "confidence_tier": tier,
                }
            )
    hits.sort(key=lambda x: -float(x["phash_similarity"]))
    return hits


# --- NCCIA Simulated Reporting ---

def record_nccia_report(
    scan_id: str,
    actor: str,
    consent_confirmed: bool,
    package_path: str,
    payload: Dict[str, Any],
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    if not consent_confirmed:
        raise ValueError("Explicit user review and consent checkbox is required before NCCIA handoff.")
    report_id = f"NCCIA-SIM-{uuid.uuid4().hex[:8].upper()}"
    ts = utc_now_iso()
    status = "SIMULATED_SUBMITTED"
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO nccia_reports (
                report_id, scan_id, actor, consent_confirmed, consent_timestamp_utc,
                status, package_path, payload_json
            ) VALUES (?, ?, ?, 1, ?, ?, ?, ?)
            """,
            (report_id, scan_id, actor, ts, status, package_path, json.dumps(payload)),
        )
        conn.commit()
        # Safe additive migrations for existing SQLite databases
        cols = {row[1] for row in conn.execute("PRAGMA table_info(scan_matches)").fetchall()}
        migrations = {
            "taenet_json": "TEXT",
            "provenance": "TEXT",
            "dhash_similarity": "REAL",
            "color_similarity": "REAL",
            "verified": "INTEGER NOT NULL DEFAULT 1",
            "uploader_report_json": "TEXT",
        }
        for col_name, col_def in migrations.items():
            if col_name not in cols:
                conn.execute(f"ALTER TABLE scan_matches ADD COLUMN {col_name} {col_def}")
        conn.commit()
    finally:
        conn.close()

    append_audit_log(
        actor,
        "NCCIA_SIMULATED_REPORT_FILED",
        {
            "report_id": report_id,
            "scan_id": scan_id,
            "consent_confirmed": True,
            "package_path": package_path,
            "mode": "SIMULATED_ONLY",
        },
        db_path=db_path,
    )
    return {
        "report_id": report_id,
        "scan_id": scan_id,
        "actor": actor,
        "consent_confirmed": True,
        "consent_timestamp_utc": ts,
        "status": status,
        "package_path": package_path,
    }


def list_nccia_reports(scan_id: str, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM nccia_reports WHERE scan_id = ? ORDER BY consent_timestamp_utc DESC",
            (scan_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
