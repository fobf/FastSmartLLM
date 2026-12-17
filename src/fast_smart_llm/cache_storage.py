"""SQLite WAL connection, integrity verification, quarantine, and pruning helpers."""
from __future__ import annotations

import logging
import os
import sqlite3
import time
from typing import Callable

logger = logging.getLogger(__name__)


def check_integrity(conn: sqlite3.Connection) -> bool:
    """Runs SQLite PRAGMA integrity_check on an open connection."""
    try:
        cursor = conn.cursor()
        cursor.execute("PRAGMA integrity_check;")
        row = cursor.fetchone()
        return bool(row and row[0] == "ok")
    except Exception:
        return False


def quarantine_and_reset(
    db_path: str,
    reason: str,
    set_degraded: Callable[[str], None],
) -> None:
    """Moves corrupt DB files aside and marks the cache instance degraded."""
    set_degraded(f"Quarantined DB: {reason}")
    corrupt_path = f"{db_path}.corrupted.{int(time.time())}"
    logger.warning(
        f"[Cache] Integrity failure ({reason}). Quarantining DB to {corrupt_path}"
    )
    try:
        if os.path.exists(db_path):
            os.replace(db_path, corrupt_path)
        for suffix in ("-wal", "-shm"):
            p = db_path + suffix
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError as exc:
                    logger.debug("Failed to remove WAL/SHM file %s: %s", p, exc)
    except OSError as e:
        logger.error(f"[Cache] Failed to quarantine corrupt DB: {e}", exc_info=True)


def apply_schema(conn: sqlite3.Connection) -> None:
    """Creates or migrates the response_cache SQLite table and indexes."""
    conn.execute(
        """
    CREATE TABLE IF NOT EXISTS response_cache (
        cache_key TEXT PRIMARY KEY,
        response TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        created_at REAL NOT NULL,
        expires_at REAL NOT NULL,
        hits INTEGER DEFAULT 1,
        last_accessed_at REAL DEFAULT 0
    );
    """
    )
    cols = {
        row[1] for row in conn.execute("PRAGMA table_info(response_cache);").fetchall()
    }
    if "last_accessed_at" not in cols:
        conn.execute(
            "ALTER TABLE response_cache ADD COLUMN last_accessed_at REAL DEFAULT 0;"
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_response_cache_expires ON response_cache(expires_at);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_response_cache_created ON response_cache(created_at);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_response_cache_lru ON response_cache(last_accessed_at, hits, created_at);"
    )


def get_total_size_bytes(db_path: str) -> int:
    """Computes total bytes across main DB, WAL, and SHM files."""
    total = 0
    for suffix in ("", "-wal", "-shm"):
        p = db_path + suffix
        if os.path.exists(p):
            try:
                total += os.path.getsize(p)
            except OSError as exc:
                logger.debug("Failed to stat cache file %s: %s", p, exc)
    return total


def prune_connection(
    conn: sqlite3.Connection,
    *,
    now: float,
    max_rows: int,
    max_size_bytes: int,
    is_memory: bool,
    db_path: str,
) -> int:
    """Deletes expired entries, enforces max_rows LRU cap, and trims disk DB size."""
    pruned = 0
    conn.execute("BEGIN IMMEDIATE;")
    cur = conn.execute("DELETE FROM response_cache WHERE expires_at <= ?;", (now,))
    pruned += cur.rowcount

    cur = conn.execute("SELECT COUNT(*) FROM response_cache;")
    row_count = cur.fetchone()[0]
    if row_count > max_rows:
        excess = row_count - max_rows
        conn.execute(
            """
            DELETE FROM response_cache WHERE cache_key IN (
                SELECT cache_key FROM response_cache ORDER BY last_accessed_at ASC, hits ASC, created_at ASC LIMIT ?
            );
            """,
            (excess,),
        )
        pruned += excess

    conn.execute("COMMIT;")

    if not is_memory and max_size_bytes > 0:
        if pruned > 0 and get_total_size_bytes(db_path) > max_size_bytes:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            conn.execute("VACUUM;")
        while get_total_size_bytes(db_path) > max_size_bytes:
            cur = conn.execute("SELECT COUNT(*) FROM response_cache;")
            remaining = cur.fetchone()[0]
            if remaining == 0:
                break
            evict_n = max(1, remaining // 5)
            conn.execute("BEGIN IMMEDIATE;")
            cur = conn.execute(
                """
                DELETE FROM response_cache WHERE cache_key IN (
                    SELECT cache_key FROM response_cache ORDER BY last_accessed_at ASC, hits ASC, created_at ASC LIMIT ?
                );
                """,
                (evict_n,),
            )
            pruned += cur.rowcount
            conn.execute("COMMIT;")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            conn.execute("VACUUM;")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    return pruned
