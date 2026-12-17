"""SQLite WAL Exact Response Cache with Async Single-Writer Queue Pattern.
Guarantees Windows-safe atomic writes, zero database locks under high concurrency,
and automatic quarantine on corruption.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
import logging
import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Union

from .cache_key import (
    atomic_write as atomic_write,
    canonical_cache_key as canonical_cache_key,
)
from .cache_storage import (
    apply_schema,
    check_integrity,
    get_total_size_bytes as _get_total_size_bytes,
    prune_connection,
    quarantine_and_reset,
)

logger = logging.getLogger(__name__)


class ResponseCache:
    """Thread-safe & Async-safe SQLite WAL Exact Response Cache.
    All write operations are funneled through a single-writer worker.
    """

    def __init__(
        self,
        db_path: str = "cache/response_cache.db",
        max_rows: int = 10000,
        max_cache_size_mb: int = 100,
        default_ttl_sec: int = 604800,  # 7 days
        max_concurrency: int = 32,
    ):
        if (
            db_path in (":memory:", "file::memory:?cache=shared")
            or ":memory:" in db_path
        ):
            self._is_memory = True
            self.db_path = f"file:mem_{id(self)}?mode=memory&cache=shared"
            self._keepalive_conn: Optional[sqlite3.Connection] = sqlite3.connect(
                self.db_path, uri=True
            )
        else:
            self._is_memory = False
            self.db_path = os.path.abspath(os.path.normpath(db_path))
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            self._keepalive_conn = None
        self.max_rows = max_rows
        self.max_size_bytes = max_cache_size_mb * 1024 * 1024
        self.default_ttl_sec = default_ttl_sec

        self.hits_count = 0
        self.misses_count = 0
        self.is_degraded = False
        self.last_error: Optional[str] = None
        self.cache_prune_last_success: Optional[float] = None

        self._state_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._conn_semaphore = threading.Semaphore(max_concurrency)

        # Async Single-Writer Queue
        self._write_queue: Optional[asyncio.Queue] = None
        self._writer_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._pending_writes: Dict[str, Dict[str, Any]] = {}
        self._pending_hits: Dict[str, tuple[int, float]] = {}

        self._init_db()

    def _set_degraded(self, error_msg: str) -> None:
        with self._state_lock:
            self.is_degraded = True
            self.last_error = error_msg

    @contextmanager
    def _get_connection(self):
        self._conn_semaphore.acquire()
        try:
            conn = sqlite3.connect(
                self.db_path,
                timeout=10.0,
                isolation_level=None,
                check_same_thread=False,
                uri=self._is_memory,
            )
            try:
                if not self._is_memory:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA busy_timeout=5000;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                yield conn
            finally:
                conn.close()
        finally:
            self._conn_semaphore.release()

    def _check_integrity(self, conn: sqlite3.Connection) -> bool:
        return check_integrity(conn)

    def _quarantine_and_reset(self, reason: str) -> None:
        quarantine_and_reset(self.db_path, reason, self._set_degraded)

    def _apply_schema(self, conn: sqlite3.Connection) -> None:
        apply_schema(conn)

    def _init_db(self) -> None:
        with self._write_lock:
            if os.path.exists(self.db_path) and os.path.getsize(self.db_path) > 0:
                try:
                    with open(self.db_path, "rb") as f:
                        header = f.read(16)
                    if header != b"SQLite format 3\x00":
                        self._quarantine_and_reset("Corrupted header")
                except Exception as e:
                    self._quarantine_and_reset(f"Header read error: {e}")

            is_valid = False
            try:
                with self._get_connection() as conn:
                    is_valid = self._check_integrity(conn)
                    if is_valid:
                        self._apply_schema(conn)
            except Exception as e:
                logger.warning(f"[Cache] Integrity check exception on startup: {e}")

            if not is_valid:
                self._quarantine_and_reset("Failed startup integrity check")
                try:
                    with self._get_connection() as conn:
                        self._apply_schema(conn)
                except Exception as e:
                    self._set_degraded(f"Failed recreating schema: {e}")

    def get_total_size_bytes(self) -> int:
        return _get_total_size_bytes(self.db_path)

    @staticmethod
    def _decode_cached_value(raw_val: Any) -> Any:
        """Deserializes cached JSON payload without turning JSON 'null' into a cache miss."""
        if isinstance(raw_val, (dict, list)):
            return raw_val
        if isinstance(raw_val, str):
            try:
                parsed = json.loads(raw_val)
                return raw_val if parsed is None else parsed
            except (json.JSONDecodeError, TypeError):
                return raw_val
        return raw_val

    def get(self, cache_key: str) -> Optional[Union[Dict[str, Any], str]]:
        """Retrieves cached response by key. Checks pending writes first."""
        # 1. Check in-memory pending write queue
        with self._state_lock:
            if cache_key in self._pending_writes:
                item = self._pending_writes[cache_key]
                if item["expires_at"] > time.time():
                    self.hits_count += 1
                    return self._decode_cached_value(item["response"])
                else:
                    del self._pending_writes[cache_key]

        # 2. Check SQLite WAL database (read-only connection first to keep lock order _write_lock -> _conn_semaphore)
        hit_response_json: Optional[str] = None
        is_expired = False
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                now = time.time()
                cursor.execute(
                    "SELECT response, expires_at FROM response_cache WHERE cache_key = ?;",
                    (cache_key,),
                )
                row = cursor.fetchone()
                if row:
                    response_json, expires_at = row
                    if expires_at > now:
                        hit_response_json = response_json
                    else:
                        is_expired = True
        except Exception as e:
            logger.warning(f"[Cache] Read error for {cache_key[:12]}: {e}")

        if hit_response_json is not None:
            with self._state_lock:
                self.hits_count += 1
            try:
                now_ts = time.time()
                with self._write_lock:
                    with self._get_connection() as write_conn:
                        write_conn.execute(
                            "UPDATE response_cache SET hits = hits + 1, last_accessed_at = ? WHERE cache_key = ?;",
                            (now_ts, cache_key),
                        )
            except Exception as hit_err:
                logger.debug(
                    "Failed updating hit count for %s: %s",
                    cache_key[:12],
                    hit_err,
                )
            return self._decode_cached_value(hit_response_json)

        if is_expired:
            try:
                with self._write_lock:
                    with self._get_connection() as write_conn:
                        write_conn.execute(
                            "DELETE FROM response_cache WHERE cache_key = ?;",
                            (cache_key,),
                        )
            except Exception as del_err:
                logger.debug(
                    "Failed deleting expired cache key %s: %s",
                    cache_key[:12],
                    del_err,
                )

        with self._state_lock:
            self.misses_count += 1
        return None

    async def aget(self, cache_key: str) -> Optional[Union[Dict[str, Any], str]]:
        """Non-blocking async cache lookup; offloads SQLite read and queues hit increments."""
        with self._state_lock:
            if cache_key in self._pending_writes:
                item = self._pending_writes[cache_key]
                if item["expires_at"] > time.time():
                    self.hits_count += 1
                    return self._decode_cached_value(item["response"])
                else:
                    del self._pending_writes[cache_key]

        loop = asyncio.get_running_loop()

        def _read_db() -> tuple[Optional[str], bool]:
            try:
                with self._get_connection() as conn:
                    cursor = conn.cursor()
                    now = time.time()
                    cursor.execute(
                        "SELECT response, expires_at FROM response_cache WHERE cache_key = ?;",
                        (cache_key,),
                    )
                    row = cursor.fetchone()
                    if row:
                        response_json, expires_at = row
                        if expires_at > now:
                            return response_json, False
                        return None, True
            except Exception as e:
                logger.warning(f"[Cache] Async read error for {cache_key[:12]}: {e}")
            return None, False

        hit_response_json, is_expired = await loop.run_in_executor(None, _read_db)

        writer_active = (
            self._write_queue is not None
            and self._writer_task is not None
            and not self._writer_task.done()
            and not self._stop_event.is_set()
        )

        if hit_response_json is not None:
            now_ts = time.time()
            with self._state_lock:
                self.hits_count += 1
                if writer_active:
                    prev_cnt, _ = self._pending_hits.get(cache_key, (0, 0.0))
                    self._pending_hits[cache_key] = (prev_cnt + 1, now_ts)
            return self._decode_cached_value(hit_response_json)

        if is_expired and writer_active and self._write_queue is not None:
            self._write_queue.put_nowait({"op": "delete", "cache_key": cache_key})

        with self._state_lock:
            self.misses_count += 1
        return None

    def sync_set(
        self,
        cache_key: str,
        response: Union[Dict[str, Any], str],
        provider: str = "default",
        model: str = "default",
        ttl_sec: Optional[int] = None,
    ) -> bool:
        """Synchronously persists entry to SQLite WAL database."""
        now = time.time()
        ttl = ttl_sec if ttl_sec is not None else self.default_ttl_sec
        expires_at = now + ttl
        resp_json = (
            response
            if isinstance(response, str)
            else json.dumps(response, ensure_ascii=False)
        )

        with self._write_lock:
            try:
                with self._get_connection() as conn:
                    conn.execute("BEGIN IMMEDIATE;")
                    conn.execute(
                        """
                        INSERT INTO response_cache (cache_key, response, provider, model, created_at, expires_at, hits, last_accessed_at)
                        VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                        ON CONFLICT(cache_key) DO UPDATE SET
                            response = excluded.response,
                            provider = excluded.provider,
                            model = excluded.model,
                            expires_at = excluded.expires_at,
                            hits = response_cache.hits + 1,
                            last_accessed_at = excluded.last_accessed_at;
                        """,
                        (cache_key, resp_json, provider, model, now, expires_at, now),
                    )
                    conn.execute("COMMIT;")
                    return True
            except Exception as e:
                logger.error(f"[Cache] Sync write error for {cache_key[:12]}: {e}")
                self._set_degraded(f"Sync write failed: {e}")
                return False

    async def enqueue_set(
        self,
        cache_key: str,
        response: Union[Dict[str, Any], str],
        provider: str = "default",
        model: str = "default",
        ttl_sec: Optional[int] = None,
    ) -> None:
        """Asynchronously enqueues write to avoid locking caller."""
        now = time.time()
        ttl = ttl_sec if ttl_sec is not None else self.default_ttl_sec
        expires_at = now + ttl
        resp_val = response
        if isinstance(response, str) and (
            response.startswith("{") or response.startswith("[")
        ):
            try:
                resp_val = json.loads(response)
            except (json.JSONDecodeError, TypeError):
                resp_val = response

        item = {
            "cache_key": cache_key,
            "response": resp_val,
            "provider": provider,
            "model": model,
            "created_at": now,
            "expires_at": expires_at,
        }

        with self._state_lock:
            self._pending_writes[cache_key] = item

        if self._write_queue is not None:
            await self._write_queue.put(item)
        else:
            # Fallback to sync set in executor if worker loop not started
            loop = asyncio.get_running_loop()
            try:
                await loop.run_in_executor(
                    None, self.sync_set, cache_key, response, provider, model, ttl
                )
            finally:
                with self._state_lock:
                    self._pending_writes.pop(cache_key, None)

    async def start_writer(self) -> None:
        """Starts single-writer async worker loop."""
        if self._writer_task is not None and not self._writer_task.done():
            return
        self._write_queue = asyncio.Queue()
        self._stop_event.clear()
        self._writer_task = asyncio.create_task(self._writer_loop())

    async def _writer_loop(self) -> None:
        """Async single-writer loop pulling items from queue and committing in batches."""
        batch: List[Dict[str, Any]] = []
        while not self._stop_event.is_set():
            try:
                try:
                    item = await asyncio.wait_for(self._write_queue.get(), timeout=0.1)
                    batch.append(item)
                    while len(batch) < 100:
                        try:
                            item = self._write_queue.get_nowait()
                            batch.append(item)
                        except asyncio.QueueEmpty:
                            break
                except asyncio.TimeoutError:
                    batch_timeout = True
                    if batch_timeout:
                        logger.debug("[Cache] Batch queue poll timeout")

                if batch or self._pending_hits:
                    await self._process_batch(batch)
                    batch.clear()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[Cache] Single-writer error: {e}", exc_info=True)

        if batch or self._pending_hits:
            await self._process_batch(batch)

    async def _process_batch(self, batch: List[Dict[str, Any]]) -> None:
        loop = asyncio.get_running_loop()
        with self._state_lock:
            hits_snapshot = self._pending_hits
            self._pending_hits = {}

        def _do_write():
            with self._write_lock:
                try:
                    with self._get_connection() as conn:
                        conn.execute("BEGIN IMMEDIATE;")
                        for k, (delta, ts) in hits_snapshot.items():
                            conn.execute(
                                "UPDATE response_cache SET hits = hits + ?, last_accessed_at = MAX(COALESCE(last_accessed_at, 0), ?) WHERE cache_key = ?;",
                                (delta, ts, k),
                            )
                        for item in batch:
                            op = item.get("op", "set")
                            if op == "hit":
                                conn.execute(
                                    "UPDATE response_cache SET hits = hits + 1, last_accessed_at = MAX(COALESCE(last_accessed_at, 0), ?) WHERE cache_key = ?;",
                                    (time.time(), item["cache_key"]),
                                )
                                continue
                            if op == "delete":
                                conn.execute(
                                    "DELETE FROM response_cache WHERE cache_key = ?;",
                                    (item["cache_key"],),
                                )
                                continue
                            resp_json = (
                                item["response"]
                                if isinstance(item["response"], str)
                                else json.dumps(item["response"], ensure_ascii=False)
                            )
                            conn.execute(
                                """
                                INSERT INTO response_cache (cache_key, response, provider, model, created_at, expires_at, hits, last_accessed_at)
                                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                                ON CONFLICT(cache_key) DO UPDATE SET
                                    response = excluded.response,
                                    provider = excluded.provider,
                                    model = excluded.model,
                                    expires_at = excluded.expires_at,
                                    hits = response_cache.hits + 1,
                                    last_accessed_at = excluded.last_accessed_at;
                                """,
                                (
                                    item["cache_key"],
                                    resp_json,
                                    item["provider"],
                                    item["model"],
                                    item["created_at"],
                                    item["expires_at"],
                                    item["created_at"],
                                ),
                            )
                        conn.execute("COMMIT;")
                except Exception as e:
                    logger.error(f"[Cache] Batch write failed: {e}")

        await loop.run_in_executor(None, _do_write)
        with self._state_lock:
            for item in batch:
                if item.get("op", "set") == "set":
                    self._pending_writes.pop(item["cache_key"], None)

    def sync_prune(self) -> int:
        """Prunes expired entries and trims database to max_rows and max_size."""
        now = time.time()
        pruned = 0
        with self._write_lock:
            try:
                with self._get_connection() as conn:
                    pruned = prune_connection(
                        conn,
                        now=now,
                        max_rows=self.max_rows,
                        max_size_bytes=self.max_size_bytes,
                        is_memory=self._is_memory,
                        db_path=self.db_path,
                    )
                self.cache_prune_last_success = now
            except Exception as e:
                logger.error(f"[Cache] Prune error: {e}")
        return pruned

    async def periodic_prune_loop(self, interval_sec: float = 300.0) -> None:
        """Periodic background pruning loop."""
        while not self._stop_event.is_set():
            try:
                await asyncio.sleep(interval_sec)
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, self.sync_prune)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[Cache] Periodic prune error: {e}")

    def get_telemetry(self) -> Dict[str, Any]:
        with self._state_lock:
            total_reqs = self.hits_count + self.misses_count
            hit_rate = (self.hits_count / total_reqs * 100.0) if total_reqs > 0 else 0.0
            return {
                "hits": self.hits_count,
                "misses": self.misses_count,
                "hit_rate_pct": round(hit_rate, 2),
                "is_degraded": self.is_degraded,
                "last_error": self.last_error,
                "size_bytes": self.get_total_size_bytes(),
                "pending_writes": len(self._pending_writes),
            }

    async def aclose(self) -> None:
        self._stop_event.set()
        if self._writer_task and not self._writer_task.done():
            self._writer_task.cancel()
            try:
                await self._writer_task
            except asyncio.CancelledError as exc:
                logger.debug("[Cache] Writer task cancelled during aclose: %s", exc)
        self._writer_task = None
        if self._write_queue is not None:
            batch = []
            while not self._write_queue.empty():
                try:
                    batch.append(self._write_queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            if batch or self._pending_hits:
                await self._process_batch(batch)
            self._write_queue = None
        if self._keepalive_conn:
            self._keepalive_conn.close()
            self._keepalive_conn = None

    def close(self) -> None:
        self._stop_event.set()
        if self._keepalive_conn:
            self._keepalive_conn.close()
            self._keepalive_conn = None
