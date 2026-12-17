"""Tests for SQLite WAL ResponseCache with Async Single-Writer Queue.
"""
import asyncio
import os
import shutil
import tempfile
import time
import pytest
from fast_smart_llm.cache import (
    ResponseCache,
    atomic_write,
    canonical_cache_key,
)


@pytest.fixture
def temp_cache_dir():
    d = tempfile.mkdtemp(prefix="fast_smart_cache_test_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_atomic_write(temp_cache_dir):
    target = os.path.join(temp_cache_dir, "test_file.txt")
    data = b"Hello atomic Windows safety!"
    atomic_write(target, data)

    assert os.path.exists(target)
    with open(target, "rb") as f:
        assert f.read() == data


def test_canonical_cache_key():
    key1 = canonical_cache_key("What is 2+2?", model="gemini-flash")
    key2 = canonical_cache_key("What is 2+2?", model="gemini-flash")
    assert key1 == key2

    # Different model -> different key
    key3 = canonical_cache_key("What is 2+2?", model="cerebras-llama")
    assert key1 != key3

    # Schema changes -> different key
    key4 = canonical_cache_key(
        "What is 2+2?", model="gemini-flash", schema={"type": "object"}
    )
    assert key1 != key4

    # Secret scrubbing in cache key prevents credential leakage into keys
    key_secret1 = canonical_cache_key(
        "Key " + "sk-" + "1234567890abcdef1234567890", model="gemini-flash"
    )
    key_secret2 = canonical_cache_key(
        "Key " + "sk-" + "9999999999abcdef9999999999", model="gemini-flash"
    )
    # Both scrubbed to [REDACTED_SECRET], so identical keys!
    assert key_secret1 == key_secret2


def test_cache_sync_crud(temp_cache_dir):
    db_path = os.path.join(temp_cache_dir, "cache.db")
    cache = ResponseCache(db_path=db_path, default_ttl_sec=3600)

    key = "test_key_123"
    assert cache.get(key) is None
    assert cache.misses_count == 1

    payload = {"result": "success", "tokens": 42}
    success = cache.sync_set(key, payload, provider="groq", model="llama")
    assert success is True

    cached = cache.get(key)
    assert cached == payload
    assert cache.hits_count == 1

    telem = cache.get_telemetry()
    assert telem["hits"] == 1
    assert telem["misses"] == 1
    assert telem["hit_rate_pct"] == 50.0

    cache.close()


@pytest.mark.asyncio
async def test_cache_async_single_writer(temp_cache_dir):
    db_path = os.path.join(temp_cache_dir, "async_cache.db")
    cache = ResponseCache(db_path=db_path, default_ttl_sec=3600)
    await cache.start_writer()

    key = "async_test_key"
    payload = {"content": "Async single-writer content"}

    # Enqueue write
    await cache.enqueue_set(key, payload, provider="cerebras", model="llama")

    # Immediate get hits in-memory pending write without waiting for DB flush!
    immediate_read = cache.get(key)
    assert immediate_read == payload

    # Allow worker loop to persist to SQLite
    await asyncio.sleep(0.15)

    # Now verify from DB directly
    db_read = cache.get(key)
    assert db_read == payload

    await cache.aclose()


@pytest.mark.asyncio
async def test_cache_high_concurrency(temp_cache_dir):
    db_path = os.path.join(temp_cache_dir, "concurrency_cache.db")
    cache = ResponseCache(db_path=db_path, default_ttl_sec=3600)
    await cache.start_writer()

    # Launch 50 concurrent writes and reads
    async def worker(idx: int):
        k = f"key_{idx}"
        val = {"idx": idx, "data": f"content_{idx}"}
        await cache.enqueue_set(k, val)
        # Read back
        res = cache.get(k)
        assert res is not None
        assert res["idx"] == idx

    tasks = [asyncio.create_task(worker(i)) for i in range(50)]
    await asyncio.gather(*tasks)

    # Let batch processor flush
    await asyncio.sleep(0.25)

    for i in range(50):
        val = cache.get(f"key_{i}")
        assert val is not None
        assert val["idx"] == i

    await cache.aclose()


def test_cache_ttl_and_pruning(temp_cache_dir):
    db_path = os.path.join(temp_cache_dir, "ttl_cache.db")
    cache = ResponseCache(db_path=db_path, default_ttl_sec=1)

    key = "short_lived_key"
    cache.sync_set(key, {"temp": "data"}, ttl_sec=1)

    assert cache.get(key) is not None

    # Wait for TTL expiry
    time.sleep(1.1)

    # Expired entry returns None
    assert cache.get(key) is None

    # Sync prune removes expired rows
    cache.sync_set("another_key", {"data": 1}, ttl_sec=1)
    time.sleep(1.1)
    pruned = cache.sync_prune()
    assert pruned >= 1

    cache.close()


def test_cache_corrupt_quarantine(temp_cache_dir):
    db_path = os.path.join(temp_cache_dir, "corrupt_test.db")
    # Write garbage file as DB
    with open(db_path, "wb") as f:
        f.write(b"GARBAGE_HEADER_DATA_CORRUPTION_TEST")

    # Cache should detect corrupt header, quarantine corrupt file, and initialize clean DB
    cache = ResponseCache(db_path=db_path)
    assert cache.is_degraded is True
    # Verify write and read work on the newly initialized DB
    cache.sync_set("key", {"ok": True})
    assert cache.get("key") == {"ok": True}

    cache.close()


def test_cache_plain_string_storage_and_retrieval(temp_cache_dir):
    db_path = os.path.join(temp_cache_dir, "plain_str_cache.db")
    cache = ResponseCache(db_path=db_path)

    # 1. Plain text string in sync_set
    cache.sync_set("key_str", "Just plain markdown text: # Hello World!")
    res = cache.get("key_str")
    assert res == "Just plain markdown text: # Hello World!"

    cache.close()


@pytest.mark.asyncio
async def test_cache_plain_string_async_enqueue(temp_cache_dir):
    db_path = os.path.join(temp_cache_dir, "async_plain_str.db")
    cache = ResponseCache(db_path=db_path)
    await cache.start_writer()

    # 2. Plain text string in enqueue_set
    plain_text = "Async plain text completion without JSON."
    await cache.enqueue_set("k_async", plain_text)

    # Immediate read from pending writes
    res_immediate = cache.get("k_async")
    assert res_immediate == plain_text

    # Read after flush
    await asyncio.sleep(0.15)
    res_db = cache.get("k_async")
    assert res_db == plain_text

    await cache.aclose()


def test_canonical_cache_key_with_pydantic_model_and_tool_registry():
    from pydantic import BaseModel, Field
    from fast_smart_llm.tools import FastSmartToolRegistry, tool

    class SampleSchema(BaseModel):
        field_a: str = Field(description="Sample")
        count: int

    reg = FastSmartToolRegistry()

    @tool
    def sample_tool(query: str) -> str:
        """Sample tool for testing."""
        return query

    reg.register(sample_tool)

    # 1. Pydantic BaseModel class
    key_class = canonical_cache_key("test prompt", schema=SampleSchema)
    assert isinstance(key_class, str) and len(key_class) == 64

    # 2. Pydantic BaseModel instance
    instance = SampleSchema(field_a="val", count=10)
    key_inst = canonical_cache_key("test prompt", schema=instance)
    assert key_inst == key_class

    # 3. Tool registry in tools argument
    key_tools = canonical_cache_key("test prompt", tools=reg)
    assert isinstance(key_tools, str) and len(key_tools) == 64

    # Different tools produce different key
    reg2 = FastSmartToolRegistry()
    key_tools2 = canonical_cache_key("test prompt", tools=reg2)
    assert key_tools != key_tools2


def test_cache_memory_database():
    cache = ResponseCache(db_path=":memory:")
    cache.sync_set("mem_key", {"status": "ok"})
    assert cache.get("mem_key") == {"status": "ok"}
    cache.close()


@pytest.mark.asyncio
async def test_cache_aclose_drains_queue(temp_cache_dir):
    db_path = os.path.join(temp_cache_dir, "drain_cache.db")
    cache = ResponseCache(db_path=db_path)
    await cache.start_writer()

    for i in range(10):
        await cache.enqueue_set(f"drain_key_{i}", f"val_{i}")

    # Immediately close without sleeping: aclose should drain queue before shutdown
    await cache.aclose()

    # Verify from DB in new connection
    cache2 = ResponseCache(db_path=db_path)
    for i in range(10):
        val = cache2.get(f"drain_key_{i}")
        assert val == f"val_{i}"
    cache2.close()


def test_cache_literal_json_null_not_treated_as_miss(temp_cache_dir):
    db_path = os.path.join(temp_cache_dir, "null_cache.db")
    cache = ResponseCache(db_path=db_path)
    cache.sync_set("null_key", "null")
    val = cache.get("null_key")
    assert val == "null"
    assert cache.hits_count == 1
    assert cache.misses_count == 0
    cache.close()


def test_cache_concurrent_threads_get_and_set_safe(temp_cache_dir):
    import concurrent.futures

    db_path = os.path.join(temp_cache_dir, "thread_cache.db")
    cache = ResponseCache(db_path=db_path)
    cache.sync_set("shared_key", {"ok": True})

    def worker(i: int) -> None:
        if i % 2 == 0:
            assert cache.get("shared_key") == {"ok": True}
        else:
            assert cache.sync_set(f"k_{i}", {"i": i}) is True

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker, i) for i in range(40)]
        for f in futures:
            f.result()

    assert cache.is_degraded is False
    cache.close()
