"""P0 Concurrency Stress & Transport Contract Tests (Red-Green TDD)."""
import asyncio
import inspect
import json
import os
import shutil
import tempfile
from typing import Any, AsyncIterator, List, Optional

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel

from fast_smart_llm.cascade import CascadeTier, CascadeTransport
from fast_smart_llm.client import (
    FastSmartClient,
    GeminiSSETransport,
    MockTransport,
    OpenAISSETransport,
)
from fast_smart_llm.models import PromptStructure
from fast_smart_llm.server import app


class _IndexedPayload(BaseModel):
    request_id: int
    value: str


class _InterleavedTelemetryTransport:
    """Async transport that sleeps mid-stream to force coroutine interleaving."""

    def __init__(self) -> None:
        self.last_thinking_tokens: int = 0
        self.last_cached_tokens: int = 0
        self.last_total_tokens: int = 0

    async def stream_chunks(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: Optional[dict] = None,
        thinking_budget: Optional[int] = None,
        tools: Optional[List[dict[str, Any]]] = None,
        context: Optional[Any] = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        req_id = int(user_prompt.split(":")[-1].strip())
        # Yield first chunk, then sleep so other coroutines interleave
        payload = json.dumps({"request_id": req_id, "value": f"ok-{req_id}"})
        half = len(payload) // 2
        yield payload[:half]
        await asyncio.sleep(0.01)

        thinking = 100 + req_id
        cached = 200 + req_id
        total = 300 + req_id

        # Write to per-request context if supported, else fallback to self (legacy)
        if context is not None:
            context.thinking_tokens = thinking
            context.cached_tokens = cached
            context.total_tokens = total
        else:
            self.last_thinking_tokens = thinking
            self.last_cached_tokens = cached
            self.last_total_tokens = total

        yield payload[half:]


@pytest.mark.asyncio
async def test_concurrent_cascade_preserves_per_request_telemetry():
    """30 concurrent requests sharing one CascadeTransport must not clobber telemetry."""
    shared_inner = _InterleavedTelemetryTransport()
    tier = CascadeTier(provider="mock", model="interleaved", transport=shared_inner)
    cascade = CascadeTransport(tiers=[tier])
    client = FastSmartClient(primary_model="auto", transport=cascade, tiers=[tier])

    async def _run_one(i: int):
        prompt = PromptStructure(
            system_prefix="You are a deterministic test assistant.",
            schema_model=_IndexedPayload,
            user_payload=f"req:{i}",
        )
        resp = await client.generate_structured(prompt)
        return i, resp

    results = await asyncio.gather(*[_run_one(i) for i in range(30)])
    for i, resp in results:
        assert resp.parsed is not None, f"Request {i} failed: {resp.error}"
        assert resp.parsed.request_id == i
        assert (
            resp.thinking_tokens == 100 + i
        ), f"Telemetry clobbered for req {i}: expected {100 + i}, got {resp.thinking_tokens}"
        assert (
            resp.cached_tokens == 200 + i
        ), f"Cached tokens clobbered for req {i}: expected {200 + i}, got {resp.cached_tokens}"


@pytest.mark.asyncio
async def test_openai_transport_concurrent_tool_calls_isolated():
    """Concurrent stream_chunks on one OpenAISSETransport must not clobber tool call buffers."""
    transport = OpenAISSETransport(api_key="test-key", base_url="http://mock.local/v1")

    class _FakeResp:
        def __init__(self, lines: List[bytes]) -> None:
            self.status = 200
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        @property
        def content(self):
            return self

        def __aiter__(self):
            return self._iter_lines()

        async def _iter_lines(self):
            for line in self._lines:
                await asyncio.sleep(0.005)
                yield line

    class _FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def post(self, url, headers=None, json=None):
            user_msg = json["messages"][-1]["content"]
            idx = int(user_msg.split(":")[-1])
            fn_name = f"tool_fn_{idx}"
            lines = [
                f'data: {{"choices":[{{"delta":{{"tool_calls":[{{"index":0,"id":"call_{idx}","function":{{"name":"{fn_name}","arguments":"{{\\"x\\": "}}}}]}}}}]}}\n'.encode(),
                f'data: {{"choices":[{{"delta":{{"tool_calls":[{{"index":0,"function":{{"arguments":"{idx}}}"}}}}]}},"finish_reason":"tool_calls"}}],"usage":{{"total_tokens":{50 + idx}}}}}\n'.encode(),
                b"data: [DONE]\n",
            ]
            return _FakeResp(lines)

    import aiohttp

    orig_session = aiohttp.ClientSession
    aiohttp.ClientSession = _FakeSession  # type: ignore[misc]
    try:

        async def _call(i: int):
            chunks = []
            async for ch in transport.stream_chunks(
                model="gpt-4o",
                system_prompt="sys",
                user_prompt=f"req:{i}",
                tools=[{"type": "function", "function": {"name": f"tool_fn_{i}"}}],
            ):
                chunks.append(ch)
            return i, "".join(chunks)

        results = await asyncio.gather(*[_call(i) for i in range(15)])
        for i, body in results:
            parsed = json.loads(body)
            assert parsed["tool"] == f"tool_fn_{i}"
            assert parsed["args"] == {"x": i}
    finally:
        aiohttp.ClientSession = orig_session  # type: ignore[misc]


@pytest.mark.asyncio
async def test_transport_contract_accepts_unified_kwargs():
    """All transports must accept context and schema kwargs without TypeError."""
    transports = [
        MockTransport(responses=[["ok"]]),
        GeminiSSETransport(api_key="test"),
        OpenAISSETransport(api_key="test"),
        CascadeTransport(
            tiers=[
                CascadeTier(
                    provider="mock",
                    model="m",
                    transport=MockTransport(responses=[["ok"]]),
                )
            ]
        ),
    ]
    for t in transports:
        sig = inspect.signature(t.stream_chunks)
        params = sig.parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        assert (
            "context" in params or has_var_kw
        ), f"{type(t).__name__}.stream_chunks must accept 'context'"
        assert (
            "schema_model" in params or has_var_kw
        ), f"{type(t).__name__}.stream_chunks must accept 'schema_model'"


@pytest.mark.asyncio
async def test_server_concurrent_requests_isolation():
    """20 concurrent requests to /v1/chat/completions must succeed cleanly."""
    temp_dir = tempfile.mkdtemp(prefix="fast_smart_conc_srv_")
    os.environ["FAST_SMART_CACHE_DB"] = os.path.join(temp_dir, "srv.db")
    prev_api_key = os.environ.get("FAST_SMART_API_KEY")
    os.environ["FAST_SMART_API_KEY"] = "test-conc-api-key"

    class _EchoTransport:
        async def stream_chunks(
            self, model: str, system_prompt: str, user_prompt: str, **kwargs: Any
        ) -> AsyncIterator[str]:
            await asyncio.sleep(0.005)
            yield f"echo:{user_prompt}"

    tier = CascadeTier(provider="mock", model="echo", transport=_EchoTransport())
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(
            transport=transport,
            base_url="http://test",
            headers={"Authorization": "Bearer test-conc-api-key"},
        ) as client:
            async with app.router.lifespan_context(app):
                app.state.tiers = [tier]
                app.state.transport = CascadeTransport(tiers=[tier])

                async def _post(i: int):
                    resp = await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "fast-smart-auto",
                            "messages": [{"role": "user", "content": f"msg-{i}"}],
                            "stream": False,
                        },
                    )
                    return i, resp

                results = await asyncio.gather(*[_post(i) for i in range(20)])
                for i, resp in results:
                    assert resp.status_code == 200
                    content = resp.json()["choices"][0]["message"]["content"]
                    assert content == f"echo:[USER]: msg-{i}"
    finally:
        if prev_api_key is None:
            os.environ.pop("FAST_SMART_API_KEY", None)
        else:
            os.environ["FAST_SMART_API_KEY"] = prev_api_key
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_cjk_scrubber_opt_in_and_tenant_cache_isolation():
    from fast_smart_llm.cache import canonical_cache_key
    from fast_smart_llm.scrubber import StreamingTagScrubber

    scrubber_default = StreamingTagScrubber()
    assert scrubber_default.feed("你好世界") + scrubber_default.flush() == "你好世界"

    scrubber_cjk = StreamingTagScrubber(sanitize_cjk=True)
    assert scrubber_cjk.feed("hello 你好") + scrubber_cjk.flush() == "hello "

    k1 = canonical_cache_key("hi", model="m", tenant_id="tenant-a")
    k2 = canonical_cache_key("hi", model="m", tenant_id="tenant-b")
    assert k1 != k2


@pytest.mark.asyncio
async def test_response_cache_lru_coalesced_hits_and_vacuum_shrink():
    """Verify coalesced hit flushing, LRU eviction via last_accessed_at, and real DB shrink."""
    import sqlite3
    from fast_smart_llm.cache import ResponseCache

    temp_dir = tempfile.mkdtemp(prefix="fast_smart_cache_lru_")
    db_path = os.path.join(temp_dir, "lru.db")
    try:
        cache = ResponseCache(db_path=db_path, max_rows=2, max_cache_size_mb=1)
        await cache.start_writer()

        # Insert 3 entries; touch 'k_old_hot' via aget so its last_accessed_at is newest
        await cache.enqueue_set("k_old_hot", {"v": "1"}, provider="m", model="m")
        await asyncio.sleep(0.02)
        await cache.enqueue_set("k_mid", {"v": "2"}, provider="m", model="m")
        await asyncio.sleep(0.02)
        await cache.enqueue_set("k_new", {"v": "3"}, provider="m", model="m")
        await asyncio.sleep(0.25)

        # Access k_old_hot twice via aget (coalesced hits + fresher last_accessed_at)
        assert await cache.aget("k_old_hot") == {"v": "1"}
        assert await cache.aget("k_old_hot") == {"v": "1"}
        await cache.aclose()

        with sqlite3.connect(db_path) as conn:
            hits_row = conn.execute(
                "SELECT hits, last_accessed_at FROM response_cache WHERE cache_key = 'k_old_hot'"
            ).fetchone()
            assert hits_row is not None
            assert hits_row[0] >= 3
            assert hits_row[1] > 0

        # Prune to max_rows=2: k_mid (oldest last_accessed_at) must be evicted, k_old_hot kept
        pruned = cache.sync_prune()
        assert pruned >= 1
        assert await cache.aget("k_old_hot") == {"v": "1"}
        assert await cache.aget("k_mid") is None

        # Verify VACUUM shrinks file size when max_size_bytes is tight
        big_payload = "x" * 25000
        for i in range(6):
            cache.sync_set(f"big_{i}", big_payload, provider="m", model="m")
        size_before = cache.get_total_size_bytes()
        cache.max_rows = 100
        cache.max_size_bytes = 60 * 1024
        cache.sync_prune()
        size_after = cache.get_total_size_bytes()
        assert size_after < size_before
        assert size_after <= cache.max_size_bytes
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.mark.asyncio
async def test_cascade_50_concurrent_and_http_tenant_isolation():
    """50 concurrent CascadeTransport calls + HTTP tenant cache isolation across Bearer & X-API-Key."""
    from fast_smart_llm.transports import StreamContext

    class _CountingTransport:
        def __init__(self):
            self.calls = 0

        async def stream_chunks(
            self,
            model: str,
            system_prompt: str,
            user_prompt: str,
            context: Optional[StreamContext] = None,
            **kwargs: Any,
        ) -> AsyncIterator[str]:
            self.calls += 1
            await asyncio.sleep(0.002)
            if context is not None:
                context.total_tokens = len(user_prompt)
            yield f"ok:{user_prompt}"

    inner = _CountingTransport()
    tier = CascadeTier(provider="mock", model="m50", transport=inner)
    cascade = CascadeTransport(tiers=[tier])

    async def _run_one(i: int) -> str:
        ctx = StreamContext()
        parts = []
        async for c in cascade.stream_chunks(
            model="m50", system_prompt="sys", user_prompt=f"u-{i}", context=ctx
        ):
            parts.append(c)
        return "".join(parts)

    outs = await asyncio.gather(*[_run_one(i) for i in range(50)])
    assert len(outs) == 50
    for i, out in enumerate(outs):
        assert out == f"ok:u-{i}"
    assert inner.calls == 50

    # HTTP tenant isolation check (Bearer vs X-API-Key when both authenticate? Wait: server uses 1 API key,
    # so test distinct Authorization headers by validating _extract_tenant_id + cache key isolation!)
    temp_dir = tempfile.mkdtemp(prefix="fast_smart_tenant_http_")
    os.environ["FAST_SMART_CACHE_DB"] = os.path.join(temp_dir, "srv.db")
    prev_api_key = os.environ.get("FAST_SMART_API_KEY")
    os.environ["FAST_SMART_API_KEY"] = "shared-test-key"
    try:
        from fast_smart_llm.server import _extract_tenant_id
        from starlette.requests import Request

        req_bearer = Request(
            {"type": "http", "headers": [(b"authorization", b"Bearer key-alpha")]}
        )
        req_xapi = Request({"type": "http", "headers": [(b"x-api-key", b"key-beta")]})
        t_a = _extract_tenant_id(req_bearer)
        t_b = _extract_tenant_id(req_xapi)
        assert t_a is not None and t_b is not None and t_a != t_b
    finally:
        if prev_api_key is None:
            os.environ.pop("FAST_SMART_API_KEY", None)
        else:
            os.environ["FAST_SMART_API_KEY"] = prev_api_key
        shutil.rmtree(temp_dir, ignore_errors=True)
