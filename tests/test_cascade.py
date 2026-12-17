"""Tests for multi-provider cascade resilience, Graceful Schema Degradation, and TTFT stream safety.
"""
import asyncio
import time
from typing import AsyncIterator, List
import pytest
from pydantic import BaseModel, Field

from fast_smart_llm import (
    FastSmartClient,
    PromptStructure,
    CascadeTier,
    CascadeTransport,
    TierCooldownManager,
    AllTiersExhaustedError,
    MockTransport,
)


class DummySchema(BaseModel):
    name: str = Field(description="Name of item")
    score: int = Field(description="Score value")


class FailingPreTokenTransport:
    """Simulates a provider failing before any token is emitted (e.g. HTTP 429 / 503)."""

    def __init__(self, error_message: str = "Rate limit exceeded (HTTP 429)"):
        self.error_message = error_message

    async def stream_chunks(self, *args, **kwargs) -> AsyncIterator[str]:
        raise RuntimeError(self.error_message)
        yield ""  # Make it an async generator


class FailingMidStreamTransport:
    """Simulates a provider dropping connection mid-stream after emitting tokens."""

    async def stream_chunks(self, *args, **kwargs) -> AsyncIterator[str]:
        yield "Initial partial token stream..."
        raise ConnectionResetError("Connection reset by peer mid-stream")


class CapturingTransport:
    """Captures parameters passed to stream_chunks to verify Graceful Schema Degradation."""

    def __init__(self, response_chunks: List[str]):
        self.response_chunks = response_chunks
        self.captured_kwargs = {}

    async def stream_chunks(self, **kwargs) -> AsyncIterator[str]:
        self.captured_kwargs = kwargs
        for c in self.response_chunks:
            yield c


@pytest.mark.asyncio
async def test_cascade_pre_token_failover():
    """Verifies that failure before any token triggers clean failover to next tier."""
    cooldown_mgr = TierCooldownManager()

    tier1 = CascadeTier(
        provider="gemini",
        model="gemini-flash-lite",
        transport=FailingPreTokenTransport("Gemini 429 Quota Exceeded"),
    )
    tier2 = CascadeTier(
        provider="groq",
        model="llama-3.3-70b",
        transport=MockTransport(responses=[['{"name": "test", "score": 100}']]),
    )

    cascade = CascadeTransport(tiers=[tier1, tier2], cooldown_manager=cooldown_mgr)

    collected = []
    async for chunk in cascade.stream_chunks(
        model="auto", system_prompt="System", user_prompt="User"
    ):
        collected.append(chunk)

    assert "".join(collected) == '{"name": "test", "score": 100}'
    assert cascade.last_active_tier.provider == "groq"
    # Verify tier1 was marked in cooldown
    assert cooldown_mgr.is_cooling_down("gemini", "gemini-flash-lite") is True


@pytest.mark.asyncio
async def test_cascade_all_tiers_exhausted():
    """Verifies that when all tiers fail, AllTiersExhaustedError is raised."""
    tier1 = CascadeTier(
        provider="gemini",
        model="m1",
        transport=FailingPreTokenTransport("Fail 1"),
    )
    tier2 = CascadeTier(
        provider="groq",
        model="m2",
        transport=FailingPreTokenTransport("Fail 2"),
    )

    cascade = CascadeTransport(tiers=[tier1, tier2])

    with pytest.raises(AllTiersExhaustedError) as exc_info:
        async for _ in cascade.stream_chunks(
            model="auto", system_prompt="", user_prompt=""
        ):
            pass

    assert "All cascade tiers exhausted" in str(exc_info.value)


@pytest.mark.asyncio
async def test_cascade_mid_stream_drop_aborts_without_failover():
    """TTFT Gate: mid-stream drop after token emission must NOT failover to prevent corrupted dual stream."""
    tier1 = CascadeTier(
        provider="cerebras",
        model="llama-70b",
        transport=FailingMidStreamTransport(),
    )
    tier2 = CascadeTier(
        provider="cloudflare",
        model="llama-8b",
        transport=MockTransport(responses=[['{"status": "tier2_should_not_run"}']]),
    )

    cascade = CascadeTransport(tiers=[tier1, tier2])

    with pytest.raises(ConnectionResetError):
        async for chunk in cascade.stream_chunks(
            model="auto", system_prompt="", user_prompt=""
        ):
            pass


@pytest.mark.asyncio
async def test_graceful_schema_degradation():
    """Verifies that providers without strict schema support receive schema text in system prompt."""
    capturing = CapturingTransport(
        response_chunks=['{"name": "degraded_item", "score": 99}']
    )
    tier_cerebras = CascadeTier(
        provider="cerebras",
        model="llama3.1-70b",
        supports_native_schema=False,  # Cerebras degrades schema to system prompt instructions
        transport=capturing,
    )

    cascade = CascadeTransport(tiers=[tier_cerebras])

    client = FastSmartClient(
        tiers=[tier_cerebras],
        transport=cascade,
    )

    prompt = PromptStructure(
        system_prefix="You are a strict grading evaluator.",
        schema_model=DummySchema,
        user_payload="Grade the submission.",
    )

    resp = await client.generate_structured(prompt)

    assert resp.parsed is not None
    assert resp.parsed.name == "degraded_item"
    assert resp.parsed.score == 99

    # Verify native response_schema was degraded to None
    assert capturing.captured_kwargs.get("response_schema") is None
    # Verify JSON schema instructions were injected into system prompt text
    sys_prompt_received = capturing.captured_kwargs.get("system_prompt", "")
    assert "You MUST respond ONLY with valid JSON" in sys_prompt_received
    assert "DummySchema" in sys_prompt_received or "score" in sys_prompt_received


@pytest.mark.asyncio
async def test_client_cascade_e2e_with_cache_and_cjk_sanitization():
    """Verifies full client cascade integration: multi-tier failover, CJK leak sanitization, and cache hits."""
    import tempfile
    import shutil
    import os
    from fast_smart_llm.cache import ResponseCache

    temp_dir = tempfile.mkdtemp(prefix="fast_smart_e2e_test_")
    db_path = os.path.join(temp_dir, "cache.db")
    cache = ResponseCache(db_path=db_path)
    await cache.start_writer()

    try:
        # Tier 1 fails with 503
        tier1 = CascadeTier(
            provider="gemini",
            model="gemini-flash",
            transport=FailingPreTokenTransport("HTTP 503 Service Unavailable"),
        )
        # Tier 2 succeeds but contains accidental CJK leak
        tier2 = CascadeTier(
            provider="groq",
            model="llama-3.3-70b",
            supports_native_schema=True,
            transport=MockTransport(
                responses=[['{"name": "Захист від 害虫", "score": 95}']]
            ),
        )

        client = FastSmartClient(
            tiers=[tier1, tier2],
            cache=cache,
            enable_scrubber=True,
            sanitize_cjk=True,
        )

        prompt = PromptStructure(
            system_prefix="Оцінка садівництва.",
            schema_model=DummySchema,
            user_payload="Оцініть методи захисту рослин "
            + "sk-"
            + "1234567890abcdef1234567890.",
        )

        # 1. First execution: Tier 1 fails, Tier 2 succeeds, CJK leak 害虫 -> шкідників sanitized, saved to cache
        resp1 = await client.generate_structured(prompt)
        assert resp1.parsed is not None
        assert "害虫" not in resp1.content
        assert "шкідників" in resp1.content
        assert resp1.parsed.name == "Захист від шкідників"
        assert resp1.total_latency_s > 0.0

        # Wait for cache async single-writer queue
        import asyncio

        await asyncio.sleep(0.15)

        # 2. Second execution with identical prompt: instant Cache Hit!
        resp2 = await client.generate_structured(prompt)
        assert resp2.cache_hit is True
        assert resp2.parsed.name == "Захист від шкідників"
        assert resp2.total_latency_s == 0.0

    finally:
        await cache.aclose()
        shutil.rmtree(temp_dir, ignore_errors=True)


class UsageReportingTransport:
    """Simulates a transport that updates total/cached tokens at the end of stream."""

    def __init__(
        self, chunks: List[str], total_tokens: int = 150, cached_tokens: int = 40
    ):
        self.chunks = chunks
        self.reported_total = total_tokens
        self.reported_cached = cached_tokens
        self.last_total_tokens = 0
        self.last_cached_tokens = 0
        self.last_thinking_tokens = 0

    async def stream_chunks(self, *args, **kwargs) -> AsyncIterator[str]:
        for c in self.chunks:
            yield c
        # At stream completion, transport receives usage metadata from SSE line
        self.last_total_tokens = self.reported_total
        self.last_cached_tokens = self.reported_cached


@pytest.mark.asyncio
async def test_cascade_stream_preserves_final_usage_tokens():
    transport = UsageReportingTransport(
        ["Hello ", "world!"], total_tokens=180, cached_tokens=50
    )
    tier = CascadeTier(provider="groq", model="llama-3", transport=transport)
    cascade = CascadeTransport(tiers=[tier])

    chunks = []
    async for c in cascade.stream_chunks(
        model="auto", system_prompt="", user_prompt="Hi"
    ):
        chunks.append(c)

    assert "".join(chunks) == "Hello world!"
    assert cascade.last_total_tokens == 180
    assert cascade.last_cached_tokens == 50


@pytest.mark.asyncio
async def test_cascade_dynamic_model_routing():
    tier1 = CascadeTier(
        provider="gemini",
        model="gemini-flash",
        transport=MockTransport(responses=[["Gemini response"]]),
    )
    tier2 = CascadeTier(
        provider="cerebras",
        model="llama3.1-70b",
        transport=MockTransport(responses=[["Cerebras response"]]),
    )
    tier3 = CascadeTier(
        provider="groq",
        model="llama-3.3-70b-versatile",
        transport=MockTransport(responses=[["Groq response"]]),
    )

    cascade = CascadeTransport(tiers=[tier1, tier2, tier3])

    # 1. Default / auto routes to tier 1 (Gemini)
    gen_auto = cascade.stream_chunks(
        model="fast-smart-auto", system_prompt="", user_prompt=""
    )
    chunks_auto = [c async for c in gen_auto]
    assert "".join(chunks_auto) == "Gemini response"
    assert cascade.last_active_tier.provider == "gemini"

    # 2. "cascade-fast" prioritizes Cerebras / Groq before Gemini
    gen_fast = cascade.stream_chunks(
        model="cascade-fast", system_prompt="", user_prompt=""
    )
    chunks_fast = [c async for c in gen_fast]
    assert "".join(chunks_fast) == "Cerebras response"
    assert cascade.last_active_tier.provider == "cerebras"

    # 3. Direct target "groq/llama-3.3-70b-versatile" routes directly to Groq
    gen_groq = cascade.stream_chunks(
        model="groq/llama-3.3-70b-versatile", system_prompt="", user_prompt=""
    )
    chunks_groq = [c async for c in gen_groq]
    assert "".join(chunks_groq) == "Groq response"
    assert cascade.last_active_tier.provider == "groq"


@pytest.mark.asyncio
async def test_client_generate_text_with_cascade_and_cache():
    import tempfile
    import shutil
    import os
    from fast_smart_llm.cache import ResponseCache

    temp_dir = tempfile.mkdtemp(prefix="fast_smart_text_test_")
    db_path = os.path.join(temp_dir, "text_cache.db")
    cache = ResponseCache(db_path=db_path)
    await cache.start_writer()

    try:
        tier_failing = CascadeTier(
            provider="gemini",
            model="gemini-flash",
            transport=FailingPreTokenTransport("429 Rate Limit"),
        )
        tier_ok = CascadeTier(
            provider="groq",
            model="llama-3.3-70b",
            transport=MockTransport(
                responses=[
                    ["Markdown text without 害虫 leak."],
                    ["Should not run on cache hit"],
                ]
            ),
        )

        client = FastSmartClient(
            tiers=[tier_failing, tier_ok],
            cache=cache,
            enable_scrubber=True,
            sanitize_cjk=True,
        )

        # 1. Plain text generation across cascade with failover & CJK sanitization
        resp1 = await client.generate_text(
            user_prompt="Explain garden health with key "
            + "sk-"
            + "1234567890abcdef1234567890",
            system_prefix="You are an agricultural expert.",
        )
        assert resp1.content == "Markdown text without шкідників leak."
        assert resp1.total_latency_s > 0.0
        assert resp1.model_used == "groq:llama-3.3-70b"

        # 2. Second invocation: Cache Hit!
        resp2 = await client.generate_text(
            user_prompt="Explain garden health with key "
            + "sk-"
            + "1234567890abcdef1234567890",
            system_prefix="You are an agricultural expert.",
        )
        assert resp2.cache_hit is True
        assert resp2.content == "Markdown text without шкідників leak."
        assert resp2.total_latency_s == 0.0

    finally:
        await cache.aclose()
        shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.mark.asyncio
async def test_build_default_cascade_tiers_and_routing():
    """Verifies build_default_cascade_tiers factory and fuzzy model routing for Gemini 2.5 and Llama 3.3."""
    import os
    from unittest import mock
    from fast_smart_llm.server import build_default_cascade_tiers

    # 1. Test build_default_cascade_tiers with mock env
    test_env = {
        "GEMINI_API_KEY": "test-gemini-key",
        "GROQ_API_KEY": "test-groq-key",
        "CEREBRAS_API_KEY": "test-cerebras-key",
    }
    with mock.patch.dict(os.environ, test_env, clear=True):
        tiers = build_default_cascade_tiers()
        models = [t.model for t in tiers]
        assert "gemini-flash-lite-latest" in models
        assert "gemini-2.5-flash" in models
        assert "openai/gpt-oss-20b" in models
        assert "llama3.1-70b" in models

    # 2. Test CascadeTransport fuzzy routing
    tier_gemini = CascadeTier(
        provider="gemini",
        model="gemini-2.5-flash",
        transport=MockTransport(responses=[['{"model": "gemini-2.5-flash"}']]),
    )
    tier_groq = CascadeTier(
        provider="groq",
        model="llama-3.3-70b-versatile",
        transport=MockTransport(responses=[['{"model": "llama-3.3-70b-versatile"}']]),
    )
    cascade = CascadeTransport(tiers=[tier_gemini, tier_groq])

    # Fuzzy match 'gemini-2.5' should prioritize tier_gemini
    ordered = cascade._get_ordered_tiers("gemini-2.5")
    assert ordered[0].model == "gemini-2.5-flash"

    # Fuzzy match 'llama-3.3' or 'llama-3.3-70b' should prioritize tier_groq
    ordered_groq = cascade._get_ordered_tiers("llama-3.3")
    assert ordered_groq[0].model == "llama-3.3-70b-versatile"

    ordered_groq2 = cascade._get_ordered_tiers("llama-3.3-70b")
    assert ordered_groq2[0].model == "llama-3.3-70b-versatile"

    # Exact match works
    ordered_exact = cascade._get_ordered_tiers("llama-3.3-70b-versatile")
    assert ordered_exact[0].model == "llama-3.3-70b-versatile"


@pytest.mark.asyncio
async def test_cascade_forwards_extra_headers_and_kwargs():
    tier_gemini = CascadeTier(
        provider="gemini",
        model="gemini-2.5-flash",
        api_key="g-key",
        extra_headers={"X-Custom-Header": "gemini-val"},
    )
    tier_openrouter = CascadeTier(
        provider="openrouter",
        model="openai/gpt-4o-mini",
        api_key="or-key",
        extra_headers={"HTTP-Referer": "https://example.com", "X-Title": "FastSmart"},
    )
    cascade_real = CascadeTransport(tiers=[tier_gemini, tier_openrouter])
    t_gem = cascade_real._get_tier_transport(tier_gemini)
    t_or = cascade_real._get_tier_transport(tier_openrouter)
    assert t_gem.extra_headers == {"X-Custom-Header": "gemini-val"}
    assert t_or.extra_headers == {
        "HTTP-Referer": "https://example.com",
        "X-Title": "FastSmart",
    }

    capturing = CapturingTransport(response_chunks=["ok"])
    tier_cap = CascadeTier(
        provider="openai",
        model="gpt-4o-mini",
        transport=capturing,
    )
    cascade_cap = CascadeTransport(tiers=[tier_cap])
    chunks = [
        c
        async for c in cascade_cap.stream_chunks(
            model="auto",
            system_prompt="sys",
            user_prompt="user",
            temperature=0.7,
            max_tokens=321,
        )
    ]
    assert chunks == ["ok"]
    assert capturing.captured_kwargs["temperature"] == 0.7
    assert capturing.captured_kwargs["max_tokens"] == 321


@pytest.mark.asyncio
async def test_cascade_failover_gemini_schema_to_openai_removes_nullable():
    gemini_schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "subtitle": {"type": "string", "nullable": True},
        },
        "required": ["title", "subtitle"],
    }
    capturing = CapturingTransport(
        response_chunks=['{"title": "Hi", "subtitle": null}']
    )
    tier1 = CascadeTier(
        provider="gemini",
        model="gemini-flash",
        transport=FailingPreTokenTransport("429"),
    )
    tier2 = CascadeTier(
        provider="openai",
        model="gpt-4o-mini",
        supports_native_schema=True,
        transport=capturing,
    )
    cascade = CascadeTransport(tiers=[tier1, tier2])
    chunks = [
        c
        async for c in cascade.stream_chunks(
            model="auto",
            system_prompt="sys",
            user_prompt="user",
            response_schema=gemini_schema,
            schema_model=None,
        )
    ]
    assert "".join(chunks) == '{"title": "Hi", "subtitle": null}'
    sent_schema = capturing.captured_kwargs["response_schema"]
    assert "nullable" not in str(sent_schema)
    assert sent_schema["additionalProperties"] is False
    sub_prop = sent_schema["properties"]["subtitle"]
    assert "anyOf" in sub_prop
    assert any(b.get("type") == "null" for b in sub_prop["anyOf"])


@pytest.mark.asyncio
async def test_cascade_tier_timeout_failover():
    class HangingTransport:
        async def stream_chunks(self, **kwargs):
            await asyncio.sleep(2.0)
            yield "too-late"

    tier1 = CascadeTier(
        provider="mock",
        model="hanging",
        timeout_s=0.05,
        transport=HangingTransport(),
    )
    tier2 = CascadeTier(
        provider="mock",
        model="healthy",
        timeout_s=1.0,
        transport=MockTransport(responses=[["recovered"]]),
    )
    cascade = CascadeTransport(tiers=[tier1, tier2])
    started = time.monotonic()
    chunks = [
        c
        async for c in cascade.stream_chunks(
            model="auto",
            system_prompt="sys",
            user_prompt="hi",
        )
    ]
    elapsed = time.monotonic() - started
    assert chunks == ["recovered"]
    assert cascade.last_active_tier == tier2
    assert elapsed < 0.5
