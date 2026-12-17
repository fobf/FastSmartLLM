"""FastSmartClient: High-throughput client with prefix caching, TTFT/TPS/ITL telemetry,
server-side constrained decoding (Gemini responseSchema / OpenAI strict json_schema),
thinking budget capping, and 1-cycle surgical self-repair.
"""
import logging
import os
import time
from typing import Any, AsyncIterator, List, Optional

from .client_structured import generate_structured_impl
from .client_text import (
    generate_text_impl,
    generate_tool_call_impl,
    stream_impl,
)
from .mock_transport import MockTransport as MockTransport
from .models import PromptStructure, LLMResponse
from .prefix_guard import PrefixCacheAuditor
from .transports import (
    GeminiSSETransport as GeminiSSETransport,
    LLMTransport as LLMTransport,
    OpenAISSETransport as OpenAISSETransport,
    StreamContext as StreamContext,
)

logger = logging.getLogger(__name__)


def _invoke_stream_chunks(transport: Any, **kwargs: Any) -> AsyncIterator[str]:
    """Calls transport.stream_chunks directly using the unified LLMTransport contract."""
    return transport.stream_chunks(**kwargs)


# MockTransport extracted to .mock_transport and re-exported above.


class FastSmartClient:
    """High-Throughput & Intelligent client managing model hierarchy and validation."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        primary_model: str = "gemini-4-hydrogen",
        fallback_models: Optional[List[str]] = None,
        transport: Optional[LLMTransport] = None,
        max_repair_cycles: int = 1,
        tiers: Optional[List[Any]] = None,
        cache: Optional[Any] = None,
        enable_scrubber: bool = True,
        sanitize_cjk: bool = False,
        budget_guard: Optional[Any] = None,
        hooks: Optional[Any] = None,
    ):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.primary_model = primary_model
        if fallback_models is not None:
            self.fallback_models = fallback_models
        elif tiers:
            self.fallback_models = []
        else:
            self.fallback_models = [
                "gemini-flash-lite-latest",
                "gemini-3.1-flash-lite-preview",
            ]
        self.max_repair_cycles = max_repair_cycles
        self.auditor = PrefixCacheAuditor()
        self.cache = cache
        self.enable_scrubber = enable_scrubber
        self.sanitize_cjk = sanitize_cjk
        self.tiers = tiers
        self.budget_guard = budget_guard
        self.hooks = hooks

        if transport is not None:
            self.transport = transport
        elif tiers:
            from .cascade import CascadeTransport

            self.transport = CascadeTransport(tiers=tiers)
        elif self.api_key:
            self.transport = GeminiSSETransport(self.api_key)
        else:
            self.transport = MockTransport(responses=[['{"status": "ok"}']])

    async def aclose(self) -> None:
        """Closes transport and cache resources held by this client."""
        if hasattr(self.transport, "aclose"):
            await self.transport.aclose()
        if self.cache is not None and hasattr(self.cache, "aclose"):
            await self.cache.aclose()

    async def __aenter__(self) -> "FastSmartClient":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def stream_collected(
        self,
        model: str,
        system_prefix: str,
        user_prompt: str,
        response_schema: Optional[dict] = None,
        thinking_budget: Optional[int] = None,
        tools: Optional[Any] = None,
        schema_model: Optional[Any] = None,
        raw_schema_json: Optional[str] = None,
        context: Optional[StreamContext] = None,
    ) -> tuple[str, float, float, float, int, float]:
        """Public streaming helper for agentic loops and callers needing collected metrics."""
        return await self._execute_stream(
            model=model,
            system_prefix=system_prefix,
            user_prompt=user_prompt,
            response_schema=response_schema,
            thinking_budget=thinking_budget,
            tools=tools,
            schema_model=schema_model,
            raw_schema_json=raw_schema_json,
            context=context,
        )

    async def _execute_stream(
        self,
        model: str,
        system_prefix: str,
        user_prompt: str,
        response_schema: Optional[dict] = None,
        thinking_budget: Optional[int] = None,
        tools: Optional[Any] = None,
        schema_model: Optional[Any] = None,
        raw_schema_json: Optional[str] = None,
        context: Optional[StreamContext] = None,
    ) -> tuple[str, float, float, float, int, float]:
        """Executes stream and calculates physical metrics: TTFT, Latency, TPS, ITL."""
        t_start = time.perf_counter()
        ttft_ms = 0.0
        first_token_received = False
        collected_chunks: List[str] = []
        token_count = 0
        chunk_arrival_times: List[float] = []

        if self.enable_scrubber:
            from .scrubber import scrub_secrets

            system_prefix = scrub_secrets(system_prefix)
            user_prompt = scrub_secrets(user_prompt)

        stream_gen = _invoke_stream_chunks(
            self.transport,
            model=model,
            system_prompt=system_prefix,
            user_prompt=user_prompt,
            response_schema=response_schema,
            thinking_budget=thinking_budget,
            tools=tools,
            schema_model=schema_model,
            raw_schema_json=raw_schema_json,
            context=context,
        )

        async for chunk in stream_gen:
            if not chunk:
                continue
            t_chunk = time.perf_counter()
            chunk_arrival_times.append(t_chunk)
            if not first_token_received:
                ttft_ms = (t_chunk - t_start) * 1000.0
                first_token_received = True
            collected_chunks.append(chunk)
            token_count += max(1, len(chunk) // 4)

        t_total = time.perf_counter() - t_start
        full_text = "".join(collected_chunks)
        tps = (token_count / t_total) if t_total > 0 else 0.0

        if len(chunk_arrival_times) > 1:
            itl_ms = (
                (chunk_arrival_times[-1] - chunk_arrival_times[0])
                / (len(chunk_arrival_times) - 1)
            ) * 1000.0
        else:
            itl_ms = 0.0

        return full_text, ttft_ms, t_total, tps, token_count, itl_ms

    async def generate_structured(self, prompt: PromptStructure) -> LLMResponse:
        """Executes structured generation with Radix Prefix Caching & Zero-Token Reality Gate."""
        return await generate_structured_impl(self, prompt)

    async def stream_partial(
        self, prompt: PromptStructure, *, throttle_ms: float = 50.0
    ) -> Any:
        """Streams interim PartialChunk objects and final strictly-validated output."""
        from .partial import stream_partial_impl

        async for chunk in stream_partial_impl(self, prompt, throttle_ms=throttle_ms):
            yield chunk

    async def generate_tool_call(
        self,
        prompt: PromptStructure,
        tools: Optional[Any] = None,
    ) -> LLMResponse:
        """Executes a model turn with tools enabled for function calling."""
        return await generate_tool_call_impl(self, prompt, tools=tools)

    async def generate_text(
        self,
        user_prompt: str,
        system_prefix: str = "",
        model: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        strict_prefix_check: bool = False,
    ) -> LLMResponse:
        """Generates plain text completion with caching, secret scrubbing, and cascade failover.

        ``strict_prefix_check`` raises ``PrefixCacheViolationError`` when the static
        system prefix contains volatile values that would bust provider prompt caches.
        """
        return await generate_text_impl(
            self,
            user_prompt=user_prompt,
            system_prefix=system_prefix,
            model=model,
            thinking_budget=thinking_budget,
            strict_prefix_check=strict_prefix_check,
        )

    async def stream(
        self,
        prompt: PromptStructure,
        max_words: Optional[int] = None,
        enable_scrubber: bool = True,
        model: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Streams clean text deltas for real-time voice synthesis and chunkers."""
        async for chunk in stream_impl(
            self,
            prompt=prompt,
            max_words=max_words,
            enable_scrubber=enable_scrubber,
            model=model,
        ):
            yield chunk
