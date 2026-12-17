"""In-process Multi-Provider Cascade Engine for FastSmartLLM.
Orchestrates multi-tier resilience (Gemini -> Groq -> Cerebras -> Cloudflare/DeepSeek),
Graceful Schema Degradation for providers lacking strict JSON schema,
and TTFT-Gate stream-safe failover.
"""
from __future__ import annotations

import asyncio
from contextlib import aclosing, nullcontext
from dataclasses import dataclass
import json
import logging
import math
import time
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from .schema_adapter import to_gemini_response_schema, to_openai_strict_schema
from .transports import LLMTransport, StreamContext

logger = logging.getLogger(__name__)


class AllTiersExhaustedError(Exception):
    """Raised when all cascade tiers fail or are cooling down."""

    pass


class TierCooldownManager:
    """Tracks rate-limits, HTTP 429/503 cooldowns, and transient failures per tier."""

    def __init__(self) -> None:
        self._cooldowns: Dict[str, float] = {}

    def is_cooling_down(self, provider: str, model: str) -> bool:
        key = f"{provider}:{model}".lower()
        return self._cooldowns.get(key, 0.0) > time.time()

    def record_cooldown(
        self, provider: str, model: str, duration_s: Optional[float] = 30.0
    ) -> None:
        key = f"{provider}:{model}".lower()
        dur = duration_s if duration_s and duration_s > 0 else 30.0
        self._cooldowns[key] = time.time() + dur
        logger.warning(
            f"[Cascade Cooldown] Tier {provider} ({model}) cooling down for {dur:.1f}s"
        )

    def get_remaining_cooldown(self, provider: str, model: str) -> float:
        key = f"{provider}:{model}".lower()
        return max(0.0, self._cooldowns.get(key, 0.0) - time.time())

    def reset(self) -> None:
        self._cooldowns.clear()


PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "cerebras": "https://api.cerebras.ai/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}


@dataclass
class CascadeTier:
    """Represents a single provider tier in the cascade hierarchy."""

    provider: str  # "gemini", "groq", "cerebras", "cloudflare", "deepseek", "openai", "custom"
    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    supports_native_schema: bool = (
        True  # Set False for Cerebras/Cloudflare to enable schema degradation
    )
    timeout_s: float = 15.0
    cooldown_s: float = 30.0
    quality_group: str = "default"
    extra_headers: Optional[Dict[str, str]] = None
    transport: Optional[LLMTransport] = None

    def get_base_url(self) -> str:
        if self.base_url:
            return self.base_url.rstrip("/")
        prov_key = self.provider.lower()
        return PROVIDER_BASE_URLS.get(prov_key, "https://api.openai.com/v1")


@dataclass
class _TierHealthState:
    ewma_ttft_ms: float = 0.0
    ewma_error_rate: float = 0.0
    samples: int = 0
    last_updated: float = 0.0
    cooldown_until: float = 0.0
    probe_in_flight: bool = False


class EWMAHealthTracker:
    """Time-decayed EWMA health & latency tracker with Half-Open single-probe recovery."""

    NON_TRANSIENT_STATUS_CODES = {400, 401, 403, 404, 422}

    def __init__(
        self,
        half_life_s: float = 30.0,
        cooldown_s: float = 30.0,
        min_samples: int = 3,
        ttft_sla_ms: float = 2000.0,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.half_life_s = max(1.0, float(half_life_s))
        self.default_cooldown_s = float(cooldown_s)
        self.min_samples = max(1, int(min_samples))
        self.ttft_sla_ms = float(ttft_sla_ms)
        self._time_fn = time_fn
        self._states: Dict[str, _TierHealthState] = {}
        self._probe_lock = asyncio.Lock()

    @staticmethod
    def _key(tier: CascadeTier) -> str:
        return f"{tier.provider}:{tier.model}".lower()

    def _get_state(self, tier: CascadeTier) -> _TierHealthState:
        k = self._key(tier)
        if k not in self._states:
            self._states[k] = _TierHealthState(last_updated=self._time_fn())
        return self._states[k]

    def _decay(self, state: _TierHealthState, now: float) -> None:
        dt = max(0.0, now - state.last_updated)
        if dt > 0.0 and state.last_updated > 0.0:
            factor = math.exp(-math.log(2.0) * dt / self.half_life_s)
            state.ewma_ttft_ms *= factor
            state.ewma_error_rate *= factor
        state.last_updated = now

    def record_success(
        self, tier: CascadeTier, ttft_ms: float, prompt_tokens: int = 0
    ) -> None:
        now = self._time_fn()
        state = self._get_state(tier)
        self._decay(state, now)
        # Coarse prompt-size normalization so 40k-token prompts don't falsely penalize healthy tiers
        norm_factor = 1.0 + max(0, prompt_tokens - 4000) / 20000.0
        adjusted_ttft = float(ttft_ms) / norm_factor
        alpha = 0.3
        if state.samples == 0:
            state.ewma_ttft_ms = adjusted_ttft
        else:
            state.ewma_ttft_ms = (
                alpha * adjusted_ttft + (1.0 - alpha) * state.ewma_ttft_ms
            )
        state.ewma_error_rate *= 1.0 - alpha
        state.samples += 1
        state.cooldown_until = 0.0

    def record_failure(
        self,
        tier: CascadeTier,
        status_code: Optional[int] = None,
        retry_after_s: Optional[float] = None,
    ) -> None:
        if status_code in self.NON_TRANSIENT_STATUS_CODES:
            return
        now = self._time_fn()
        state = self._get_state(tier)
        self._decay(state, now)
        alpha = 0.4
        state.ewma_error_rate = alpha * 1.0 + (1.0 - alpha) * state.ewma_error_rate
        state.samples += 1
        dur = (
            float(retry_after_s)
            if retry_after_s is not None and retry_after_s > 0
            else (tier.cooldown_s or self.default_cooldown_s)
        )
        state.cooldown_until = now + dur

    def can_try(self, tier: CascadeTier) -> bool:
        state = self._get_state(tier)
        now = self._time_fn()
        return state.cooldown_until <= now

    def needs_probe(self, tier: CascadeTier) -> bool:
        state = self._get_state(tier)
        now = self._time_fn()
        return state.cooldown_until > 0.0 and state.cooldown_until <= now

    async def acquire_probe_slot(self, tier: CascadeTier) -> bool:
        """Atomically grants a single Half-Open probe slot after cooldown expires."""
        async with self._probe_lock:
            state = self._get_state(tier)
            now = self._time_fn()
            if state.cooldown_until > now:
                return False
            if state.probe_in_flight:
                return False
            state.probe_in_flight = True
            return True

    def release_probe(
        self, tier: CascadeTier, success: bool, cancelled: bool = False
    ) -> None:
        state = self._get_state(tier)
        state.probe_in_flight = False
        if cancelled:
            return
        if success:
            state.cooldown_until = 0.0
        else:
            dur = tier.cooldown_s or self.default_cooldown_s
            state.cooldown_until = self._time_fn() + dur

    def get_tier_score(self, tier: CascadeTier) -> float:
        state = self._get_state(tier)
        self._decay(state, self._time_fn())
        return state.ewma_ttft_ms + state.ewma_error_rate * self.ttft_sla_ms

    def order_tiers(
        self, tiers: List[CascadeTier], allow_tier_reordering: bool = False
    ) -> List[CascadeTier]:
        """Reorders tiers by EWMA score strictly within the same quality_group."""
        if not allow_tier_reordering or len(tiers) <= 1:
            return list(tiers)

        result: List[CascadeTier] = []
        i = 0
        while i < len(tiers):
            grp = tiers[i].quality_group
            j = i + 1
            while j < len(tiers) and tiers[j].quality_group == grp:
                j += 1
            block = tiers[i:j]
            if len(block) > 1 and all(
                self._get_state(t).samples >= self.min_samples for t in block
            ):
                block = sorted(block, key=self.get_tier_score)
            result.extend(block)
            i = j
        return result


class CascadeTransport:
    """Multi-provider cascade transport implementing LLMTransport protocol.
    Guarantees TTFT stream safety and Graceful Schema Degradation.
    """

    def __init__(
        self,
        tiers: List[CascadeTier],
        cooldown_manager: Optional[TierCooldownManager] = None,
        adaptive_routing: bool = False,
        allow_tier_reordering: bool = False,
        health_tracker: Optional[EWMAHealthTracker] = None,
    ) -> None:
        if not tiers:
            raise ValueError("CascadeTransport requires at least one CascadeTier.")
        self.tiers = list(tiers)
        self.cooldown_mgr = cooldown_manager or TierCooldownManager()
        self.adaptive_routing = adaptive_routing
        self.allow_tier_reordering = allow_tier_reordering
        self.health_tracker = health_tracker or (
            EWMAHealthTracker() if adaptive_routing else None
        )
        self.last_active_tier: Optional[CascadeTier] = None
        self.last_thinking_tokens: int = 0
        self.last_cached_tokens: int = 0
        self.last_total_tokens: int = 0
        self._tier_transports: Dict[int, LLMTransport] = {}

    def _get_ordered_tiers(self, requested_model: Optional[str]) -> List[CascadeTier]:
        """Routes and orders cascade tiers based on requested model intent or direct target."""
        base_tiers = self._select_base_tiers(requested_model)
        if self.adaptive_routing and self.health_tracker is not None:
            return self.health_tracker.order_tiers(
                base_tiers, allow_tier_reordering=self.allow_tier_reordering
            )
        return base_tiers

    def _select_base_tiers(self, requested_model: Optional[str]) -> List[CascadeTier]:
        if not requested_model or requested_model.lower() in (
            "auto",
            "fast-smart-auto",
            "cascade-auto",
            "default",
        ):
            return self.tiers

        req = requested_model.lower().strip()
        if req in ("cascade-fast", "fast"):
            fast_tiers = [
                t
                for t in self.tiers
                if t.provider.lower() in ("cerebras", "groq", "mock")
            ]
            other_tiers = [t for t in self.tiers if t not in fast_tiers]
            return fast_tiers + other_tiers

        if req in ("cascade-smart", "cascade-reasoning", "smart", "reasoning"):
            smart_tiers = [
                t
                for t in self.tiers
                if t.provider.lower() in ("gemini", "deepseek", "openai")
            ]
            other_tiers = [t for t in self.tiers if t not in smart_tiers]
            return smart_tiers + other_tiers

        # Direct provider/model match or prefix/fuzzy match
        matched = []
        unmatched = []
        for t in self.tiers:
            combined = f"{t.provider}/{t.model}".lower()
            m_lower = t.model.lower()
            p_lower = t.provider.lower()
            if req in (combined, m_lower, p_lower):
                matched.append(t)
            elif req in m_lower or m_lower.startswith(req):
                # Fuzzy/prefix model match (e.g. "gemini-2.5" -> "gemini-2.5-flash", "llama-3.3" -> "llama-3.3-70b-versatile")
                matched.append(t)
            else:
                unmatched.append(t)

        if matched:
            return matched + unmatched

        return self.tiers

    def _get_tier_transport(self, tier: CascadeTier) -> LLMTransport:
        if tier.transport is not None:
            return tier.transport

        tier_id = id(tier)
        if tier_id in self._tier_transports:
            return self._tier_transports[tier_id]

        from .client import GeminiSSETransport, OpenAISSETransport

        prov = tier.provider.lower()
        api_key = tier.api_key or ""
        if prov == "gemini":
            created: LLMTransport = GeminiSSETransport(
                api_key=api_key,
                timeout_s=tier.timeout_s,
                extra_headers=tier.extra_headers,
            )
        else:
            base_url = tier.get_base_url()
            created = OpenAISSETransport(
                api_key=api_key,
                base_url=base_url,
                timeout_s=tier.timeout_s,
                extra_headers=tier.extra_headers,
            )
        self._tier_transports[tier_id] = created
        return created

    async def aclose(self) -> None:
        """Closes any pooled transports created by this cascade."""
        for t in self._tier_transports.values():
            if hasattr(t, "aclose"):
                await t.aclose()
        self._tier_transports.clear()
        for tier in self.tiers:
            if tier.transport is not None and hasattr(tier.transport, "aclose"):
                await tier.transport.aclose()

    async def stream_chunks(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: Optional[dict] = None,
        thinking_budget: Optional[int] = None,
        tools: Optional[List[dict[str, Any]]] = None,
        schema_model: Optional[Any] = None,
        raw_schema_json: Optional[str] = None,
        context: Optional[StreamContext] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Streams chunks with TTFT gate failover across cascade tiers."""
        from .client import _invoke_stream_chunks

        last_error: Optional[Exception] = None

        tiers_to_try = self._get_ordered_tiers(model)
        for idx, tier in enumerate(tiers_to_try, 1):
            if self.cooldown_mgr.is_cooling_down(tier.provider, tier.model):
                rem = self.cooldown_mgr.get_remaining_cooldown(
                    tier.provider, tier.model
                )
                logger.info(
                    f"[Cascade] Skipping cooled down tier {tier.provider}:{tier.model} (remaining: {rem:.1f}s)"
                )
                continue

            is_probe = False
            if self.health_tracker is not None:
                if not self.health_tracker.can_try(tier):
                    continue
                if self.health_tracker.needs_probe(tier):
                    is_probe = await self.health_tracker.acquire_probe_slot(tier)
                    if not is_probe:
                        continue

            # 1. Graceful Schema Degradation
            tier_system_prompt = system_prompt
            tier_response_schema = response_schema
            if schema_model is not None:
                source_schema: Any = schema_model
            elif raw_schema_json:
                try:
                    source_schema = json.loads(raw_schema_json)
                except (json.JSONDecodeError, TypeError):
                    source_schema = response_schema
            else:
                source_schema = response_schema

            if response_schema is not None or schema_model is not None:
                if not tier.supports_native_schema:
                    # Degradation mode: strip native schema parameter, inject schema contract into system prompt
                    tier_response_schema = None
                    schema_desc = None
                    if schema_model is not None and hasattr(
                        schema_model, "model_json_schema"
                    ):
                        schema_desc = json.dumps(
                            schema_model.model_json_schema(), indent=2
                        )
                    elif raw_schema_json:
                        schema_desc = raw_schema_json
                    elif isinstance(source_schema, dict):
                        schema_desc = json.dumps(source_schema, indent=2)

                    if schema_desc and "```json" not in tier_system_prompt:
                        tier_system_prompt = (
                            f"{tier_system_prompt.strip()}\n\n"
                            f"You MUST respond ONLY with valid JSON matching this exact schema:\n"
                            f"```json\n{schema_desc}\n```"
                        )
                else:
                    # Native schema requested: translate schema to provider dialect if necessary
                    if tier.provider.lower() == "gemini":
                        if source_schema is not None:
                            tier_response_schema = to_gemini_response_schema(
                                source_schema
                            )
                    else:
                        if source_schema is not None:
                            tier_response_schema = to_openai_strict_schema(
                                source_schema
                            )

            # 2. Execute with TTFT failover protection
            transport = self._get_tier_transport(tier)
            yielded_meaningful = False
            buffered_chunks: List[str] = []
            inner_ctx = StreamContext()
            t_tier_start = time.perf_counter()
            ttft_ms = 0.0
            probe_completed = False

            try:
                logger.info(
                    f"[Cascade] Connecting to {tier.provider} ({tier.model}) [Tier {idx}/{len(self.tiers)}]"
                )
                invoke_kwargs: Dict[str, Any] = dict(kwargs)
                if messages is not None:
                    invoke_kwargs["messages"] = messages
                upstream_gen = _invoke_stream_chunks(
                    transport,
                    model=tier.model,
                    system_prompt=tier_system_prompt,
                    user_prompt=user_prompt,
                    response_schema=tier_response_schema,
                    thinking_budget=thinking_budget,
                    tools=tools,
                    schema_model=schema_model,
                    raw_schema_json=raw_schema_json,
                    context=inner_ctx,
                    **invoke_kwargs,
                )

                tier_timeout = (
                    float(tier.timeout_s)
                    if isinstance(tier.timeout_s, (int, float)) and tier.timeout_s > 0
                    else None
                )
                timeout_cm = (
                    asyncio.timeout(tier_timeout)
                    if tier_timeout is not None
                    else nullcontext()
                )
                async with aclosing(upstream_gen), timeout_cm as ttft_deadline:
                    async for chunk in upstream_gen:
                        if not chunk:
                            continue

                        # Check for meaningful token content
                        has_meaningful = bool(chunk.strip())

                        if not yielded_meaningful:
                            if has_meaningful:
                                ttft_ms = (time.perf_counter() - t_tier_start) * 1000.0
                                if ttft_deadline is not None:
                                    ttft_deadline.reschedule(None)
                                # TTFT Gate: First meaningful token yielded!
                                # Flush any buffered ping/empty chunks first
                                for b in buffered_chunks:
                                    yield b
                                buffered_chunks.clear()
                                yielded_meaningful = True
                                if context is not None:
                                    context.active_tier = tier
                                    context.thinking_tokens = (
                                        inner_ctx.thinking_tokens
                                        or getattr(transport, "last_thinking_tokens", 0)
                                    )
                                    context.cached_tokens = (
                                        inner_ctx.cached_tokens
                                        or getattr(transport, "last_cached_tokens", 0)
                                    )
                                    context.total_tokens = (
                                        inner_ctx.total_tokens
                                        or getattr(transport, "last_total_tokens", 0)
                                    )
                                self.last_active_tier = tier
                                self.last_thinking_tokens = (
                                    inner_ctx.thinking_tokens
                                    or getattr(transport, "last_thinking_tokens", 0)
                                )
                                self.last_cached_tokens = (
                                    inner_ctx.cached_tokens
                                    or getattr(transport, "last_cached_tokens", 0)
                                )
                                self.last_total_tokens = (
                                    inner_ctx.total_tokens
                                    or getattr(transport, "last_total_tokens", 0)
                                )
                                yield chunk
                            else:
                                buffered_chunks.append(chunk)
                        else:
                            yield chunk

                if yielded_meaningful:
                    # Stream finished cleanly - capture final usage telemetry reported by transport
                    final_thinking = inner_ctx.thinking_tokens or getattr(
                        transport, "last_thinking_tokens", self.last_thinking_tokens
                    )
                    final_cached = inner_ctx.cached_tokens or getattr(
                        transport, "last_cached_tokens", self.last_cached_tokens
                    )
                    final_total = inner_ctx.total_tokens or getattr(
                        transport, "last_total_tokens", self.last_total_tokens
                    )
                    if context is not None:
                        context.active_tier = tier
                        context.thinking_tokens = final_thinking
                        context.cached_tokens = final_cached
                        context.total_tokens = final_total
                    self.last_thinking_tokens = final_thinking
                    self.last_cached_tokens = final_cached
                    self.last_total_tokens = final_total
                    if self.health_tracker is not None:
                        p_tok = (len(tier_system_prompt) + len(user_prompt)) // 4
                        self.health_tracker.record_success(
                            tier, ttft_ms=ttft_ms, prompt_tokens=p_tok
                        )
                        if is_probe:
                            self.health_tracker.release_probe(tier, success=True)
                            probe_completed = True
                    return

                # Upstream ended without meaningful tokens -> treat as transient error and failover
                logger.warning(
                    f"[Cascade] {tier.provider} ({tier.model}) stream ended with 0 meaningful tokens -> failover"
                )
                self.cooldown_mgr.record_cooldown(
                    tier.provider, tier.model, tier.cooldown_s
                )
                if self.health_tracker is not None:
                    self.health_tracker.record_failure(tier)
                    if is_probe:
                        self.health_tracker.release_probe(tier, success=False)
                        probe_completed = True
                last_error = RuntimeError(
                    f"Tier {tier.provider} ({tier.model}) emitted 0 meaningful tokens"
                )

            except BaseException as exc:
                if isinstance(exc, asyncio.CancelledError) or not isinstance(
                    exc, Exception
                ):
                    if (
                        self.health_tracker is not None
                        and is_probe
                        and not probe_completed
                    ):
                        self.health_tracker.release_probe(
                            tier, success=False, cancelled=True
                        )
                        probe_completed = True
                    raise
                if yielded_meaningful:
                    logger.error(
                        f"[Cascade] {tier.provider} stream dropped mid-transfer after tokens were yielded: {exc}. "
                        "Aborting without failover to prevent garbled dual streams."
                    )
                    if (
                        self.health_tracker is not None
                        and is_probe
                        and not probe_completed
                    ):
                        self.health_tracker.release_probe(tier, success=False)
                        probe_completed = True
                    raise
                else:
                    logger.warning(
                        f"[Cascade] {tier.provider} ({tier.model}) failed before TTFT ({type(exc).__name__}: {exc}) -> failover"
                    )
                    status_code = getattr(exc, "status_code", None)
                    retry_after_s = getattr(exc, "retry_after", None)
                    if status_code not in EWMAHealthTracker.NON_TRANSIENT_STATUS_CODES:
                        self.cooldown_mgr.record_cooldown(
                            tier.provider,
                            tier.model,
                            retry_after_s or tier.cooldown_s,
                        )
                    if self.health_tracker is not None:
                        self.health_tracker.record_failure(
                            tier,
                            status_code=status_code,
                            retry_after_s=retry_after_s,
                        )
                        if is_probe and not probe_completed:
                            self.health_tracker.release_probe(tier, success=False)
                            probe_completed = True
                    last_error = exc
                    continue

        raise AllTiersExhaustedError(
            f"All cascade tiers exhausted or unavailable. Last error: {last_error}"
        )
