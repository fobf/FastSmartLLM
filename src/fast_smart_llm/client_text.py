"""Tool-calling, plain text completion, and streaming voice-chunker client ops."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, AsyncIterator, Optional

from .client_structured import (
    extract_stream_telemetry,
    models_to_try,
    resolve_model_used,
)
from .models import LLMResponse, PromptStructure
from .transports import StreamContext

if TYPE_CHECKING:
    from .client import FastSmartClient


async def generate_tool_call_impl(
    client: FastSmartClient,
    prompt: PromptStructure,
    tools: Optional[Any] = None,
) -> LLMResponse:
    """Executes a model turn with tools enabled for function calling."""
    active_tools = tools if tools is not None else getattr(prompt, "tools", None)
    system_prefix = prompt.system_prefix.strip()

    client.auditor.check_or_raise(
        prompt.system_prefix, strict=prompt.strict_prefix_check
    )

    clean_user_payload = prompt.user_payload
    if client.enable_scrubber:
        from .scrubber import scrub_secrets

        clean_user_payload = scrub_secrets(clean_user_payload)

    last_error = None
    for model in models_to_try(client, client.primary_model):
        try:
            ctx = StreamContext()
            (
                full_text,
                ttft_ms,
                total_lat,
                tps,
                token_count,
                itl_ms,
            ) = await client._execute_stream(
                model=model,
                system_prefix=system_prefix,
                user_prompt=clean_user_payload,
                response_schema=None,
                thinking_budget=prompt.thinking_budget,
                tools=active_tools,
                context=ctx,
            )

            (
                thinking_tokens,
                cached_tokens,
                reported_total_tokens,
                cache_hit,
            ) = extract_stream_telemetry(client, ctx, token_count)

            if client.sanitize_cjk:
                from .scrubber import sanitize_cjk_leaks

                full_text = sanitize_cjk_leaks(full_text)

            _, model_used_name = resolve_model_used(client, ctx, model)

            return LLMResponse(
                content=full_text,
                parsed=None,
                ttft_ms=ttft_ms,
                total_latency_s=total_lat,
                tokens_per_second=tps,
                cached_tokens=cached_tokens,
                prompt_cached_tokens=cached_tokens,
                thinking_tokens=thinking_tokens,
                inter_token_latency_ms=itl_ms,
                total_tokens=reported_total_tokens,
                model_used=model_used_name,
                cache_hit=cache_hit,
                repaired=False,
            )
        except Exception as exc:
            last_error = str(exc)
            if hasattr(client.transport, "tiers"):
                break
            continue

    return LLMResponse(
        content="",
        parsed=None,
        model_used="none",
        error=f"All models failed execution. Last error: {last_error}",
    )


async def generate_text_impl(
    client: FastSmartClient,
    user_prompt: str,
    system_prefix: str = "",
    model: Optional[str] = None,
    thinking_budget: Optional[int] = None,
    strict_prefix_check: bool = False,
) -> LLMResponse:
    """Generates plain text completion with caching, secret scrubbing, and cascade failover."""
    if system_prefix:
        client.auditor.check_or_raise(system_prefix, strict=strict_prefix_check)

    clean_user_prompt = user_prompt
    if client.enable_scrubber:
        from .scrubber import scrub_secrets

        clean_user_prompt = scrub_secrets(clean_user_prompt)

    target_model = model or client.primary_model
    cache_key = None
    if client.cache is not None:
        from .cache import canonical_cache_key

        cache_key = canonical_cache_key(
            prompt_or_messages=clean_user_prompt,
            model=target_model,
            system_prefix=system_prefix,
            thinking_budget=thinking_budget,
        )
        cached_resp = (
            await client.cache.aget(cache_key)
            if hasattr(client.cache, "aget")
            else client.cache.get(cache_key)
        )
        if cached_resp is not None:
            content_str = (
                cached_resp
                if isinstance(cached_resp, str)
                else (
                    cached_resp["content"]
                    if isinstance(cached_resp, dict) and "content" in cached_resp
                    else json.dumps(cached_resp, ensure_ascii=False)
                    if isinstance(cached_resp, dict)
                    else str(cached_resp)
                )
            )
            return LLMResponse(
                content=content_str,
                parsed=None,
                ttft_ms=0.0,
                total_latency_s=0.0,
                tokens_per_second=0.0,
                cached_tokens=len(content_str) // 4,
                prompt_cached_tokens=len(content_str) // 4,
                total_tokens=len(content_str) // 4,
                model_used=target_model,
                cache_hit=True,
                repaired=False,
            )

    last_error = None
    for m in models_to_try(client, target_model):
        try:
            ctx = StreamContext()
            (
                full_text,
                ttft_ms,
                total_lat,
                tps,
                token_count,
                itl_ms,
            ) = await client._execute_stream(
                model=m,
                system_prefix=system_prefix,
                user_prompt=clean_user_prompt,
                response_schema=None,
                thinking_budget=thinking_budget,
                context=ctx,
            )

            (
                thinking_tokens,
                cached_tokens,
                reported_total_tokens,
                cache_hit,
            ) = extract_stream_telemetry(client, ctx, token_count)

            if client.sanitize_cjk:
                from .scrubber import sanitize_cjk_leaks

                full_text = sanitize_cjk_leaks(full_text)

            active_tier, model_used_name = resolve_model_used(client, ctx, m)

            if client.cache is not None and cache_key:
                prov_name = active_tier.provider if active_tier else "fast-smart"
                await client.cache.enqueue_set(
                    cache_key=cache_key,
                    response=full_text,
                    provider=prov_name,
                    model=model_used_name,
                )

            return LLMResponse(
                content=full_text,
                parsed=None,
                ttft_ms=ttft_ms,
                total_latency_s=total_lat,
                tokens_per_second=tps,
                cached_tokens=cached_tokens,
                prompt_cached_tokens=cached_tokens,
                thinking_tokens=thinking_tokens,
                inter_token_latency_ms=itl_ms,
                total_tokens=reported_total_tokens,
                model_used=model_used_name,
                cache_hit=cache_hit,
                repaired=False,
            )
        except Exception as exc:
            last_error = str(exc)
            if hasattr(client.transport, "tiers"):
                break
            continue

    return LLMResponse(
        content="",
        parsed=None,
        model_used="none",
        error=f"All models failed execution. Last error: {last_error}",
    )


async def stream_impl(
    client: FastSmartClient,
    prompt: PromptStructure,
    max_words: Optional[int] = None,
    enable_scrubber: bool = True,
    model: Optional[str] = None,
) -> AsyncIterator[str]:
    """Streams clean text deltas for real-time voice synthesis and chunkers."""
    system_prefix = prompt.get_frozen_prefix()
    client.auditor.check_or_raise(system_prefix, strict=prompt.strict_prefix_check)

    clean_user_prompt = prompt.user_payload
    if client.enable_scrubber and enable_scrubber:
        from .scrubber import scrub_secrets

        clean_user_prompt = scrub_secrets(clean_user_prompt)

    from .scrubber import StreamingTagScrubber

    tag_scrubber = StreamingTagScrubber(sanitize_cjk=client.sanitize_cjk)

    target_model = model or client.primary_model
    candidates = models_to_try(client, target_model)

    word_count = 0
    sentence_end_chars = {".", "!", "?", "…", "。"}
    yielded_any = False
    effective_max_words = (
        int(max_words) if (max_words is not None and int(max_words) > 0) else None
    )

    for model_candidate in candidates:
        try:
            gen = client.transport.stream_chunks(
                model=model_candidate,
                system_prompt=system_prefix,
                user_prompt=clean_user_prompt,
                thinking_budget=prompt.thinking_budget,
                tools=getattr(prompt, "tools", None),
            )
            async for raw_chunk in gen:
                clean_chunk = tag_scrubber.feed(raw_chunk)
                if not clean_chunk:
                    continue

                yielded_any = True

                if effective_max_words is not None:
                    words = clean_chunk.split()
                    word_count += len(words)
                    yield clean_chunk
                    if (
                        word_count >= effective_max_words
                        and any(c in clean_chunk for c in sentence_end_chars)
                    ) or (word_count >= int(effective_max_words * 1.5)):
                        return
                else:
                    yield clean_chunk

            flushed = tag_scrubber.flush()
            if flushed:
                yield flushed
            return
        except Exception:
            if (
                yielded_any
                or hasattr(client.transport, "tiers")
                or model_candidate == candidates[-1]
            ):
                raise
            continue
