"""Structured generation pipeline and shared client telemetry helpers."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, List, Optional

from .models import LLMResponse, PromptStructure
from .transports import GeminiSSETransport, OpenAISSETransport, StreamContext
from .validator import ZeroTokenValidator

if TYPE_CHECKING:
    from .client import FastSmartClient


def models_to_try(client: FastSmartClient, base_model: str) -> List[str]:
    """Builds candidate model sequence respecting pre-configured cascade tiers."""
    if hasattr(client.transport, "tiers") or client.tiers:
        return [base_model]
    return [base_model] + client.fallback_models


def extract_stream_telemetry(
    client: FastSmartClient, ctx: StreamContext, token_count: int
) -> tuple[int, int, int, bool]:
    """Extracts thinking, cached, and total token metrics from StreamContext/transport."""
    thinking_tokens = ctx.thinking_tokens or getattr(
        client.transport, "last_thinking_tokens", 0
    )
    cached_tokens = ctx.cached_tokens or getattr(
        client.transport, "last_cached_tokens", 0
    )
    reported_total_tokens = (
        ctx.total_tokens
        or getattr(client.transport, "last_total_tokens", 0)
        or token_count
    )
    return thinking_tokens, cached_tokens, reported_total_tokens, cached_tokens > 0


def resolve_model_used(
    client: FastSmartClient, ctx: StreamContext, fallback_model: str
) -> tuple[Any, str]:
    """Resolves active CascadeTier (if any) and formatted provider:model name."""
    active_tier = ctx.active_tier or getattr(client.transport, "last_active_tier", None)
    model_used_name = (
        f"{active_tier.provider}:{active_tier.model}" if active_tier else fallback_model
    )
    return active_tier, model_used_name


def _select_response_schema(client: FastSmartClient, prompt: PromptStructure) -> Any:
    if isinstance(client.transport, GeminiSSETransport):
        return prompt.to_gemini_schema()
    if isinstance(client.transport, OpenAISSETransport):
        return prompt.to_openai_schema()
    return prompt.to_gemini_schema() or prompt.to_openai_schema()


async def _lookup_structured_cache(
    client: FastSmartClient,
    prompt: PromptStructure,
    user_payload: str,
    hook_ctx: Any,
    hook_state: Any,
) -> tuple[Optional[str], Optional[LLMResponse]]:
    if client.cache is None:
        return None, None

    from .cache import canonical_cache_key

    schema_dump = (
        prompt.schema_model.model_json_schema()
        if prompt.schema_model is not None
        and hasattr(prompt.schema_model, "model_json_schema")
        else prompt.raw_schema_json
    )
    cache_key = canonical_cache_key(
        prompt_or_messages=user_payload,
        model=client.primary_model,
        schema=schema_dump,
        tools=getattr(prompt, "tools", None),
        system_prefix=prompt.system_prefix,
        thinking_budget=prompt.thinking_budget,
    )
    cached_resp = (
        await client.cache.aget(cache_key)
        if hasattr(client.cache, "aget")
        else client.cache.get(cache_key)
    )
    if cached_resp is None:
        return cache_key, None

    content_str = (
        cached_resp
        if isinstance(cached_resp, str)
        else json.dumps(cached_resp, ensure_ascii=False)
    )
    validator = ZeroTokenValidator(schema_model=prompt.schema_model)
    val_res = validator.validate_with_meta(
        content_str, validation_context=prompt.validation_context
    )
    resp = LLMResponse(
        content=content_str,
        parsed=val_res.parsed or cached_resp,
        ttft_ms=0.0,
        total_latency_s=0.0,
        tokens_per_second=0.0,
        cached_tokens=len(content_str) // 4,
        prompt_cached_tokens=len(content_str) // 4,
        total_tokens=len(content_str) // 4,
        model_used=client.primary_model,
        cache_hit=True,
        repaired=False,
        repaired_locally=val_res.repaired_locally,
    )
    if client.hooks is not None and hook_ctx is not None:
        await client.hooks.emit_cache_hit(hook_ctx, cache_key)
        await client.hooks.emit_response(hook_ctx, hook_state, resp)
    return cache_key, resp


async def _run_repair_cycle(
    client: FastSmartClient,
    prompt: PromptStructure,
    validator: ZeroTokenValidator,
    model: str,
    system_instruction_text: str,
    response_schema: Any,
    full_text: str,
    val_error: Optional[str],
    hook_ctx: Any,
    hook_state: Any,
) -> tuple[bool, Any, str, Optional[str], bool, float, int, float]:
    from .budget import run_guarded_stream

    if client.hooks is not None and hook_ctx is not None:
        await client.hooks.emit_repair(hook_ctx, 1, str(val_error))

    repair_prompt = (
        f"Your previous output violated the schema:\n"
        f"{val_error}\n\n"
        f"Previous invalid text:\n{full_text}\n\n"
        f"Fix the error immediately. Output ONLY valid JSON adhering strictly to the schema."
    )
    in_tok_rep = (len(system_instruction_text) + len(repair_prompt)) // 4
    rep_text, _, rep_lat, _, rep_tok, rep_itl = await run_guarded_stream(
        client.budget_guard,
        client.hooks,
        hook_ctx,
        hook_state,
        model,
        len(system_instruction_text) + len(repair_prompt),
        lambda: client._execute_stream(
            model=model,
            system_prefix=system_instruction_text,
            user_prompt=repair_prompt,
            response_schema=response_schema,
            thinking_budget=prompt.thinking_budget,
            schema_model=prompt.schema_model,
            raw_schema_json=prompt.raw_schema_json,
        ),
        lambda lease, res: lease.commit(input_tokens=in_tok_rep, output_tokens=res[4]),
    )
    if client.sanitize_cjk:
        from .scrubber import sanitize_cjk_leaks

        rep_text = sanitize_cjk_leaks(rep_text)
    rep_res = validator.validate_with_meta(
        rep_text, validation_context=prompt.validation_context
    )
    return (
        rep_res.is_valid,
        rep_res.parsed,
        rep_text,
        rep_res.error,
        rep_res.repaired_locally,
        rep_lat,
        rep_tok,
        rep_itl,
    )


async def generate_structured_impl(
    client: FastSmartClient, prompt: PromptStructure
) -> LLMResponse:
    """Executes structured generation with Radix Prefix Caching & Zero-Token Reality Gate."""
    if getattr(prompt, "tools", None) is not None:
        raise ValueError(
            "Structured Output mode (responseSchema) and Function Calling mode (tools) "
            "cannot be enabled simultaneously for Gemini API (prevents HTTP 400)."
        )

    client.auditor.check_or_raise(
        prompt.system_prefix, strict=prompt.strict_prefix_check
    )

    hook_ctx, hook_state = None, None
    if client.hooks is not None:
        from .hooks import HookContext

        hook_ctx = HookContext(model=client.primary_model)
        hook_state = await client.hooks.emit_request_start(hook_ctx)

    user_payload = prompt.user_payload
    if client.enable_scrubber:
        from .scrubber import scrub_secrets

        user_payload = scrub_secrets(user_payload)

    cache_key, cached_response = await _lookup_structured_cache(
        client, prompt, user_payload, hook_ctx, hook_state
    )
    if cached_response is not None:
        return cached_response

    response_schema = _select_response_schema(client, prompt)
    system_instruction_text = (
        prompt.system_prefix.strip()
        if response_schema is not None
        else prompt.get_frozen_prefix()
    )

    validator = ZeroTokenValidator(schema_model=prompt.schema_model)
    last_error = None

    for model in models_to_try(client, client.primary_model):
        try:
            ctx = StreamContext()
            from .budget import commit_stream_lease, run_guarded_stream

            p_len = len(system_instruction_text) + len(user_payload)
            (
                full_text,
                ttft_ms,
                total_lat,
                tps,
                token_count,
                itl_ms,
            ) = await run_guarded_stream(
                client.budget_guard,
                client.hooks,
                hook_ctx,
                hook_state,
                model,
                p_len,
                lambda: client._execute_stream(
                    model=model,
                    system_prefix=system_instruction_text,
                    user_prompt=user_payload,
                    response_schema=response_schema,
                    thinking_budget=prompt.thinking_budget,
                    schema_model=prompt.schema_model,
                    raw_schema_json=prompt.raw_schema_json,
                    context=ctx,
                ),
                lambda lease, res: commit_stream_lease(
                    lease, ctx, client.transport, p_len, res[4]
                ),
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

            val_res = validator.validate_with_meta(
                full_text, validation_context=prompt.validation_context
            )
            is_valid = val_res.is_valid
            parsed_obj = val_res.parsed
            val_error = val_res.error
            repaired_locally = val_res.repaired_locally
            repaired = False

            if not is_valid and client.max_repair_cycles > 0:
                (
                    rep_valid,
                    rep_parsed,
                    rep_text,
                    rep_err,
                    rep_local,
                    rep_lat,
                    rep_tok,
                    rep_itl,
                ) = await _run_repair_cycle(
                    client,
                    prompt,
                    validator,
                    model,
                    system_instruction_text,
                    response_schema,
                    full_text,
                    val_error,
                    hook_ctx,
                    hook_state,
                )
                full_text = rep_text
                if rep_valid:
                    is_valid = True
                    parsed_obj = rep_parsed
                    repaired = True
                    repaired_locally = rep_local
                    cache_hit = True
                    total_lat = total_lat + rep_lat
                    reported_total_tokens = token_count + rep_tok
                    tps = reported_total_tokens / total_lat if total_lat > 0 else 0.0
                    itl_ms = rep_itl or itl_ms
                else:
                    val_error = rep_err

            if is_valid:
                active_tier, model_used_name = resolve_model_used(client, ctx, model)
                if client.cache is not None and cache_key:
                    prov_name = active_tier.provider if active_tier else "fast-smart"
                    await client.cache.enqueue_set(
                        cache_key=cache_key,
                        response=full_text,
                        provider=prov_name,
                        model=model_used_name,
                    )
                resp = LLMResponse(
                    content=full_text,
                    parsed=parsed_obj,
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
                    repaired=repaired,
                    repaired_locally=repaired_locally,
                )
                if client.hooks is not None and hook_ctx is not None:
                    await client.hooks.emit_response(hook_ctx, hook_state, resp)
                return resp

            last_error = val_error
        except Exception as exc:
            from .budget import BudgetExceededError, UnknownPricingError

            if isinstance(exc, (BudgetExceededError, UnknownPricingError)):
                raise
            last_error = str(exc)
            if hasattr(client.transport, "tiers"):
                break
            continue

    return LLMResponse(
        content="",
        parsed=None,
        model_used="none",
        error=f"All models failed validation or execution. Last error: {last_error}",
    )
