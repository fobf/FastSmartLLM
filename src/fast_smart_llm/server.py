"""FastAPI Server exposing OpenAI-compatible endpoints for FastSmartLLM.
Provides /v1/chat/completions (streaming SSE & non-streaming), /v1/models, and /health.
Enables instant plug-and-play with Cherry Studio, Cursor, Claude Dev, and developer tools.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional
import uuid

try:
    from fastapi import FastAPI, HTTPException, Request, status
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse
except ImportError as e:
    raise ImportError(
        "Optional dependencies 'fastapi' and 'pydantic' are required for fast_smart_llm.server. "
        "Install them via 'pip install fast-smart-llm[server]'."
    ) from e

from .cache import ResponseCache, canonical_cache_key
from .cascade import (
    AllTiersExhaustedError,
    CascadeTier,
    CascadeTransport,
    TierCooldownManager,
)
from .scrubber import (
    ScrubberLoggingFilter,
    sanitize_cjk_leaks,
    scrub_secrets,
)
from .server_messages import (
    ChatCompletionRequest,
    ChatMessage as ChatMessage,
    build_scrubbed_messages,
    extract_system_and_user_prompts,
)

logger = logging.getLogger("fast_smart_llm.server")


def configure_server_logging() -> None:
    """Configures server logging and attaches ScrubberLoggingFilter without mutating on import."""
    if not logging.root.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
    for h in logging.root.handlers:
        if not any(isinstance(f, ScrubberLoggingFilter) for f in h.filters):
            h.addFilter(ScrubberLoggingFilter())
    if not any(isinstance(f, ScrubberLoggingFilter) for f in logger.filters):
        logger.addFilter(ScrubberLoggingFilter())


# Extracted to .server_messages and re-exported here for backwards compatibility.


def _try_parse_transport_tool_call(chunk: str) -> Optional[tuple[str, Any]]:
    """Detects serialized tool calls emitted by transports: {'tool': ..., 'args': ...}."""
    stripped = chunk.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and isinstance(obj.get("tool"), str) and "args" in obj:
        return obj["tool"], obj["args"]
    return None


def build_default_cascade_tiers() -> List[CascadeTier]:
    """Constructs default multi-tier cascade using environment variables."""
    tiers: List[CascadeTier] = []

    gemini_key = os.environ.get("GEMINI_API_KEY")
    if gemini_key:
        tiers.append(
            CascadeTier(
                provider="gemini",
                model="gemini-flash-lite-latest",
                api_key=gemini_key,
                supports_native_schema=True,
            )
        )
        tiers.append(
            CascadeTier(
                provider="gemini",
                model="gemini-2.5-flash",
                api_key=gemini_key,
                supports_native_schema=True,
            )
        )
        tiers.append(
            CascadeTier(
                provider="gemini",
                model="gemini-flash-latest",
                api_key=gemini_key,
                supports_native_schema=True,
            )
        )

    groq_key = os.environ.get("GROQ_API_KEY")
    if groq_key:
        tiers.append(
            CascadeTier(
                provider="groq",
                model="openai/gpt-oss-20b",
                api_key=groq_key,
                supports_native_schema=True,
            )
        )

    cerebras_key = os.environ.get("CEREBRAS_API_KEY")
    if cerebras_key:
        tiers.append(
            CascadeTier(
                provider="cerebras",
                model="llama3.1-70b",
                api_key=cerebras_key,
                supports_native_schema=False,  # Graceful schema degradation
            )
        )

    cloudflare_key = os.environ.get("CLOUDFLARE_API_KEY") or os.environ.get(
        "CF_API_TOKEN"
    )
    if cloudflare_key:
        cf_account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
        tiers.append(
            CascadeTier(
                provider="cloudflare",
                model="@cf/meta/llama-3.1-8b-instruct",
                api_key=cloudflare_key,
                base_url=f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/v1"
                if cf_account
                else None,
                supports_native_schema=False,
            )
        )

    deepseek_key = os.environ.get("DEEPSEEK_API_KEY")
    if deepseek_key:
        tiers.append(
            CascadeTier(
                provider="deepseek",
                model="deepseek-chat",
                api_key=deepseek_key,
                supports_native_schema=True,
            )
        )

    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        tiers.append(
            CascadeTier(
                provider="openai",
                model="gpt-4o-mini",
                api_key=openai_key,
                supports_native_schema=True,
            )
        )

    # If no keys in env, supply mock tier for offline / local testing
    if not tiers:
        from .client import MockTransport

        tiers.append(
            CascadeTier(
                provider="mock",
                model="mock-fast-model",
                transport=MockTransport(
                    responses=[['{"status": "ok", "message": "Cascade Proxy online"}']]
                ),
            )
        )

    return tiers


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_server_logging()
    db_path = os.environ.get("FAST_SMART_CACHE_DB", "cache/response_cache.db")
    cache = ResponseCache(db_path=db_path)
    await cache.start_writer()
    prune_task = asyncio.create_task(cache.periodic_prune_loop(interval_sec=600.0))

    app.state.cache = cache
    app.state.prune_task = prune_task
    app.state.cooldown_mgr = TierCooldownManager()
    app.state.tiers = build_default_cascade_tiers()
    app.state.transport = CascadeTransport(
        tiers=app.state.tiers, cooldown_manager=app.state.cooldown_mgr
    )

    logger.info("[FastSmartLLM Server] Lifespan initialized successfully.")
    try:
        yield
    finally:
        prune_task.cancel()
        try:
            await prune_task
        except asyncio.CancelledError as exc:
            logger.debug("Periodic cache prune task cancelled during shutdown: %s", exc)
        transport = getattr(app.state, "transport", None)
        if transport is not None and hasattr(transport, "aclose"):
            await transport.aclose()
        await cache.aclose()


_DOCS_ENABLED = os.environ.get("FAST_SMART_ENABLE_DOCS", "").strip().lower() in (
    "1",
    "true",
    "yes",
)

app = FastAPI(
    title="FastSmartLLM Server",
    version="0.2.0",
    description="OpenAI-compatible high-throughput cascade proxy with SQLite WAL cache & reality gate.",
    lifespan=lifespan,
    docs_url="/docs" if _DOCS_ENABLED else None,
    redoc_url="/redoc" if _DOCS_ENABLED else None,
    openapi_url="/openapi.json" if _DOCS_ENABLED else None,
)


def _parse_cors_origins() -> List[str]:
    raw = os.environ.get("FAST_SMART_CORS_ORIGINS", "")
    return [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _extract_provided_key(request: Request) -> str:
    """Extracts API key from Authorization Bearer or X-API-Key with explicit header precedence."""
    auth_header = request.headers.get("authorization")
    if auth_header is not None:
        parts = auth_header.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
        return ""
    return request.headers.get("x-api-key", "").strip()


def _check_server_auth(request: Request) -> None:
    """Fail-closed Bearer / X-API-Key auth via FAST_SMART_API_KEY (or FAST_SMART_SERVER_API_KEY)."""
    import secrets

    expected_key = (
        os.environ.get("FAST_SMART_API_KEY")
        or os.environ.get("FAST_SMART_SERVER_API_KEY")
        or ""
    ).strip()
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server API key not configured",
        )
    provided_key = _extract_provided_key(request)
    if not provided_key or not secrets.compare_digest(provided_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/health/details")
async def health_details(request: Request):
    _check_server_auth(request)
    cache: ResponseCache = request.app.state.cache
    cooldown_mgr: TierCooldownManager = request.app.state.cooldown_mgr
    tiers: List[CascadeTier] = request.app.state.tiers

    active_tiers_status = []
    for t in tiers:
        is_cooling = cooldown_mgr.is_cooling_down(t.provider, t.model)
        active_tiers_status.append(
            {
                "provider": t.provider,
                "model": t.model,
                "status": "cooling_down" if is_cooling else "healthy",
                "remaining_cooldown_s": round(
                    cooldown_mgr.get_remaining_cooldown(t.provider, t.model), 1
                ),
            }
        )

    return {
        "status": "healthy",
        "cache": cache.get_telemetry(),
        "cascade_tiers": active_tiers_status,
    }


@app.get("/v1/models")
async def list_models(request: Request):
    _check_server_auth(request)
    tiers: List[CascadeTier] = request.app.state.tiers
    model_ids = ["fast-smart-auto", "cascade-fast", "cascade-smart"]
    for t in tiers:
        model_ids.append(f"{t.provider}/{t.model}")
        if t.model not in model_ids:
            model_ids.append(t.model)

    data = [
        {
            "id": m_id,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "fast-smart-llm",
        }
        for m_id in model_ids
    ]
    return {"object": "list", "data": data}


def _extract_tenant_id(request: Request) -> Optional[str]:
    """Derives an isolated cache tenant key from normalized API key without storing secrets."""
    import hashlib

    provided_key = _extract_provided_key(request)
    if not provided_key:
        return None
    return hashlib.sha256(provided_key.encode("utf-8")).hexdigest()[:16]


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request):
    _check_server_auth(request)
    from .transports import StreamContext

    cache: ResponseCache = request.app.state.cache
    transport: CascadeTransport = request.app.state.transport

    # 1. Secret Scrubbing & Prompt Extraction
    system_prompt, user_prompt = extract_system_and_user_prompts(body.messages)
    system_prompt = scrub_secrets(system_prompt)
    scrubbed_user_prompt = scrub_secrets(user_prompt)
    scrubbed_messages = build_scrubbed_messages(body.messages)

    # 2. Check Cache (skip non-deterministic sampling temperature > 0.2; isolate by tenant)
    cache_allowed = body.temperature is None or body.temperature <= 0.2
    raw_msgs = [m.model_dump() for m in body.messages]
    cache_key = canonical_cache_key(
        prompt_or_messages=raw_msgs,
        model=body.model,
        temperature=body.temperature,
        tools=body.tools,
        schema=body.response_format,
        tenant_id=_extract_tenant_id(request),
    )

    cached_resp = await cache.aget(cache_key) if cache_allowed else None
    if cached_resp is not None:
        logger.info(f"[Server] Cache hit for {cache_key[:12]}")
        content_text = (
            cached_resp.get("content", "")
            if isinstance(cached_resp, dict)
            else str(cached_resp)
        )
        cached_tool_calls = (
            cached_resp.get("tool_calls") if isinstance(cached_resp, dict) else None
        )
        cached_finish_reason = "tool_calls" if cached_tool_calls else "stop"

        if body.stream:

            async def cached_stream_gen():
                chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                if content_text:
                    chunk_obj = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": body.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": content_text},
                                "finish_reason": None if cached_tool_calls else "stop",
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n"
                if cached_tool_calls:
                    tc_deltas = [
                        {"index": i, **tc} for i, tc in enumerate(cached_tool_calls)
                    ]
                    tc_chunk = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": body.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"tool_calls": tc_deltas},
                                "finish_reason": "tool_calls",
                            }
                        ],
                    }
                    yield f"data: {json.dumps(tc_chunk, ensure_ascii=False)}\n\n"
                elif not content_text:
                    empty_chunk = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": body.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": ""},
                                "finish_reason": "stop",
                            }
                        ],
                    }
                    yield f"data: {json.dumps(empty_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                cached_stream_gen(), media_type="text/event-stream"
            )
        else:
            message_obj: Dict[str, Any] = (
                {
                    "role": "assistant",
                    "content": content_text or None,
                    "tool_calls": cached_tool_calls,
                }
                if cached_tool_calls
                else {"role": "assistant", "content": content_text}
            )
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.model,
                "choices": [
                    {
                        "index": 0,
                        "message": message_obj,
                        "finish_reason": cached_finish_reason,
                    }
                ],
                "usage": {
                    "cached_tokens": len(content_text) // 4,
                    "total_tokens": len(content_text) // 4,
                },
            }

    # 3. Stream vs Non-Stream Execution across Cascade
    effective_system_prompt = system_prompt
    response_schema = None
    extra_transport_kwargs: Dict[str, Any] = {}
    if body.temperature is not None:
        extra_transport_kwargs["temperature"] = body.temperature
    if body.max_tokens is not None:
        extra_transport_kwargs["max_tokens"] = body.max_tokens

    if body.response_format:
        fmt_type = body.response_format.get("type")
        if fmt_type == "json_schema":
            response_schema = body.response_format.get("json_schema", {}).get("schema")
        elif fmt_type == "json_object":
            extra_transport_kwargs["response_format"] = body.response_format
            if "json" not in effective_system_prompt.lower():
                effective_system_prompt = (
                    f"{effective_system_prompt}\n\n"
                    "You MUST respond ONLY with a valid JSON object."
                ).strip()

    if body.stream:

        async def stream_generator():
            accumulated: List[str] = []
            accumulated_tool_calls: List[Dict[str, Any]] = []
            tool_call_index = 0
            chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            req_ctx = StreamContext()
            try:
                stream_gen = transport.stream_chunks(
                    model=body.model,
                    system_prompt=effective_system_prompt,
                    user_prompt=scrubbed_user_prompt,
                    response_schema=response_schema,
                    tools=body.tools,
                    context=req_ctx,
                    messages=scrubbed_messages,
                    **extra_transport_kwargs,
                )
                async for chunk in stream_gen:
                    if not chunk:
                        continue
                    parsed_tc = (
                        _try_parse_transport_tool_call(chunk) if body.tools else None
                    )
                    if parsed_tc is not None:
                        t_name, t_args = parsed_tc
                        call_id = f"call_{uuid.uuid4().hex[:12]}"
                        args_str = (
                            json.dumps(t_args, ensure_ascii=False)
                            if isinstance(t_args, (dict, list))
                            else str(t_args)
                        )
                        tc_entry = {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": t_name, "arguments": args_str},
                        }
                        accumulated_tool_calls.append(tc_entry)
                        tc_delta = {"index": tool_call_index, **tc_entry}
                        tool_call_index += 1
                        payload = {
                            "id": chunk_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": body.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"tool_calls": [tc_delta]},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    else:
                        sanitized_chunk = (
                            sanitize_cjk_leaks(chunk)
                            if getattr(request.app.state, "sanitize_cjk", False)
                            else chunk
                        )
                        accumulated.append(sanitized_chunk)
                        payload = {
                            "id": chunk_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": body.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": sanitized_chunk},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

                final_text = "".join(accumulated)
                if cache_allowed:
                    cache_payload: Dict[str, Any] = {"content": final_text}
                    if accumulated_tool_calls:
                        cache_payload["tool_calls"] = accumulated_tool_calls
                    await cache.enqueue_set(
                        cache_key=cache_key,
                        response=cache_payload,
                        provider=req_ctx.active_tier.provider
                        if req_ctx.active_tier
                        else "cascade",
                        model=req_ctx.active_tier.model
                        if req_ctx.active_tier
                        else body.model,
                    )

                finish_reason = "tool_calls" if accumulated_tool_calls else "stop"
                yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': body.model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish_reason}]}, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            except AllTiersExhaustedError as exc:
                logger.warning("[Server] All cascade tiers exhausted (stream): %s", exc)
                err_payload = {
                    "error": {
                        "message": "All cascade tiers exhausted or unavailable",
                        "type": "all_tiers_exhausted",
                        "code": 502,
                    }
                }
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as exc:
                logger.error(f"[Server] Unexpected stream error: {exc}", exc_info=True)
                err_payload = {
                    "error": {
                        "message": "Internal server error",
                        "type": "internal_error",
                        "code": 500,
                    }
                }
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(
            stream_generator(),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
        )
    else:
        # Non-streaming
        accumulated: List[str] = []
        accumulated_tool_calls: List[Dict[str, Any]] = []
        req_ctx = StreamContext()
        try:
            stream_gen = transport.stream_chunks(
                model=body.model,
                system_prompt=effective_system_prompt,
                user_prompt=scrubbed_user_prompt,
                response_schema=response_schema,
                tools=body.tools,
                context=req_ctx,
                messages=scrubbed_messages,
                **extra_transport_kwargs,
            )
            async for chunk in stream_gen:
                if not chunk:
                    continue
                parsed_tc = (
                    _try_parse_transport_tool_call(chunk) if body.tools else None
                )
                if parsed_tc is not None:
                    t_name, t_args = parsed_tc
                    args_str = (
                        json.dumps(t_args, ensure_ascii=False)
                        if isinstance(t_args, (dict, list))
                        else str(t_args)
                    )
                    accumulated_tool_calls.append(
                        {
                            "id": f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {"name": t_name, "arguments": args_str},
                        }
                    )
                else:
                    accumulated.append(chunk)

            raw_full_text = "".join(accumulated)
            full_text = (
                sanitize_cjk_leaks(raw_full_text)
                if getattr(request.app.state, "sanitize_cjk", False)
                else raw_full_text
            )
            tier_used = req_ctx.active_tier

            if cache_allowed:
                cache_payload = {"content": full_text}
                if accumulated_tool_calls:
                    cache_payload["tool_calls"] = accumulated_tool_calls
                await cache.enqueue_set(
                    cache_key=cache_key,
                    response=cache_payload,
                    provider=tier_used.provider if tier_used else "cascade",
                    model=tier_used.model if tier_used else body.model,
                )

            message_obj = (
                {
                    "role": "assistant",
                    "content": full_text or None,
                    "tool_calls": accumulated_tool_calls,
                }
                if accumulated_tool_calls
                else {"role": "assistant", "content": full_text}
            )
            finish_reason = "tool_calls" if accumulated_tool_calls else "stop"

            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": tier_used.model if tier_used else body.model,
                "choices": [
                    {
                        "index": 0,
                        "message": message_obj,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "total_tokens": req_ctx.total_tokens or len(full_text) // 4,
                    "cached_tokens": req_ctx.cached_tokens,
                },
            }
        except AllTiersExhaustedError as exc:
            logger.warning("[Server] All cascade tiers exhausted (non-stream): %s", exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="All cascade tiers exhausted or unavailable",
                headers={"X-Cascade-Error": "All cascade tiers exhausted"},
            )
        except Exception as exc:
            logger.error(f"[Server] Unexpected non-stream error: {exc}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Internal server error",
            )
