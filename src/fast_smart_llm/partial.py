"""Incremental partial JSON streaming and recursive Partial[T] construction."""
from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import (
    Any,
    AsyncIterator,
    Generic,
    Optional,
    Type,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

from pydantic import BaseModel

T = TypeVar("T")


@dataclass
class PartialChunk(Generic[T]):
    """Single emitted chunk from FastSmartClient.stream_partial()."""

    data: Optional[T]
    raw_text: str
    is_final: bool = False
    repaired_locally: bool = False
    error: Optional[str] = None


def _strip_preamble_and_fence(raw: str) -> str:
    """Finds the start of JSON content after optional prose or ```json fence."""
    fence_idx = raw.find("```")
    if fence_idx != -1:
        newline_idx = raw.find("\n", fence_idx)
        if newline_idx != -1:
            after = raw[newline_idx + 1 :]
            for idx, ch in enumerate(after):
                if ch in "{[":
                    return after[idx:]
    for idx, ch in enumerate(raw):
        if ch in "{[":
            return raw[idx:]
    return ""


def _trim_incomplete_escape(s: str) -> str:
    """Removes a trailing incomplete backslash or \\uXXXX escape before closing quotes."""
    if not s:
        return s
    # Count consecutive trailing backslashes
    bs_count = 0
    for ch in reversed(s):
        if ch == "\\":
            bs_count += 1
        else:
            break
    if bs_count % 2 == 1:
        return s[:-1]
    # Check incomplete \uXXXX at end (within last 5 chars)
    u_idx = s.rfind("\\u")
    if u_idx != -1 and len(s) - u_idx < 6:
        tail = s[u_idx + 2 :]
        if all(c in "0123456789abcdefABCDEF" for c in tail):
            return s[:u_idx]
    return s


def close_partial_json(raw: str) -> Optional[str]:
    """Best-effort O(N) closer for an incomplete streaming JSON object or array."""
    src = _strip_preamble_and_fence(raw)
    if not src:
        return None

    # Strip trailing closing fence if complete/partial ``` arrived
    if src.endswith("```"):
        src = src[:-3].rstrip()

    stack: list[str] = []
    in_string = False
    escape = False
    # Track container expectations to drop dangling keys or trailing commas
    # Each frame: (char '{' or '[', state)
    # For '{': state in {'key_or_end', 'colon', 'value', 'comma_or_end'}
    states: list[str] = []
    last_safe_end = 0
    key_start_idx: Optional[int] = None

    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
                if states and states[-1] == "key":
                    states[-1] = "colon"
                elif states and states[-1] == "value":
                    states[-1] = "comma_or_end"
                    last_safe_end = i + 1
                elif stack and stack[-1] == "[":
                    last_safe_end = i + 1
            i += 1
            continue

        if ch in " \t\r\n":
            i += 1
            continue

        if ch == '"':
            in_string = True
            if states and states[-1] == "key_or_end":
                key_start_idx = i
                states[-1] = "key"
            elif states and states[-1] == "colon":
                # Unexpected string where colon was expected
                return None
            i += 1
            continue

        if ch == ":" and states and states[-1] == "colon":
            states[-1] = "value"
            i += 1
            continue

        if ch == ",":
            if states and states[-1] == "comma_or_end":
                states[-1] = "key_or_end"
                key_start_idx = None
                i += 1
                continue
            if stack and stack[-1] == "[":
                i += 1
                continue

        if ch in "{[":
            if states and states[-1] == "value":
                states[-1] = "comma_or_end"
            stack.append(ch)
            states.append("key_or_end" if ch == "{" else "array")
            last_safe_end = i + 1
            i += 1
            continue

        if ch in "}]":
            if stack and (
                (ch == "}" and stack[-1] == "{") or (ch == "]" and stack[-1] == "[")
            ):
                stack.pop()
                states.pop()
                last_safe_end = i + 1
                if not stack:
                    return src[: i + 1]
            i += 1
            continue

        # Scalar value token (number, true, false, null)
        if (states and states[-1] == "value") or (stack and stack[-1] == "["):
            start_tok = i
            while i < n and src[i] not in ",}] \t\r\n":
                i += 1
            tok = src[start_tok:i]
            # If token is complete valid JSON scalar, mark safe end
            if tok in ("true", "false", "null") or _is_complete_number(tok):
                if states and states[-1] == "value":
                    states[-1] = "comma_or_end"
                last_safe_end = i
            continue

        i += 1

    # End of stream reached while still open
    if in_string:
        if states and states[-1] == "key" and key_start_idx is not None:
            # Drop incomplete key
            prefix = src[:key_start_idx].rstrip()
            if prefix.endswith(","):
                prefix = prefix[:-1]
            stack_to_close = stack
            return prefix + "".join(
                "}" if c == "{" else "]" for c in reversed(stack_to_close)
            )
        # String value: trim incomplete escape and close quote
        repaired = _trim_incomplete_escape(src) + '"'
        return repaired + "".join("}" if c == "{" else "]" for c in reversed(stack))

    # Not in string: if dangling key/colon/value_prefix/comma, rollback to last_safe_end
    prefix = src[:last_safe_end].rstrip()
    if prefix.endswith(","):
        prefix = prefix[:-1]
    # Recompute open brackets for prefix
    return _close_unclosed_brackets(prefix)


def _is_complete_number(tok: str) -> bool:
    if not tok or tok.endswith((".", "-", "+", "e", "E")):
        return False
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _close_unclosed_brackets(prefix: str) -> Optional[str]:
    if not prefix:
        return None
    stack: list[str] = []
    in_str = False
    esc = False
    for ch in prefix:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append(ch)
            elif ch == "}" and stack and stack[-1] == "{":
                stack.pop()
            elif ch == "]" and stack and stack[-1] == "[":
                stack.pop()
    return prefix + "".join("}" if c == "{" else "]" for c in reversed(stack))


def _unwrap_model_type(annotation: Any) -> Optional[Type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    origin = get_origin(annotation)
    if origin is Union:
        for arg in get_args(annotation):
            if isinstance(arg, type) and issubclass(arg, BaseModel):
                return arg
    return None


def construct_partial_model(model_cls: Type[T], data: Any) -> T:
    """Recursively builds a partial BaseModel via model_construct without strict validation."""
    if not isinstance(data, dict) or not (
        isinstance(model_cls, type) and issubclass(model_cls, BaseModel)
    ):
        return data  # type: ignore[return-value]

    fields_out: dict[str, Any] = {}
    for name, field_info in model_cls.model_fields.items():
        if name not in data:
            continue
        val = data[name]
        ann = field_info.annotation
        sub_model = _unwrap_model_type(ann)
        if sub_model is not None and isinstance(val, dict):
            fields_out[name] = construct_partial_model(sub_model, val)
        elif get_origin(ann) in (list, tuple) and isinstance(val, list):
            args = get_args(ann)
            item_model = _unwrap_model_type(args[0]) if args else None
            if item_model is not None:
                fields_out[name] = [
                    construct_partial_model(item_model, item)
                    if isinstance(item, dict)
                    else item
                    for item in val
                ]
            else:
                fields_out[name] = val
        else:
            fields_out[name] = val
    return model_cls.model_construct(**fields_out)  # type: ignore[return-value]


async def stream_partial_impl(
    client: Any,
    prompt: Any,
    *,
    throttle_ms: float = 50.0,
) -> AsyncIterator[PartialChunk[Any]]:
    """Executes streaming structured generation emitting interim PartialChunks.

    Note: Once the first partial chunk is emitted, mid-stream cascade failover
    and post-hoc repair are disabled so callers do not observe conflicting updates.
    """
    from .budget import BudgetExceededError, UnknownPricingError
    from .client import GeminiSSETransport, OpenAISSETransport, StreamContext
    from .hooks import HookContext
    from .validator import ZeroTokenValidator

    if getattr(prompt, "tools", None) is not None:
        raise ValueError("Structured stream_partial() cannot be used with tools.")

    client.auditor.check_or_raise(
        prompt.system_prefix, strict=prompt.strict_prefix_check
    )

    user_payload = prompt.user_payload
    if client.enable_scrubber:
        from .scrubber import scrub_secrets

        user_payload = scrub_secrets(user_payload)

    if isinstance(client.transport, GeminiSSETransport):
        response_schema = prompt.to_gemini_schema()
    elif isinstance(client.transport, OpenAISSETransport):
        response_schema = prompt.to_openai_schema()
    else:
        response_schema = prompt.to_gemini_schema() or prompt.to_openai_schema()

    sys_text = (
        prompt.system_prefix.strip()
        if response_schema is not None
        else prompt.get_frozen_prefix()
    )

    hook_ctx = (
        HookContext(model=client.primary_model) if client.hooks is not None else None
    )
    hook_state = (
        await client.hooks.emit_request_start(hook_ctx)
        if client.hooks is not None and hook_ctx is not None
        else None
    )

    from contextlib import nullcontext

    lease_cm = (
        client.budget_guard.reserve(
            client.primary_model,
            prompt_chars=len(sys_text) + len(user_payload),
        )
        if client.budget_guard is not None
        else nullcontext(None)
    )

    buffer = ""
    last_snapshot_str: Optional[str] = None
    last_emit_t = 0.0
    ctx = StreamContext()
    t0 = time.perf_counter()
    ttft_ms = 0.0

    try:
        async with lease_cm as lease:
            try:
                async for piece in client.transport.stream_chunks(
                    model=client.primary_model,
                    system_prompt=sys_text,
                    user_prompt=user_payload,
                    response_schema=response_schema,
                    thinking_budget=prompt.thinking_budget,
                    schema_model=prompt.schema_model,
                    raw_schema_json=prompt.raw_schema_json,
                    context=ctx,
                ):
                    if not piece:
                        continue
                    if not buffer:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    buffer += piece

                    now = time.perf_counter()
                    if throttle_ms > 0 and (now - last_emit_t) * 1000.0 < throttle_ms:
                        continue

                    closed = close_partial_json(buffer)
                    if not closed:
                        continue
                    try:
                        parsed_dict = json.loads(closed)
                    except json.JSONDecodeError:
                        continue

                    snap_key = json.dumps(
                        parsed_dict, sort_keys=True, ensure_ascii=False
                    )
                    if snap_key == last_snapshot_str:
                        continue
                    last_snapshot_str = snap_key
                    last_emit_t = now

                    interim_obj = (
                        construct_partial_model(prompt.schema_model, parsed_dict)
                        if prompt.schema_model is not None
                        else parsed_dict
                    )
                    yield PartialChunk(
                        data=interim_obj,
                        raw_text=buffer,
                        is_final=False,
                    )
            except Exception as err:
                if client.hooks is not None and hook_ctx is not None:
                    await client.hooks.emit_error(hook_ctx, hook_state, err)
                raise

            if lease is not None:
                c_tok = ctx.cached_tokens or getattr(
                    client.transport, "last_cached_tokens", 0
                )
                t_tok = ctx.total_tokens or getattr(
                    client.transport, "last_total_tokens", 0
                )
                in_tok = max(c_tok, (len(sys_text) + len(user_payload)) // 4)
                out_tok = max(0, t_tok - in_tok) if t_tok else max(1, len(buffer) // 4)
                lease.commit(
                    input_tokens=in_tok, output_tokens=out_tok, cached_tokens=c_tok
                )

    except (BudgetExceededError, UnknownPricingError) as b_err:
        if client.hooks is not None and hook_ctx is not None:
            await client.hooks.emit_budget_exceeded(hook_ctx, b_err)
            await client.hooks.emit_error(hook_ctx, hook_state, b_err)
        raise

    # Final strict validation with validation_context
    if client.sanitize_cjk:
        from .scrubber import sanitize_cjk_leaks

        buffer = sanitize_cjk_leaks(buffer)

    validator = ZeroTokenValidator(schema_model=prompt.schema_model)
    val_res = validator.validate_with_meta(
        buffer, validation_context=prompt.validation_context
    )

    if client.hooks is not None and hook_ctx is not None:
        from .models import LLMResponse

        resp = LLMResponse(
            content=buffer,
            parsed=val_res.parsed,
            ttft_ms=ttft_ms,
            total_latency_s=time.perf_counter() - t0,
            model_used=client.primary_model,
            repaired_locally=val_res.repaired_locally,
            error=val_res.error if not val_res.is_valid else None,
        )
        await client.hooks.emit_response(hook_ctx, hook_state, resp)

    yield PartialChunk(
        data=val_res.parsed if val_res.is_valid else None,
        raw_text=buffer,
        is_final=True,
        repaired_locally=val_res.repaired_locally,
        error=None if val_res.is_valid else val_res.error,
    )
