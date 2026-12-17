"""Shared transport contracts and per-request stream context for FastSmartLLM."""
from dataclasses import dataclass, field
import random
import logging
import json
import copy
import asyncio
from typing import Any, AsyncIterator, Dict, List, Optional, Protocol

logger = logging.getLogger(__name__)


@dataclass
class StreamContext:
    """Per-request mutable telemetry and state for a single streaming call."""

    thinking_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    active_tier: Optional[Any] = None


@dataclass
class TransportRequest:
    """Unified request contract for all LLMTransport implementations."""

    model: str
    system_prompt: str
    user_prompt: str
    response_schema: Optional[dict] = None
    thinking_budget: Optional[int] = None
    tools: Optional[Any] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    response_format: Optional[dict] = None
    schema_model: Optional[Any] = None
    raw_schema_json: Optional[str] = None
    context: Optional[StreamContext] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class LLMTransport(Protocol):
    """Protocol for LLM communication (live or mock)."""

    async def stream_chunks(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: Optional[dict] = None,
        thinking_budget: Optional[int] = None,
        tools: Optional[List[dict[str, Any]]] = None,
        context: Optional[StreamContext] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        ...


class _PooledSessionMixin:
    """Provides loop-aware aiohttp.ClientSession pooling and async cleanup."""

    _session: Any = None
    _session_loop: Any = None

    async def _get_session(self, timeout: Any) -> tuple[Any, bool]:
        """Returns (session, should_close_per_call) with loop-aware pooling."""
        import aiohttp

        loop = asyncio.get_running_loop()
        if getattr(aiohttp.ClientSession, "__name__", "") != "ClientSession":
            return aiohttp.ClientSession(timeout=timeout), True
        if (
            self._session is None
            or getattr(self._session, "closed", False)
            or self._session_loop is not loop
        ):
            if self._session is not None and not getattr(self._session, "closed", True):
                try:
                    await self._session.close()
                except Exception as exc:
                    logger.debug("Failed closing stale aiohttp session: %s", exc)
            self._session = aiohttp.ClientSession(timeout=timeout)
            self._session_loop = loop
        return self._session, False

    async def aclose(self) -> None:
        if self._session is not None and not getattr(self._session, "closed", True):
            await self._session.close()
        self._session = None
        self._session_loop = None


class GeminiSSETransport(_PooledSessionMixin):
    """Native SSE stream transport for Google Gemini API with system_instruction and thinking guard."""

    def __init__(
        self,
        api_key: str,
        timeout_s: float = 30.0,
        extra_headers: Optional[Dict[str, str]] = None,
    ):
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.extra_headers: Dict[str, str] = (
            dict(extra_headers) if extra_headers else {}
        )
        self.last_thinking_tokens: int = 0
        self.last_cached_tokens: int = 0
        self.last_total_tokens: int = 0
        self._session: Any = None
        self._session_loop: Any = None

    @staticmethod
    def is_thinking_supported(model: str) -> bool:
        """Determines if the Gemini model supports thinkingConfig."""
        m = model.lower()
        return any(
            k in m
            for k in (
                "2.0",
                "2.5",
                "3.",
                "4.",
                "hydrogen",
                "neon",
                "thinking",
                "flash-lite",
            )
        )

    @staticmethod
    def _build_gemini_contents(
        messages: Optional[List[Dict[str, Any]]],
        user_prompt: str,
    ) -> List[Dict[str, Any]]:
        """Converts OpenAI-style structured messages into Gemini API contents."""
        if not messages:
            return [{"role": "user", "parts": [{"text": user_prompt}]}]

        tool_names_by_id: Dict[str, str] = {}
        contents: List[Dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role", "user")
            if role == "system":
                continue

            content = msg.get("content")
            parts: List[Dict[str, Any]] = []

            if role == "tool":
                call_id = str(msg.get("tool_call_id") or "")
                fn_name = msg.get("name") or tool_names_by_id.get(call_id) or "tool"
                resp_val = (
                    content
                    if isinstance(content, (dict, str))
                    else json.dumps(content, ensure_ascii=False)
                )
                parts.append(
                    {
                        "functionResponse": {
                            "name": fn_name,
                            "response": {"content": resp_val or ""},
                        }
                    }
                )
                contents.append({"role": "user", "parts": parts})
                continue

            if isinstance(content, str) and content:
                parts.append({"text": content})
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append({"text": str(item.get("text", ""))})
                    else:
                        parts.append({"text": json.dumps(item, ensure_ascii=False)})

            if role == "assistant":
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    fn_name = fn.get("name") or ""
                    if tc.get("id") and fn_name:
                        tool_names_by_id[str(tc["id"])] = fn_name
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = (
                                json.loads(raw_args) if raw_args.strip() else {}
                            )
                        except json.JSONDecodeError:
                            parsed_args = {"raw": raw_args}
                    elif isinstance(raw_args, dict):
                        parsed_args = raw_args
                    else:
                        parsed_args = {"value": raw_args}
                    parts.append(
                        {"functionCall": {"name": fn_name, "args": parsed_args}}
                    )

            if not parts:
                parts.append({"text": ""})
            gemini_role = "model" if role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": parts})

        return contents or [{"role": "user", "parts": [{"text": user_prompt}]}]

    async def stream_chunks(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: Optional[dict] = None,
        thinking_budget: Optional[int] = None,
        tools: Optional[List[dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[dict] = None,
        context: Optional[StreamContext] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        import aiohttp

        if response_schema is not None and tools is not None:
            raise ValueError(
                "Structured Output mode ('response_schema') and Function Calling mode ('tools') "
                "cannot be enabled simultaneously for Gemini API (prevents HTTP 400)."
            )

        if context is None:
            self.last_thinking_tokens = 0
            self.last_cached_tokens = 0
            self.last_total_tokens = 0

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:streamGenerateContent?alt=sse"
        )

        generation_config: dict[str, Any] = {
            "temperature": temperature if temperature is not None else 0.2
        }
        if max_tokens is not None:
            generation_config["maxOutputTokens"] = max_tokens

        if response_schema is not None:
            generation_config["responseMimeType"] = "application/json"
            generation_config["responseSchema"] = response_schema
        elif (
            isinstance(response_format, dict)
            and response_format.get("type") == "json_object"
        ):
            generation_config["responseMimeType"] = "application/json"

        if thinking_budget is not None and self.is_thinking_supported(model):
            generation_config["thinkingConfig"] = {"thinkingBudget": thinking_budget}

        payload: dict[str, Any] = {
            "contents": self._build_gemini_contents(messages, user_prompt),
            "generationConfig": generation_config,
        }

        if tools is not None:
            if hasattr(tools, "to_gemini_tools"):
                payload["tools"] = tools.to_gemini_tools()
            elif isinstance(tools, list) and tools and hasattr(tools[0], "metadata"):
                from .tools import FastSmartToolRegistry

                temp_reg = FastSmartToolRegistry()
                for t in tools:
                    temp_reg.register(t)
                payload["tools"] = temp_reg.to_gemini_tools()
            else:
                payload["tools"] = tools

        # Send static system prefix in top-level system_instruction to activate prefix caching
        if system_prompt:
            payload["system_instruction"] = {"parts": [{"text": system_prompt}]}

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
            **self.extra_headers,
        }
        timeout = aiohttp.ClientTimeout(
            total=None, connect=10.0, sock_read=max(15.0, float(self.timeout_s))
        )
        max_attempts = 2
        session, close_after = await self._get_session(timeout)
        try:
            for attempt in range(max_attempts):
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status in (429, 503) and attempt < max_attempts - 1:
                        retry_after = resp.headers.get("Retry-After")
                        try:
                            wait_sec = (
                                float(retry_after)
                                if retry_after
                                else (0.8 * random.uniform(0.5, 1.2))
                            )
                        except (ValueError, TypeError):
                            wait_sec = 0.8 * random.uniform(0.5, 1.2)
                        await asyncio.sleep(wait_sec)
                        continue

                    if resp.status != 200:
                        text_err = await resp.text()
                        # Fallback check: if thinkingConfig caused 400 on unsupported model, retry without it
                        if (
                            resp.status == 400
                            or "thinking" in text_err.lower()
                            or "thinkingconfig" in text_err.lower()
                        ) and "thinkingConfig" in payload.get("generationConfig", {}):
                            payload_copy = copy.deepcopy(payload)
                            payload_copy["generationConfig"].pop("thinkingConfig", None)
                            async with session.post(
                                url,
                                json=payload_copy,
                                headers=headers,
                            ) as retry_resp:
                                if retry_resp.status == 200:
                                    async for line in retry_resp.content:
                                        for t in self._parse_gemini_sse_line(
                                            line, context=context
                                        ):
                                            yield t
                                    return
                                else:
                                    retry_err = await retry_resp.text()
                                    raise RuntimeError(
                                        f"Gemini API retry returned HTTP {retry_resp.status}: {retry_err}"
                                    )
                        raise RuntimeError(
                            f"Gemini API returned HTTP {resp.status}: {text_err}"
                        )

                    async for line in resp.content:
                        for t in self._parse_gemini_sse_line(line, context=context):
                            yield t
                    return
        finally:
            if close_after and hasattr(session, "close"):
                await session.close()

    def _parse_gemini_sse_line(
        self, raw_line: bytes, context: Optional[StreamContext] = None
    ) -> List[str]:
        """Parses a single Gemini SSE line, filters reasoning chunks, and captures usage."""
        line_str = raw_line.decode("utf-8", errors="replace").strip()
        if not line_str.startswith("data:"):
            return []

        data_payload = line_str.removeprefix("data:").strip()
        if not data_payload or data_payload == "[DONE]":
            return []

        yielded_texts: List[str] = []
        try:
            parsed_data = json.loads(data_payload)

            # Capture cache and usage telemetry
            usage_meta = parsed_data.get("usageMetadata", {})
            if usage_meta:
                cached = usage_meta.get("cachedContentTokenCount", 0)
                total = usage_meta.get("totalTokenCount", 0)
                if context is not None:
                    context.cached_tokens = cached
                    context.total_tokens = total
                else:
                    self.last_cached_tokens = cached
                    self.last_total_tokens = total

            candidates = parsed_data.get("candidates") or []
            if candidates:
                content_obj = (candidates[0] or {}).get("content") or {}
                parts = content_obj.get("parts") or []
                for p in parts:
                    is_thought = bool(p.get("thought", False))
                    t = p.get("text")
                    if not t:
                        fc = p.get("functionCall")
                        if fc:
                            call_dict = {
                                "tool": fc.get("name"),
                                "args": fc.get("args", {}),
                            }
                            yielded_texts.append(json.dumps(call_dict))
                        continue
                    if is_thought:
                        # Filter out thought chunks so response JSON remains clean
                        delta_t = max(1, len(t) // 4)
                        if context is not None:
                            context.thinking_tokens += delta_t
                        else:
                            self.last_thinking_tokens += delta_t
                        continue
                    yielded_texts.append(t)
        except json.JSONDecodeError as exc:
            logger.debug("Skipping malformed Gemini SSE JSON chunk: %s", exc)

        return yielded_texts


class OpenAISSETransport(_PooledSessionMixin):
    """Native SSE stream transport for OpenAI-compatible APIs (OpenAI, OpenRouter, vLLM, Groq)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 30.0,
        extra_headers: Optional[Dict[str, str]] = None,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.extra_headers: Dict[str, str] = (
            dict(extra_headers) if extra_headers else {}
        )
        self.last_thinking_tokens: int = 0
        self.last_cached_tokens: int = 0
        self.last_total_tokens: int = 0
        self._legacy_pending_tool_calls: Dict[int, Dict[str, str]] = {}
        self._session: Any = None
        self._session_loop: Any = None

    async def stream_chunks(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: Optional[dict] = None,
        thinking_budget: Optional[int] = None,
        tools: Optional[List[dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[dict] = None,
        context: Optional[StreamContext] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        import aiohttp

        if response_schema is not None and tools is not None:
            raise ValueError(
                "Structured Output mode ('response_schema') and Function Calling mode ('tools') "
                "cannot be enabled simultaneously."
            )

        if context is None:
            self.last_thinking_tokens = 0
            self.last_cached_tokens = 0
            self.last_total_tokens = 0
        pending_tool_calls: Dict[int, Dict[str, str]] = {}

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            **self.extra_headers,
        }

        api_messages: List[Dict[str, Any]] = []
        if system_prompt:
            api_messages.append({"role": "system", "content": system_prompt})
        if messages is not None:
            for msg in messages:
                if msg.get("role") == "system":
                    if not system_prompt and msg.get("content"):
                        api_messages.append(
                            {"role": "system", "content": msg["content"]}
                        )
                    continue
                clean_msg = {
                    k: v
                    for k, v in msg.items()
                    if k in ("role", "content", "name", "tool_calls", "tool_call_id")
                    and v is not None
                }
                api_messages.append(clean_msg)
        else:
            api_messages.append({"role": "user", "content": user_prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": api_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": temperature if temperature is not None else 0.2,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "response_schema",
                    "strict": True,
                    "schema": response_schema,
                },
            }
        elif (
            isinstance(response_format, dict)
            and response_format.get("type") == "json_object"
        ):
            payload["response_format"] = {"type": "json_object"}

        if tools is not None:
            if hasattr(tools, "to_openai_tools"):
                payload["tools"] = tools.to_openai_tools()
            elif isinstance(tools, list) and tools and hasattr(tools[0], "metadata"):
                from .tools import FastSmartToolRegistry

                temp_reg = FastSmartToolRegistry()
                for t in tools:
                    temp_reg.register(t)
                payload["tools"] = temp_reg.to_openai_tools()
            else:
                payload["tools"] = tools

        timeout = aiohttp.ClientTimeout(
            total=None, connect=10.0, sock_read=max(15.0, float(self.timeout_s))
        )
        session, close_after = await self._get_session(timeout)
        try:
            async with session.post(url, json=payload, headers=headers) as resp:
                if resp.status != 200:
                    text_err = await resp.text()
                    raise RuntimeError(
                        f"OpenAI API returned HTTP {resp.status}: {text_err}"
                    )

                async for line in resp.content:
                    for t in self._parse_openai_sse_line(
                        line, pending_tool_calls, context=context
                    ):
                        yield t
                for t in self._flush_pending_tool_calls(pending_tool_calls):
                    yield t
        finally:
            if close_after and hasattr(session, "close"):
                await session.close()

    def _flush_pending_tool_calls(
        self, pending_tool_calls: Optional[Dict[int, Dict[str, str]]] = None
    ) -> List[str]:
        """Flushes accumulated incremental tool_calls in index order."""
        if pending_tool_calls is None:
            pending_tool_calls = self._legacy_pending_tool_calls
        if not pending_tool_calls:
            return []
        flushed: List[str] = []
        for idx in sorted(pending_tool_calls.keys()):
            entry = pending_tool_calls[idx]
            t_name = entry.get("name", "")
            if not t_name:
                continue
            raw_args = entry.get("arguments", "")
            stripped_args = raw_args.strip()
            if not stripped_args:
                parsed_args: Any = {}
            else:
                try:
                    parsed_args = json.loads(stripped_args)
                except json.JSONDecodeError:
                    parsed_args = raw_args
            flushed.append(json.dumps({"tool": t_name, "args": parsed_args}))
        pending_tool_calls.clear()
        return flushed

    def _parse_openai_sse_line(
        self,
        raw_line: bytes,
        pending_tool_calls: Optional[Dict[int, Dict[str, str]]] = None,
        context: Optional[StreamContext] = None,
        tool_call_buf: Optional[Dict[int, Dict[str, str]]] = None,
    ) -> List[str]:
        """Parses a single OpenAI SSE line, captures usage and reasoning, yields content."""
        explicit_buf = (
            pending_tool_calls if pending_tool_calls is not None else tool_call_buf
        )
        active_buf = (
            explicit_buf
            if explicit_buf is not None
            else self._legacy_pending_tool_calls
        )
        line_str = raw_line.decode("utf-8", errors="replace").strip()
        if not line_str.startswith("data:"):
            return []

        data_payload = line_str.removeprefix("data:").strip()
        if not data_payload:
            return []
        if data_payload == "[DONE]":
            return self._flush_pending_tool_calls(active_buf)

        yielded: List[str] = []
        try:
            parsed_data = json.loads(data_payload)
            # Handle usage telemetry
            usage = parsed_data.get("usage")
            if isinstance(usage, dict):
                total_tok = usage.get("total_tokens") or 0
                prompt_details = usage.get("prompt_tokens_details") or {}
                cached_tok = (
                    prompt_details.get("cached_tokens") or 0
                    if isinstance(prompt_details, dict)
                    else 0
                )
                if context is not None:
                    context.total_tokens = total_tok
                    context.cached_tokens = cached_tok
                else:
                    self.last_total_tokens = total_tok
                    self.last_cached_tokens = cached_tok

            choices = parsed_data.get("choices") or []
            if choices:
                choice0 = choices[0] or {}
                delta = choice0.get("delta") or {}
                finish_reason = choice0.get("finish_reason")

                # Filter reasoning chunks (OpenAI o1/o3-mini or DeepSeek-R1)
                reasoning = delta.get("reasoning_content") or delta.get("thought")
                if reasoning:
                    delta_t = max(1, len(reasoning) // 4)
                    if context is not None:
                        context.thinking_tokens += delta_t
                    else:
                        self.last_thinking_tokens += delta_t

                content = delta.get("content")
                if content:
                    yielded.append(content)

                if "tool_calls" in delta and delta["tool_calls"]:
                    for tc in delta["tool_calls"]:
                        fn = tc.get("function") or {}
                        t_name = fn.get("name")
                        raw_args = fn.get("arguments")
                        if (
                            explicit_buf is None
                            and "index" not in tc
                            and finish_reason is None
                            and t_name
                        ):
                            if isinstance(raw_args, dict):
                                parsed_args: Any = raw_args
                            elif raw_args is None or not str(raw_args).strip():
                                parsed_args = {}
                            else:
                                try:
                                    parsed_args = json.loads(str(raw_args).strip())
                                except json.JSONDecodeError:
                                    parsed_args = raw_args
                            yielded.append(
                                json.dumps({"tool": t_name, "args": parsed_args})
                            )
                            continue
                        idx = tc.get("index", 0)
                        if idx not in active_buf:
                            active_buf[idx] = {
                                "name": "",
                                "arguments": "",
                            }
                        if t_name:
                            active_buf[idx]["name"] = t_name
                        if raw_args is not None:
                            if isinstance(raw_args, dict):
                                active_buf[idx]["arguments"] = json.dumps(raw_args)
                            else:
                                active_buf[idx]["arguments"] += str(raw_args)

                if finish_reason is not None and active_buf:
                    yielded.extend(self._flush_pending_tool_calls(active_buf))
        except json.JSONDecodeError as exc:
            logger.debug("Skipping malformed OpenAI SSE JSON chunk: %s", exc)

        return yielded
