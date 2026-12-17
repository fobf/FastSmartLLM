"""Request models, secret scrubbing, and prompt extraction helpers for FastSmartLLM server."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel

from .scrubber import scrub_secrets


class ChatMessage(BaseModel):
    role: str
    content: Optional[Union[str, List[Dict[str, Any]]]] = ""
    name: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = "fast-smart-auto"
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.2
    max_tokens: Optional[int] = None
    stream: bool = False
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    response_format: Optional[Dict[str, Any]] = None


_ROLE_MARKER_RE = re.compile(
    r"(^|[\r\n])([ \t]*)\[(?=(?:SYSTEM\b|ASSISTANT\b|USER\b|TOOL))",
    re.IGNORECASE,
)


def _escape_role_markers(value: str) -> str:
    # Defense-in-depth for legacy transports that only consume flattened user_prompt.
    return _ROLE_MARKER_RE.sub(r"\1\2\\[", value)


def _scrub_nested(value: Any) -> Any:
    """Recursively scrubs secrets in strings inside structured message payloads."""
    if isinstance(value, str):
        return scrub_secrets(value)
    if isinstance(value, list):
        return [_scrub_nested(item) for item in value]
    if isinstance(value, dict):
        return {k: _scrub_nested(v) for k, v in value.items()}
    return value


def build_scrubbed_messages(messages: List[ChatMessage]) -> List[Dict[str, Any]]:
    """Builds scrubbed non-system structured messages for native transport forwarding."""
    result: List[Dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            continue
        d = m.model_dump(exclude_none=True)
        for field in ("content", "tool_calls", "name"):
            if field in d:
                d[field] = _scrub_nested(d[field])
        result.append(d)
    return result


def extract_system_and_user_prompts(
    messages: List[ChatMessage],
) -> tuple[str, str]:
    """Separates system instructions from user/assistant/tool chat history."""
    system_parts = []
    user_parts = []
    for m in messages:
        if m.content is None:
            text = ""
        elif isinstance(m.content, str):
            text = m.content
        else:
            text = json.dumps(m.content, ensure_ascii=False)

        if m.role == "system":
            if text:
                system_parts.append(text)
        else:
            meta: List[str] = []
            if m.name:
                meta.append(f"name={m.name}")
            if m.tool_call_id:
                meta.append(f"tool_call_id={m.tool_call_id}")
            meta_str = f" ({', '.join(meta)})" if meta else ""
            role_prefix = f"[{m.role.upper()}{meta_str}]: "

            body_parts: List[str] = []
            if text:
                body_parts.append(_escape_role_markers(text))
            if m.tool_calls:
                serialized_calls = _escape_role_markers(
                    json.dumps(m.tool_calls, ensure_ascii=False)
                )
                body_parts.append(f"[Tool Calls: {serialized_calls}]")
            user_parts.append(f"{role_prefix}{' '.join(body_parts)}")

    sys_text = "\n\n".join(system_parts)
    user_text = "\n\n".join(user_parts)
    return sys_text, user_text
