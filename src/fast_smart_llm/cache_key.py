"""Deterministic cache key normalization and Windows-safe atomic file writes."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from typing import Any, Dict, List, Optional, Union
import unicodedata

from .scrubber import scrub_secrets

logger = logging.getLogger(__name__)


def atomic_write(target_path: str, data: bytes) -> None:
    """Windows-safe atomic file write.
    Strictly flushes, fsyncs, and closes the temp file before os.replace.
    """
    target_path = os.path.abspath(target_path)
    target_dir = os.path.dirname(target_path)
    os.makedirs(target_dir, exist_ok=True)

    tf = tempfile.NamedTemporaryFile(dir=target_dir, delete=False, mode="wb")
    try:
        tf.write(data)
        tf.flush()
        os.fsync(tf.fileno())
        tf.close()
        os.replace(tf.name, target_path)
    except Exception:
        tf.close()
        if os.path.exists(tf.name):
            try:
                os.remove(tf.name)
            except OSError as exc:
                logger.debug("Failed to remove temp file %s: %s", tf.name, exc)
        raise


def _normalize_text(text: str) -> str:
    scrubbed = scrub_secrets(text)
    try:
        return unicodedata.normalize("NFKC", scrubbed)
    except Exception:
        return scrubbed


def _normalize_messages(messages: List[Any]) -> List[Any]:
    normalized_messages: List[Any] = []
    for m in messages:
        if not isinstance(m, dict):
            normalized_messages.append(str(m))
            continue
        role = m.get("role", "")
        raw_content = m.get("content", "")
        if isinstance(raw_content, str):
            text = raw_content
        elif isinstance(raw_content, list):
            text = " ".join(
                c.get("text", "")
                for c in raw_content
                if isinstance(c, dict) and "text" in c
            )
        else:
            text = str(raw_content)
        msg_dict: Dict[str, Any] = {
            "role": role,
            "content": _normalize_text(text),
        }
        if m.get("tool_calls"):
            msg_dict["tool_calls"] = m["tool_calls"]
        if m.get("name"):
            msg_dict["name"] = m["name"]
        normalized_messages.append(msg_dict)
    return normalized_messages


def _normalize_schema(schema: Any) -> Any:
    if schema is None:
        return None
    if isinstance(schema, type) and hasattr(schema, "model_json_schema"):
        return schema.model_json_schema()
    if hasattr(schema, "__class__") and hasattr(schema.__class__, "model_json_schema"):
        return schema.__class__.model_json_schema()
    if isinstance(schema, (dict, list, str)):
        return schema
    return str(schema)


def _normalize_tools(tools: Any) -> Any:
    if tools is None:
        return None
    if hasattr(tools, "to_openai_tools"):
        return tools.to_openai_tools()
    if hasattr(tools, "export_frozen_prefix"):
        return tools.export_frozen_prefix()
    if isinstance(tools, list):
        norm_list: List[Any] = []
        for t in tools:
            if hasattr(t, "metadata"):
                norm_list.append(
                    {
                        "name": getattr(t.metadata, "name", ""),
                        "description": getattr(t.metadata, "description", ""),
                        "tier": str(getattr(t.metadata, "tier", "")),
                    }
                )
            elif isinstance(t, dict):
                norm_list.append(t)
            else:
                norm_list.append(str(t))
        return norm_list
    if isinstance(tools, (dict, str)):
        return tools
    return str(tools)


def canonical_cache_key(
    prompt_or_messages: Union[str, List[Dict[str, Any]], Any],
    model: str = "default",
    temperature: Optional[float] = 0.2,
    config_version: str = "v1.0.0",
    tools: Optional[Any] = None,
    schema: Optional[Any] = None,
    system_prefix: Optional[str] = None,
    thinking_budget: Optional[int] = None,
    tenant_id: Optional[str] = None,
) -> str:
    """Generates a deterministic ASCII SHA256 cache key.
    Includes model ID, prompt payload, schema, tools, and temperature to ensure
    invalidation on changes and prevent cross-agent collisions.
    """
    if hasattr(prompt_or_messages, "user_payload"):
        prefix = getattr(prompt_or_messages, "system_prefix", "")
        payload = getattr(prompt_or_messages, "user_payload", "")
        normalized_input: Any = unicodedata.normalize(
            "NFKC", scrub_secrets(f"{prefix}\n\n{payload}".strip())
        )
    elif isinstance(prompt_or_messages, str):
        normalized_input = unicodedata.normalize(
            "NFKC", scrub_secrets(prompt_or_messages)
        )
    elif isinstance(prompt_or_messages, list):
        normalized_input = _normalize_messages(prompt_or_messages)
    else:
        normalized_input = str(prompt_or_messages)

    temp_val = round(temperature, 2) if temperature is not None else None
    normalized_schema = _normalize_schema(schema)
    normalized_tools = _normalize_tools(tools)

    canonical_obj: Dict[str, Any] = {
        "input": normalized_input,
        "model": model,
        "temperature": temp_val,
        "config_version": config_version,
    }
    if system_prefix:
        canonical_obj["system_prefix"] = _normalize_text(system_prefix)
    if thinking_budget is not None:
        canonical_obj["thinking_budget"] = thinking_budget
    if tenant_id:
        canonical_obj["tenant_id"] = tenant_id
    if normalized_tools:
        canonical_obj["tools"] = normalized_tools
    if normalized_schema:
        canonical_obj["schema"] = normalized_schema

    canonical_ascii = json.dumps(
        canonical_obj,
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(canonical_ascii).hexdigest()
