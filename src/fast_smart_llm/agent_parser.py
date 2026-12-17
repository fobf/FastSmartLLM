"""Depth-guarded JSON and markdown tool-call extraction for FastSmartAgent."""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MAX_JSON_DEPTH: int = 32


def check_json_depth(raw: str, max_depth: int = MAX_JSON_DEPTH) -> None:
    """Validates that JSON bracket/brace nesting does not exceed max_depth."""
    depth = 0
    in_str = False
    str_char = ""
    escape = False
    for ch in raw:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == str_char:
                in_str = False
        elif ch in ('"', "'"):
            in_str = True
            str_char = ch
        elif ch in ("{", "["):
            depth += 1
            if depth > max_depth:
                raise ValueError(
                    f"JSON nesting depth ({depth}) exceeds maximum allowed ({max_depth})."
                )
        elif ch in ("}", "]"):
            depth = max(0, depth - 1)


def normalize_single_quoted_json(raw: str) -> str:
    """Converts single-quoted dict/list strings to strict JSON double-quoted strings."""
    out: List[str] = []
    in_str = False
    str_char = ""
    escape = False
    for ch in raw:
        if in_str:
            if escape:
                if str_char == "'" and ch == "'":
                    out.append("'")
                elif str_char == "'" and ch == '"':
                    out.append('\\"')
                else:
                    out.append("\\" + ch)
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == str_char:
                out.append('"')
                in_str = False
            elif str_char == "'" and ch == '"':
                out.append('\\"')
            else:
                out.append(ch)
        elif ch in ('"', "'"):
            in_str = True
            str_char = ch
            out.append('"')
        else:
            out.append(ch)
    if escape:
        out.append("\\")
    return "".join(out)


def strict_json_loads(raw: str, max_depth: Optional[int] = None) -> Any:
    """Parses JSON strictly with an explicit nesting depth limit (no ast.literal_eval)."""
    limit = MAX_JSON_DEPTH if max_depth is None else max_depth
    check_json_depth(raw, max_depth=limit)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        normalized = normalize_single_quoted_json(raw)
        check_json_depth(normalized, max_depth=limit)
        return json.loads(normalized)


def parse_dict_or_json(val: Any) -> Dict[str, Any]:
    """Ensures val is parsed into a Python dictionary."""
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        trimmed = val.strip()
        if (trimmed.startswith("{") and trimmed.endswith("}")) or (
            trimmed.startswith("[") and trimmed.endswith("]")
        ):
            try:
                res = strict_json_loads(trimmed)
                if isinstance(res, dict):
                    return res
            except (json.JSONDecodeError, ValueError) as exc:
                logger.debug("Ignoring non-JSON dict candidate: %s", exc)
    return {}


def extract_balanced_json_candidates(text: str) -> List[str]:
    """Extracts balanced top-level JSON objects/arrays from arbitrary text."""
    candidates: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ("{", "["):
            start = i
            opener = ch
            closer = "}" if opener == "{" else "]"
            depth = 0
            in_str = False
            str_char = None
            escape = False
            matched = False
            for j in range(start, n):
                curr = text[j]
                if in_str:
                    if escape:
                        escape = False
                    elif curr == "\\":
                        escape = True
                    elif curr == str_char:
                        in_str = False
                elif curr in ('"', "'"):
                    in_str = True
                    str_char = curr
                elif curr == opener:
                    depth += 1
                elif curr == closer:
                    depth -= 1
                    if depth == 0:
                        candidates.append(text[start : j + 1])
                        i = j
                        matched = True
                        break
            if not matched:
                i += 1
        else:
            i += 1
    return candidates


def _extract_call_args(
    data: Dict[str, Any],
    arg_keys: Tuple[str, ...],
    excluded_keys: Tuple[str, ...],
) -> Dict[str, Any]:
    raw_args = None
    for key in arg_keys:
        if key in data and data[key] is not None:
            raw_args = data[key]
            break
    if raw_args is not None:
        return parse_dict_or_json(raw_args)
    return {k: v for k, v in data.items() if k not in excluded_keys}


def normalize_call_data(data: Any) -> List[Dict[str, Any]]:
    """Normalizes various JSON tool call structures into standard {"tool": name, "args": dict}."""
    normalized: List[Dict[str, Any]] = []

    if isinstance(data, list):
        for item in data:
            normalized.extend(normalize_call_data(item))
        return normalized

    if not isinstance(data, dict):
        return []

    if "tool_calls" in data and isinstance(data["tool_calls"], list):
        for item in data["tool_calls"]:
            normalized.extend(normalize_call_data(item))
        return normalized

    t_name = data.get("tool") or data.get("action")
    if isinstance(t_name, str):
        args = _extract_call_args(
            data,
            ("args", "arguments", "parameters", "action_input"),
            ("tool", "action", "type", "id"),
        )
        normalized.append({"tool": t_name, "args": args})
        return normalized

    if "name" in data and isinstance(data["name"], str):
        args = _extract_call_args(
            data,
            ("args", "arguments", "parameters"),
            ("name", "type", "id"),
        )
        normalized.append({"tool": data["name"], "args": args})
        return normalized

    if "function" in data and isinstance(data["function"], dict):
        fn = data["function"]
        fn_name = fn.get("name")
        if fn_name:
            args = parse_dict_or_json(fn.get("arguments", {}))
            normalized.append({"tool": fn_name, "args": args})
            return normalized

    return normalized


def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Extracts tool calls from LLM response text across JSON blocks, Markdown, and native structures."""
    if not text or not text.strip():
        return []

    calls: List[Dict[str, Any]] = []

    block_pattern = re.compile(
        r"```(?:json|tool_call|tool)?\s*([\s\S]*?)\s*```", re.IGNORECASE
    )
    for raw_block in block_pattern.findall(text):
        trimmed = raw_block.strip()
        if not (trimmed.startswith("{") or trimmed.startswith("[")):
            continue
        try:
            parsed = normalize_call_data(strict_json_loads(trimmed))
            if parsed:
                calls.extend(parsed)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.debug("Ignoring invalid JSON tool block: %s", exc)

    if calls:
        return calls

    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = normalize_call_data(strict_json_loads(stripped))
            if parsed:
                return parsed
        except (json.JSONDecodeError, ValueError) as exc:
            logger.debug("Ignoring non-JSON tool call payload: %s", exc)

    for cand in extract_balanced_json_candidates(text):
        try:
            data = strict_json_loads(cand.strip())
        except (json.JSONDecodeError, ValueError) as exc:
            logger.debug("Ignoring invalid embedded JSON candidate: %s", exc)
            continue
        parsed = normalize_call_data(data)
        if parsed:
            calls.extend(parsed)

    return calls
