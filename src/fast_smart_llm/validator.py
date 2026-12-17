"""Zero-Token Reality Gate: Deterministic local CPU schema validation (<2ms, 0 tokens).
"""
from dataclasses import dataclass
import json
from typing import Any, List, Optional, Tuple, Type, Union
from pydantic import BaseModel, ValidationError


@dataclass(frozen=True)
class SchemaValidationResult:
    """Structured result from ZeroTokenValidator.validate_with_meta()."""

    is_valid: bool
    parsed: Optional[Any] = None
    error: Optional[str] = None
    repaired_locally: bool = False


def _extract_fenced_blocks(text: str) -> List[str]:
    """Extracts ```...``` fenced blocks in O(N) without backtracking regexes."""
    blocks: List[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        start = text.find("```", pos)
        if start == -1:
            break
        newline = text.find("\n", start + 3)
        if newline == -1:
            break
        end = text.find("```", newline + 1)
        if end == -1:
            break
        block = text[newline + 1 : end].strip()
        if block:
            blocks.append(block)
        pos = end + 3
    return blocks


def _extract_top_level_json_candidates(text: str) -> List[str]:
    """String-aware O(N) scanner extracting top-level {...} and [...] blocks."""
    candidates: List[str] = []
    stack: List[str] = []
    start = -1
    in_string = False
    escape = False

    for i, ch in enumerate(text):
        if stack:
            if escape:
                escape = False
                continue
            if in_string:
                if ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                stack.append("}")
            elif ch == "[":
                stack.append("]")
            elif ch == stack[-1]:
                stack.pop()
                if not stack:
                    candidates.append(text[start : i + 1])
        else:
            if ch == "{":
                start = i
                stack.append("}")
            elif ch == "[":
                start = i
                stack.append("]")
    return candidates


def _sanitize_json_candidate(raw: str) -> str:
    """String-aware O(N) cleanup: escapes raw newlines in strings and removes trailing commas."""
    out: List[str] = []
    in_string = False
    escape = False
    last_comma_idx = -1

    for ch in raw:
        if escape:
            out.append(ch)
            escape = False
            continue
        if in_string:
            if ch == "\\":
                out.append(ch)
                escape = True
            elif ch == '"':
                out.append(ch)
                in_string = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            else:
                out.append(ch)
            continue

        if ch == '"':
            last_comma_idx = -1
            out.append(ch)
            in_string = True
        elif ch == ",":
            last_comma_idx = len(out)
            out.append(ch)
        elif ch in ("}", "]"):
            if last_comma_idx != -1:
                out[last_comma_idx] = ""
                last_comma_idx = -1
            out.append(ch)
        elif ch.isspace():
            out.append(ch)
        else:
            last_comma_idx = -1
            out.append(ch)

    return "".join(out)


class ZeroTokenValidator:
    """Validates and extracts structured outputs on CPU before accepting results."""

    def __init__(
        self,
        schema_model: Optional[Type[BaseModel]] = None,
        enable_sap_lite: bool = True,
    ):
        self.schema_model = schema_model
        self.enable_sap_lite = enable_sap_lite

    def extract_raw_json(self, text: str) -> str:
        """Extracts JSON string from markdown fences or raw response text."""
        if not isinstance(text, str):
            raise TypeError(
                f"extract_raw_json requires a string, got {type(text).__name__}"
            )
        trimmed = text.strip()
        fenced = _extract_fenced_blocks(trimmed)
        if fenced:
            return fenced[-1]
        candidates = _extract_top_level_json_candidates(trimmed)
        if candidates:
            return candidates[-1]
        return trimmed

    def _validate_schema(
        self,
        parsed_dict: Any,
        validation_context: Optional[dict[str, Any]] = None,
    ) -> Tuple[bool, Optional[Any], Optional[str]]:
        if self.schema_model is None:
            return True, parsed_dict, None
        try:
            if isinstance(parsed_dict, list):
                validated = [
                    self.schema_model.model_validate(item, context=validation_context)
                    for item in parsed_dict
                ]
                return True, validated, None
            validated = self.schema_model.model_validate(
                parsed_dict, context=validation_context
            )
            return True, validated, None
        except ValidationError as val_err:
            errors = val_err.errors()
            error_details = []
            for e in errors:
                loc = " -> ".join(str(p) for p in e.get("loc", []))
                msg = e.get("msg", "Validation error")
                error_details.append(f"[{loc}]: {msg}")
            diagnostic = "Schema validation failed: " + "; ".join(error_details)
            return False, None, diagnostic

    def validate_with_meta(
        self,
        text: Union[str, dict, list],
        validation_context: Optional[dict[str, Any]] = None,
    ) -> SchemaValidationResult:
        """Validates payload against schema_model on CPU with SAP-lite fallback."""
        if text is None:
            return SchemaValidationResult(False, None, "Payload cannot be None", False)
        if isinstance(text, (dict, list)):
            ok, parsed, err = self._validate_schema(text, validation_context)
            return SchemaValidationResult(ok, parsed, err, False)
        if not isinstance(text, str):
            return SchemaValidationResult(
                False,
                None,
                f"validate requires str, dict, or list, got {type(text).__name__}",
                False,
            )

        trimmed = text.strip()

        # C-level fast-path: zero overhead on clean JSON
        try:
            parsed_dict = json.loads(trimmed)
            ok, parsed, err = self._validate_schema(parsed_dict, validation_context)
            return SchemaValidationResult(ok, parsed, err, False)
        except json.JSONDecodeError as fast_err:
            last_json_error = (
                f"Invalid JSON syntax at line {fast_err.lineno}, "
                f"col {fast_err.colno}: {fast_err.msg}"
            )

        if not self.enable_sap_lite:
            return SchemaValidationResult(False, None, last_json_error, False)

        # SAP-lite fallback: try candidates from last to first (drafts in preamble lose to final JSON)
        candidates: List[str] = []
        fenced = _extract_fenced_blocks(trimmed)
        if fenced:
            candidates.extend(reversed(fenced))
        top_level = _extract_top_level_json_candidates(trimmed)
        if top_level:
            candidates.extend(reversed(top_level))
        if not candidates:
            candidates.append(trimmed)

        last_schema_error: Optional[str] = None
        for cand in candidates:
            cleaned = _sanitize_json_candidate(cand)
            try:
                parsed_dict = json.loads(cleaned)
            except json.JSONDecodeError as err:
                last_json_error = f"Invalid JSON syntax at line {err.lineno}, col {err.colno}: {err.msg}"
                continue

            ok, parsed, err = self._validate_schema(parsed_dict, validation_context)
            if ok:
                return SchemaValidationResult(True, parsed, None, True)
            if last_schema_error is None:
                last_schema_error = err

        return SchemaValidationResult(
            False, None, last_schema_error or last_json_error, False
        )

    def validate(
        self,
        text: Union[str, dict, list],
        validation_context: Optional[dict[str, Any]] = None,
    ) -> Tuple[bool, Optional[Any], Optional[str]]:
        """Validates payload against schema_model on CPU.

        Returns:
            (is_valid, parsed_instance_or_dict, error_diagnostic)
        """
        res = self.validate_with_meta(text, validation_context=validation_context)
        return res.is_valid, res.parsed, res.error
