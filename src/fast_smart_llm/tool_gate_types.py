"""Core types, exceptions, shadow buffer, and shared helpers for ZeroTokenToolGate."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


def _first_non_none(mapping: Dict[str, Any], keys: Sequence[str]) -> Any:
    """Returns the first value in mapping whose key exists and value is not None."""
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _iter_dict_nodes(obj: Any, _seen: Optional[set] = None) -> List[Dict[str, Any]]:
    """Recursively collects dict representations from nested dicts, lists, and Pydantic models."""
    if _seen is None:
        _seen = set()
    obj_id = id(obj)
    if obj_id in _seen:
        return []

    nodes: List[Dict[str, Any]] = []
    if isinstance(obj, dict):
        _seen.add(obj_id)
        nodes.append(obj)
        for v in obj.values():
            nodes.extend(_iter_dict_nodes(v, _seen))
    elif hasattr(obj, "model_dump") and callable(obj.model_dump):
        _seen.add(obj_id)
        try:
            dumped = obj.model_dump()
        except Exception:
            dumped = None
        if isinstance(dumped, dict):
            nodes.extend(_iter_dict_nodes(dumped, _seen))
    elif isinstance(obj, (list, tuple, set)):
        _seen.add(obj_id)
        for item in obj:
            nodes.extend(_iter_dict_nodes(item, _seen))
    return nodes


def resolve_diff_source(
    tool_args: Dict[str, Any],
    path: Any,
    workspace_root: Optional[Path],
    validator_name: str,
    started_at: float,
    elapsed_fn: Any,
) -> Tuple[Optional[str], Optional["ValidationResult"]]:
    """Resolves existing content for diff validation from args or disk."""
    source_content = _first_non_none(
        tool_args, ("source_content", "existing_content", "original_content")
    )
    read_error: Optional[str] = None
    if source_content is None and path is not None and str(path).strip():
        target_p = str(path)
        if not os.path.isabs(target_p) and workspace_root:
            target_p = os.path.join(str(workspace_root), target_p)
        if os.path.isfile(target_p):
            try:
                with open(target_p, "r", encoding="utf-8", errors="replace") as f:
                    source_content = f.read()
            except Exception as e:
                logger.debug(
                    "Failed reading file %s for diff validation: %s",
                    target_p,
                    e,
                )
                read_error = str(e)

    if source_content is not None:
        return str(source_content), None

    elapsed = (elapsed_fn() - started_at) * 1000.0
    if read_error:
        err_msg = (
            f"Failed reading target file '{path}' for diff replacement: {read_error}"
        )
    elif path is not None and str(path).strip():
        err_msg = f"Target file '{path}' does not exist on disk for diff replacement."
    else:
        err_msg = "Cannot validate diff: missing source file or source_content."

    return None, ValidationResult(
        is_valid=False,
        error_message=err_msg,
        validator_name=validator_name,
        elapsed_ms=elapsed,
    )


@dataclass
class ValidationResult:
    """Outcome of a tool pre-flight validation check."""

    is_valid: bool
    error_message: Optional[str] = None
    validator_name: str = "ToolPreFlightValidator"
    elapsed_ms: float = 0.0
    details: Optional[Dict[str, Any]] = None

    def __bool__(self) -> bool:
        return self.is_valid

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "error_message": self.error_message,
            "validator_name": self.validator_name,
            "elapsed_ms": self.elapsed_ms,
            "details": self.details or {},
        }


class ToolPreFlightError(Exception):
    """Raised when pre-flight validation of a tool execution fails."""

    def __init__(
        self,
        message: str,
        validation_result: Optional[ValidationResult] = None,
    ) -> None:
        super().__init__(message)
        self.validation_result = validation_result


class ShadowBufferError(Exception):
    """Base error for virtual shadow buffer operations."""

    pass


class AnchorNotFoundError(ShadowBufferError):
    """Target search anchor was not found in source text."""

    pass


class AmbiguousAnchorError(ShadowBufferError):
    """Target search anchor appeared multiple times in source text."""

    pass


class ToolPreFlightValidator(ABC):
    """Abstract protocol for CPU pre-flight validators for tool execution."""

    @property
    def name(self) -> str:
        """Name of the validator."""
        return self.__class__.__name__

    @abstractmethod
    def validate(self, tool_name: str, tool_args: Dict[str, Any]) -> ValidationResult:
        """Validates proposed tool execution parameters on local CPU."""
        pass


class VirtualShadowBuffer:
    """In-memory file shadow buffer for context-anchor replacements and diff previewing."""

    def __init__(self, initial_content: Optional[str] = "") -> None:
        raw = initial_content if initial_content is not None else ""
        self._had_crlf = "\r\n" in raw
        self._content = self.normalize_line_endings(raw)

    @property
    def content(self) -> str:
        """Current normalized content."""
        return self._content

    @content.setter
    def content(self, value: Optional[str]) -> None:
        raw = value if value is not None else ""
        self._had_crlf = "\r\n" in raw
        self._content = self.normalize_line_endings(raw)

    @staticmethod
    def normalize_line_endings(text: Optional[str]) -> str:
        """Normalizes Windows (CRLF) and legacy Mac (CR) line endings to Unix (LF)."""
        if not text:
            return ""
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def get_content(self, preserve_original_line_endings: bool = False) -> str:
        """Returns the shadow buffer content, optionally restoring CRLF if original had it."""
        if preserve_original_line_endings and self._had_crlf:
            return self._content.replace("\n", "\r\n")
        return self._content

    def apply_replacement(
        self,
        target: str,
        replacement: str,
        preserve_line_endings: bool = False,
    ) -> str:
        """Applies a single context-anchor replacement in the in-memory buffer."""
        if not target:
            raise ValueError("Target anchor cannot be empty string.")

        target_norm = self.normalize_line_endings(target)
        replacement_norm = self.normalize_line_endings(replacement)

        count = self._content.count(target_norm)
        if count == 0:
            raise AnchorNotFoundError(
                "Target search anchor not found in source text (0 matches). "
                "Ensure context lines and indentation match exactly."
            )
        if count > 1:
            raise AmbiguousAnchorError(
                f"Target search anchor is ambiguous ({count} occurrences found in source text). "
                "Provide additional surrounding context lines to ensure exactly 1 match."
            )

        self._content = self._content.replace(target_norm, replacement_norm, 1)
        return self.get_content(preserve_original_line_endings=preserve_line_endings)

    def simulate_replacement(
        self,
        target: str,
        replacement: str,
        preserve_line_endings: bool = False,
    ) -> Tuple[bool, str, Optional[str]]:
        """Simulates replacement without mutating current buffer content."""
        if not target:
            return False, self._content, "Target anchor cannot be empty string."

        target_norm = self.normalize_line_endings(target)
        replacement_norm = self.normalize_line_endings(replacement)

        count = self._content.count(target_norm)
        if count == 0:
            return (
                False,
                self._content,
                "Target search anchor not found in source text (0 matches). "
                "Ensure context lines and indentation match exactly.",
            )
        if count > 1:
            return (
                False,
                self._content,
                f"Target search anchor is ambiguous ({count} occurrences found in source text). "
                "Provide additional surrounding context lines to ensure exactly 1 match.",
            )

        new_content = self._content.replace(target_norm, replacement_norm, 1)
        if preserve_line_endings and self._had_crlf:
            new_content = new_content.replace("\n", "\r\n")
        return True, new_content, None

    @classmethod
    def apply(
        cls,
        source_text: str,
        target: str,
        replacement: str,
        preserve_line_endings: bool = False,
    ) -> str:
        """Class method helper: applies a diff to source_text and returns new text."""
        buf = cls(source_text)
        return buf.apply_replacement(
            target, replacement, preserve_line_endings=preserve_line_endings
        )

    @classmethod
    def try_apply(
        cls,
        source_text: str,
        target: str,
        replacement: str,
        preserve_line_endings: bool = False,
    ) -> Tuple[bool, str, Optional[str]]:
        """Class method helper: safely simulates diff application."""
        buf = cls(source_text)
        return buf.simulate_replacement(
            target, replacement, preserve_line_endings=preserve_line_endings
        )
