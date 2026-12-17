"""Path traversal, UNC network path, and Windows filename security validator."""
from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union

from .tool_gate_types import (
    ToolPreFlightValidator,
    ValidationResult,
    _iter_dict_nodes,
)


class PathSecurityValidator(ToolPreFlightValidator):
    """Validates file paths against directory traversal attacks, invalid characters,
    and unauthorized workspace root escapes.
    """

    RESERVED_DEVICE_NAMES = frozenset(
        {
            "con",
            "prn",
            "aux",
            "nul",
            "com1",
            "com2",
            "com3",
            "com4",
            "com5",
            "com6",
            "com7",
            "com8",
            "com9",
            "lpt1",
            "lpt2",
            "lpt3",
            "lpt4",
            "lpt5",
            "lpt6",
            "lpt7",
            "lpt8",
            "lpt9",
        }
    )

    ILLEGAL_CHARS = frozenset({"<", ">", '"', "|", "?", "*"})

    PATH_KEYS_LOWER = frozenset(
        {
            "path",
            "paths",
            "file_path",
            "file_paths",
            "filepath",
            "filepaths",
            "target_path",
            "filename",
            "source",
            "dest",
            "destination",
            "output_path",
            "input_path",
            "src",
            "dst",
            "file",
            "files",
            "directory",
            "dir_path",
            "folder",
        }
    )

    def __init__(
        self,
        allowed_roots: Optional[Sequence[Union[str, Path]]] = None,
        allow_absolute: Optional[bool] = None,
    ) -> None:
        if allowed_roots is not None:
            self.allowed_roots: Optional[List[Path]] = [
                Path(r).resolve() for r in allowed_roots
            ]
        else:
            self.allowed_roots = None
        self.allow_absolute = (
            allow_absolute
            if allow_absolute is not None
            else (self.allowed_roots is not None)
        )

    def _is_contained(self, child: Path, parent: Path) -> bool:
        """Determines if child is equal to or inside parent (case-tolerant on Windows)."""
        try:
            child_res = child if child.is_absolute() else child.resolve()
            parent_res = parent if parent.is_absolute() else parent.resolve()
            if os.name == "nt":
                child_str = str(child_res).lower().rstrip("\\/")
                parent_str = str(parent_res).lower().rstrip("\\/")
                return (
                    child_str == parent_str
                    or child_str.startswith(parent_str + "\\")
                    or child_str.startswith(parent_str + "/")
                )
            return child_res == parent_res or child_res.is_relative_to(parent_res)
        except Exception:
            return False

    def normalize_path(
        self,
        path: Union[str, Path],
        base_dir: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Normalizes relative or absolute path against base_dir or primary allowed root."""
        p = Path(path)
        if p.is_absolute():
            return p.resolve()
        base = (
            Path(base_dir)
            if base_dir
            else (self.allowed_roots[0] if self.allowed_roots else Path.cwd())
        )
        return (base / p).resolve()

    def _fail(self, message: str, start: float) -> ValidationResult:
        return ValidationResult(
            is_valid=False,
            error_message=message,
            validator_name=self.name,
            elapsed_ms=(time.perf_counter() - start) * 1000.0,
        )

    def _check_syntax_safety(
        self, raw_str: str, start: float
    ) -> Optional[ValidationResult]:
        if not raw_str or not raw_str.strip():
            return self._fail("Path cannot be empty.", start)
        if raw_str != raw_str.lstrip():
            return self._fail(f"Invalid leading whitespace in path '{raw_str}'.", start)
        if "\0" in raw_str:
            return self._fail(
                f"Path traversal / injection error: Null byte detected in path '{raw_str}'.",
                start,
            )
        if raw_str.startswith(("\\\\", "//")):
            return self._fail(
                f"Path traversal / network access error: UNC network paths are forbidden: '{raw_str}'.",
                start,
            )
        if "%2e%2e" in raw_str.lower():
            return self._fail(
                f"Path traversal error: Encoded traversal '%2e%2e' detected in path '{raw_str}'.",
                start,
            )
        for ch in raw_str:
            if ord(ch) < 32:
                return self._fail(
                    f"Invalid path: Control character ASCII {ord(ch)} found in path '{raw_str}'.",
                    start,
                )
        for ch in self.ILLEGAL_CHARS:
            if ch in raw_str:
                return self._fail(
                    f"Invalid path character '{ch}' in path '{raw_str}'.", start
                )
        for idx in (i for i, c in enumerate(raw_str) if c == ":"):
            if idx != 1 or not raw_str[0].isalpha():
                return self._fail(
                    f"Invalid colon ':' in path '{raw_str}' (only Windows drive letters permitted).",
                    start,
                )
        return None

    def _check_segments(
        self, raw_str: str, norm_parts: List[str], start: float
    ) -> Optional[ValidationResult]:
        for part in norm_parts:
            if part.endswith(" ") or (
                len(part) > 1 and part.endswith(".") and part != ".."
            ):
                return self._fail(
                    f"Invalid trailing whitespace or dot in path component '{part}' in '{raw_str}'.",
                    start,
                )
            stem = part.split(".")[0].strip().rstrip(".").lower()
            if stem in self.RESERVED_DEVICE_NAMES:
                return self._fail(
                    f"Path contains reserved Windows device name '{part}' in '{raw_str}'.",
                    start,
                )
        return None

    def _check_containment(
        self,
        raw_str: str,
        p: Path,
        is_abs: bool,
        norm_parts: List[str],
        start: float,
    ) -> Optional[ValidationResult]:
        if is_abs and not self.allow_absolute:
            return self._fail(
                f"Absolute path '{raw_str}' is forbidden when allow_absolute=False.",
                start,
            )
        if self.allowed_roots:
            for root in self.allowed_roots:
                try:
                    candidate = p.resolve() if is_abs else (root / p).resolve()
                    if self._is_contained(candidate, root):
                        return None
                except Exception:
                    continue
            return self._fail(
                f"Path traversal / access error: Path '{raw_str}' is outside allowed workspace root(s).",
                start,
            )
        if ".." in norm_parts:
            cwd = Path.cwd().resolve()
            try:
                candidate = p.resolve() if is_abs else (cwd / p).resolve()
                if not self._is_contained(candidate, cwd):
                    return self._fail(
                        f"Path traversal error: Path '{raw_str}' attempts to escape current working directory.",
                        start,
                    )
            except Exception:
                return self._fail(f"Path traversal error in path '{raw_str}'.", start)
        return None

    def validate_path(self, path: Union[str, Path]) -> ValidationResult:
        """Validates path string or Path object for security and validity."""
        start = time.perf_counter()
        raw_str = str(path)

        syntax_err = self._check_syntax_safety(raw_str, start)
        if syntax_err is not None:
            return syntax_err

        norm_parts = [p for p in raw_str.replace("\\", "/").split("/") if p]
        seg_err = self._check_segments(raw_str, norm_parts, start)
        if seg_err is not None:
            return seg_err

        p = Path(raw_str)
        is_abs = (
            p.is_absolute()
            or raw_str.startswith(("/", "\\"))
            or (len(raw_str) >= 2 and raw_str[1] == ":")
        )
        contain_err = self._check_containment(raw_str, p, is_abs, norm_parts, start)
        if contain_err is not None:
            return contain_err

        return ValidationResult(
            is_valid=True,
            error_message=None,
            validator_name=self.name,
            elapsed_ms=(time.perf_counter() - start) * 1000.0,
        )

    def validate(self, tool_name: str, tool_args: Dict[str, Any]) -> ValidationResult:
        """Validates all path-like arguments found in tool_args (including nested dicts/models)."""
        for node in _iter_dict_nodes(tool_args):
            for key, val in node.items():
                if not isinstance(key, str) or key.lower() not in self.PATH_KEYS_LOWER:
                    continue
                if isinstance(val, (str, Path)):
                    res = self.validate_path(val)
                    if not res.is_valid:
                        return res
                elif isinstance(val, (list, tuple, set)):
                    for item in val:
                        if isinstance(item, (str, Path)):
                            res = self.validate_path(item)
                            if not res.is_valid:
                                return res
        return ValidationResult(is_valid=True, validator_name=self.name)
