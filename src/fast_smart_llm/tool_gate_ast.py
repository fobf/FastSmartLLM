"""Python AST syntax validator with virtual shadow-buffer diff integration."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional, Union

from .tool_gate_types import (
    ShadowBufferError,
    ToolPreFlightValidator,
    ValidationResult,
    VirtualShadowBuffer,
    _first_non_none,
    _iter_dict_nodes,
    resolve_diff_source,
)


class ASTSyntaxValidator(ToolPreFlightValidator):
    """Validates Python syntax using CPU ast.parse() with shadow-buffer diff integration."""

    def __init__(self, workspace_root: Optional[Union[str, Path]] = None) -> None:
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else None

    def validate_code(
        self,
        code: Optional[str],
        filename: str = "<string>",
    ) -> ValidationResult:
        """Validates Python code syntax via ast.parse()."""
        start = time.perf_counter()
        if code is None:
            return ValidationResult(
                is_valid=False,
                error_message=f"Python code cannot be None in '{filename}'.",
                validator_name=self.name,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )
        try:
            ast.parse(code, filename=filename)
            elapsed = (time.perf_counter() - start) * 1000.0
            return ValidationResult(
                is_valid=True,
                error_message=None,
                validator_name=self.name,
                elapsed_ms=elapsed,
            )
        except SyntaxError as err:
            elapsed = (time.perf_counter() - start) * 1000.0
            msg = f"Python SyntaxError in '{filename}' at line {err.lineno}, col {err.offset}: {err.msg}"
            if err.text:
                msg += f"\n  --> {err.text.strip()}"
            return ValidationResult(
                is_valid=False,
                error_message=msg,
                validator_name=self.name,
                elapsed_ms=elapsed,
                details={
                    "filename": filename,
                    "lineno": err.lineno,
                    "offset": err.offset,
                    "msg": err.msg,
                    "text": err.text,
                },
            )
        except Exception as err:
            elapsed = (time.perf_counter() - start) * 1000.0
            return ValidationResult(
                is_valid=False,
                error_message=f"Python parse error in '{filename}': {str(err)}",
                validator_name=self.name,
                elapsed_ms=elapsed,
            )

    def validate_diff(
        self,
        source_content: Optional[str],
        target: str,
        replacement: str,
        filename: str = "<shadow>",
    ) -> ValidationResult:
        """Applies diff in a virtual shadow buffer and validates resulting Python syntax."""
        start = time.perf_counter()
        if source_content is None:
            return ValidationResult(
                is_valid=False,
                error_message=f"Cannot validate diff in '{filename}': source content is None.",
                validator_name=self.name,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )
        try:
            buffer = VirtualShadowBuffer(source_content)
            shadow_code = buffer.apply_replacement(target, replacement)
        except ShadowBufferError as err:
            elapsed = (time.perf_counter() - start) * 1000.0
            return ValidationResult(
                is_valid=False,
                error_message=f"Diff anchor error in '{filename}': {str(err)}",
                validator_name=self.name,
                elapsed_ms=elapsed,
            )
        except Exception as err:
            elapsed = (time.perf_counter() - start) * 1000.0
            return ValidationResult(
                is_valid=False,
                error_message=f"Diff application error in '{filename}': {str(err)}",
                validator_name=self.name,
                elapsed_ms=elapsed,
            )

        result = self.validate_code(shadow_code, filename=filename)
        result.elapsed_ms = (time.perf_counter() - start) * 1000.0
        return result

    def validate(self, tool_name: str, tool_args: Dict[str, Any]) -> ValidationResult:
        """Validates tool call for Python syntax correctness (including nested payloads)."""
        for node in _iter_dict_nodes(tool_args):
            res = self._validate_node(tool_name, node)
            if not res.is_valid:
                return res
        return ValidationResult(is_valid=True, validator_name=self.name)

    def _validate_node(
        self, tool_name: str, tool_args: Dict[str, Any]
    ) -> ValidationResult:
        """Validates a single dict node for Python syntax correctness."""
        start = time.perf_counter()

        path = _first_non_none(
            tool_args,
            ("path", "file_path", "filepath", "filename", "target_path", "Path"),
        )

        is_python_file = False
        if path is not None and str(path).strip():
            path_str = str(path).lower()
            if path_str.endswith(".py") or path_str.endswith(".pyw"):
                is_python_file = True
            elif "." in os.path.basename(path_str):
                return ValidationResult(
                    is_valid=True,
                    validator_name=self.name,
                    elapsed_ms=(time.perf_counter() - start) * 1000.0,
                )
        else:
            t_name = tool_name.lower()
            if any(k in t_name for k in ("python", "ast", "py_eval", "script")):
                is_python_file = True

        target = _first_non_none(
            tool_args, ("target", "Target", "old_string", "search")
        )
        replacement = _first_non_none(
            tool_args, ("replacement", "Replacement", "new_string", "replace")
        )

        if target is not None and replacement is not None:
            source_content, err_res = resolve_diff_source(
                tool_args,
                path,
                self.workspace_root,
                self.name,
                start,
                time.perf_counter,
            )
            if err_res is not None:
                return err_res
            return self.validate_diff(
                source_content=source_content,
                target=str(target),
                replacement=str(replacement),
                filename=str(path or "<shadow>"),
            )

        code = _first_non_none(
            tool_args,
            ("code", "content", "Content", "python_code", "source", "script"),
        )
        if code is not None and (is_python_file or path is None):
            return self.validate_code(str(code), filename=str(path or "<string>"))

        return ValidationResult(
            is_valid=True,
            validator_name=self.name,
            elapsed_ms=(time.perf_counter() - start) * 1000.0,
        )
