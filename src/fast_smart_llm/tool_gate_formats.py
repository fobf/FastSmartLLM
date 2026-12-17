"""Polymorphic multi-format syntax validator (.py, .json, .yaml, text)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple, Union

from .tool_gate_ast import ASTSyntaxValidator
from .tool_gate_types import (
    ShadowBufferError,
    ToolPreFlightValidator,
    ValidationResult,
    VirtualShadowBuffer,
    _first_non_none,
    _iter_dict_nodes,
    resolve_diff_source,
)

try:
    import yaml

    _YAML_AVAILABLE = True
except ImportError:
    _YAML_AVAILABLE = False


class MultiFormatSyntaxValidator(ToolPreFlightValidator):
    """Polymorphic syntax validator routing validation by file extension.

    - .py, .pyw: Python AST check
    - .json: json.loads syntax check
    - .yaml, .yml: YAML parser check (or fallback)
    - .md, .txt, .rst, text: UTF-8 encoding check
    """

    def __init__(
        self,
        ast_validator: Optional[ASTSyntaxValidator] = None,
        workspace_root: Optional[Union[str, Path]] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else None
        if ast_validator is not None:
            self.ast_validator = ast_validator
            if (
                self.workspace_root
                and getattr(self.ast_validator, "workspace_root", None) is None
            ):
                self.ast_validator.workspace_root = self.workspace_root
        else:
            self.ast_validator = ASTSyntaxValidator(workspace_root=self.workspace_root)

    @staticmethod
    def _fallback_yaml_check(content: str) -> Tuple[bool, Optional[str]]:
        """Fallback lightweight YAML syntax validator when PyYAML is unavailable."""
        if not content:
            return True, None

        lines = content.split("\n")
        in_single_quote = False
        in_double_quote = False

        for i, line in enumerate(lines, start=1):
            stripped_leading = line.lstrip(" ")
            if stripped_leading.startswith("\t"):
                return (
                    False,
                    f"YAML SyntaxError at line {i}: Tab characters are forbidden in YAML indentation.",
                )

            escaped = False
            for j, ch in enumerate(line):
                if escaped:
                    escaped = False
                    continue
                if ch == "\\" and in_double_quote:
                    escaped = True
                    continue
                if ch == "'" and not in_double_quote:
                    if in_single_quote and j + 1 < len(line) and line[j + 1] == "'":
                        escaped = True
                        continue
                    in_single_quote = not in_single_quote
                elif ch == '"' and not in_single_quote:
                    in_double_quote = not in_double_quote

        if in_single_quote:
            return False, "YAML SyntaxError: Unclosed single quote in document."
        if in_double_quote:
            return False, "YAML SyntaxError: Unclosed double quote in document."

        return True, None

    def _validate_yaml(
        self, content: str, filename_or_ext: str, start: float
    ) -> ValidationResult:
        if _YAML_AVAILABLE:
            try:
                yaml.safe_load(content)
                return ValidationResult(
                    is_valid=True,
                    validator_name=self.name,
                    elapsed_ms=(time.perf_counter() - start) * 1000.0,
                )
            except yaml.YAMLError as err:
                return ValidationResult(
                    is_valid=False,
                    error_message=f"YAML SyntaxError in '{filename_or_ext}': {str(err)}",
                    validator_name=self.name,
                    elapsed_ms=(time.perf_counter() - start) * 1000.0,
                )
        ok, err_msg = self._fallback_yaml_check(content)
        return ValidationResult(
            is_valid=ok,
            error_message=err_msg,
            validator_name=self.name,
            elapsed_ms=(time.perf_counter() - start) * 1000.0,
        )

    def validate_content(
        self,
        content: Optional[str],
        filename_or_ext: str,
    ) -> ValidationResult:
        """Validates string content based on file extension or filename."""
        start = time.perf_counter()
        if content is None:
            return ValidationResult(
                is_valid=False,
                error_message=f"Content cannot be None for '{filename_or_ext}'.",
                validator_name=self.name,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        if filename_or_ext.startswith("."):
            ext = filename_or_ext.lower()
        elif "." in filename_or_ext:
            ext = os.path.splitext(filename_or_ext)[1].lower()
        else:
            ext = f".{filename_or_ext.lower()}"

        if ext in (".py", ".pyw"):
            res = self.ast_validator.validate_code(content, filename=filename_or_ext)
            res.validator_name = self.name
            return res

        if ext == ".json":
            try:
                json.loads(content)
                return ValidationResult(
                    is_valid=True,
                    validator_name=self.name,
                    elapsed_ms=(time.perf_counter() - start) * 1000.0,
                )
            except json.JSONDecodeError as err:
                return ValidationResult(
                    is_valid=False,
                    error_message=f"JSON SyntaxError in '{filename_or_ext}' at line {err.lineno}, col {err.colno}: {err.msg}",
                    validator_name=self.name,
                    elapsed_ms=(time.perf_counter() - start) * 1000.0,
                    details={"lineno": err.lineno, "colno": err.colno, "msg": err.msg},
                )

        if ext in (".yaml", ".yml"):
            return self._validate_yaml(content, filename_or_ext, start)

        try:
            content.encode("utf-8")
            return ValidationResult(
                is_valid=True,
                validator_name=self.name,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )
        except UnicodeEncodeError as err:
            return ValidationResult(
                is_valid=False,
                error_message=f"Text UTF-8 encoding error in '{filename_or_ext}': {str(err)}",
                validator_name=self.name,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

    def validate_diff(
        self,
        source_content: Optional[str],
        target: str,
        replacement: str,
        filename_or_ext: str,
    ) -> ValidationResult:
        """Applies diff in virtual shadow buffer and validates resulting format."""
        start = time.perf_counter()
        if source_content is None:
            return ValidationResult(
                is_valid=False,
                error_message=f"Cannot validate diff in '{filename_or_ext}': source content is None.",
                validator_name=self.name,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )
        try:
            buffer = VirtualShadowBuffer(source_content)
            shadow_content = buffer.apply_replacement(target, replacement)
        except ShadowBufferError as err:
            return ValidationResult(
                is_valid=False,
                error_message=f"Diff anchor error in '{filename_or_ext}': {str(err)}",
                validator_name=self.name,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )
        except Exception as err:
            return ValidationResult(
                is_valid=False,
                error_message=f"Diff application error in '{filename_or_ext}': {str(err)}",
                validator_name=self.name,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        res = self.validate_content(shadow_content, filename_or_ext)
        res.elapsed_ms = (time.perf_counter() - start) * 1000.0
        return res

    def validate(self, tool_name: str, tool_args: Dict[str, Any]) -> ValidationResult:
        """Validates tool call parameters across supported file formats (including nested payloads)."""
        for node in _iter_dict_nodes(tool_args):
            res = self._validate_node(tool_name, node)
            if not res.is_valid:
                return res
        return ValidationResult(is_valid=True, validator_name=self.name)

    def _validate_node(
        self, tool_name: str, tool_args: Dict[str, Any]
    ) -> ValidationResult:
        """Validates a single dict node across supported file formats."""
        start = time.perf_counter()
        path = _first_non_none(
            tool_args,
            (
                "path",
                "file_path",
                "filepath",
                "filename",
                "target_path",
                "Path",
                "file",
            ),
        )

        if path is not None and str(path).strip():
            filename_or_ext = str(path)
        else:
            t_lower = tool_name.lower()
            if any(
                k in t_lower for k in ("python", "ast", "py_eval", "py_repl", "script")
            ) or any(k in tool_args for k in ("python_code", "code", "script")):
                filename_or_ext = ".py"
            elif "json" in t_lower:
                filename_or_ext = ".json"
            elif any(k in t_lower for k in ("yaml", "yml")):
                filename_or_ext = ".yaml"
            else:
                filename_or_ext = ".txt"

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
                str(source_content),
                str(target),
                str(replacement),
                filename_or_ext,
            )

        code_or_content = _first_non_none(
            tool_args,
            ("content", "Content", "code", "python_code", "text", "source", "script"),
        )
        if code_or_content is not None:
            return self.validate_content(str(code_or_content), filename_or_ext)

        return ValidationResult(
            is_valid=True,
            validator_name=self.name,
            elapsed_ms=(time.perf_counter() - start) * 1000.0,
        )
