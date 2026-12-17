"""Zero-Token Reality Gate & Virtual Shadow Buffer for Tool Execution (Phase 2).

Provides local CPU pre-flight validation (<2ms, 0 API tokens) before tool calls execute:
- VirtualShadowBuffer: In-memory diff application with CRLF/LF normalization & single-anchor guard.
- ASTSyntaxValidator: Python syntax validation with shadow-buffer diff integration.
- PathSecurityValidator: Directory traversal & Windows character sanitization.
- MultiFormatSyntaxValidator: Polymorphic validation (.py, .json, .yaml, .md/text).
- ZeroTokenToolGate: High-level pre-flight coordinator with deterministic 1-cycle repair feedback.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union

from .tool_gate_ast import ASTSyntaxValidator as ASTSyntaxValidator
from .tool_gate_formats import MultiFormatSyntaxValidator as MultiFormatSyntaxValidator
from .tool_gate_path import PathSecurityValidator as PathSecurityValidator
from .tool_gate_types import (
    AmbiguousAnchorError as AmbiguousAnchorError,
    AnchorNotFoundError as AnchorNotFoundError,
    ShadowBufferError as ShadowBufferError,
    ToolPreFlightError as ToolPreFlightError,
    ToolPreFlightValidator as ToolPreFlightValidator,
    ValidationResult as ValidationResult,
    VirtualShadowBuffer as VirtualShadowBuffer,
    _first_non_none as _first_non_none,
    _iter_dict_nodes as _iter_dict_nodes,
)


class ZeroTokenToolGate:
    """High-level reality gate coordinator enforcing CPU pre-flight verification (<2ms, 0 tokens).

    Coordinates configured validators (PathSecurityValidator, MultiFormatSyntaxValidator, etc.)
    and generates deterministic feedback formatted for Fast-Path 1-cycle repair.
    """

    def __init__(
        self,
        validators: Optional[Sequence[ToolPreFlightValidator]] = None,
        workspace_root: Optional[Union[str, Path]] = None,
        enforce_sub_2ms: bool = False,
        allow_absolute: Optional[bool] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else None
        self.enforce_sub_2ms = enforce_sub_2ms

        if validators is not None:
            self.validators: List[ToolPreFlightValidator] = list(validators)
            for v in self.validators:
                if (
                    hasattr(v, "workspace_root")
                    and getattr(v, "workspace_root") is None
                    and self.workspace_root
                ):
                    v.workspace_root = self.workspace_root
        else:
            allowed_roots = [self.workspace_root] if self.workspace_root else None
            self.validators = [
                PathSecurityValidator(
                    allowed_roots=allowed_roots,
                    allow_absolute=allow_absolute,
                ),
                MultiFormatSyntaxValidator(workspace_root=self.workspace_root),
            ]

    def add_validator(self, validator: ToolPreFlightValidator) -> None:
        """Adds a validator to the pre-flight pipeline."""
        self.validators.append(validator)

    def validate_tool_call(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
    ) -> ValidationResult:
        """Runs pre-flight validation pipeline on a proposed tool execution."""
        start = time.perf_counter()

        for validator in self.validators:
            res = validator.validate(tool_name, tool_args)
            if not res.is_valid:
                elapsed = (time.perf_counter() - start) * 1000.0
                return ValidationResult(
                    is_valid=False,
                    error_message=res.error_message,
                    validator_name=res.validator_name,
                    elapsed_ms=elapsed,
                    details=res.details,
                )

        elapsed = (time.perf_counter() - start) * 1000.0
        if self.enforce_sub_2ms and elapsed > 2.0:
            return ValidationResult(
                is_valid=False,
                error_message=f"Zero-Token pre-flight latency SLA breach: execution took {elapsed:.2f}ms (>2.0ms threshold).",
                validator_name="ZeroTokenToolGate",
                elapsed_ms=elapsed,
            )

        return ValidationResult(
            is_valid=True,
            error_message=None,
            validator_name="ZeroTokenToolGate",
            elapsed_ms=elapsed,
        )

    def assert_valid(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
    ) -> None:
        """Raises ToolPreFlightError if tool call fails validation."""
        result = self.validate_tool_call(tool_name, tool_args)
        if not result.is_valid:
            raise ToolPreFlightError(
                result.error_message
                or "Tool pre-flight validation rejected execution.",
                validation_result=result,
            )

    def generate_synthetic_feedback(self, result: ValidationResult) -> str:
        """Creates deterministic error descriptions formatted for Fast-Path 1-cycle repair."""
        if result.is_valid:
            return ""

        v_name = result.validator_name
        err_msg = result.error_message or "Validation failed."
        lower_err = err_msg.lower()

        feedback_lines = [
            "[ZERO-TOKEN REALITY GATE: PRE-FLIGHT REJECTION]",
            f"Failed Validator: {v_name}",
            f"Diagnostic: {err_msg}",
            f"Pre-Flight Latency: {result.elapsed_ms:.2f}ms (0 API tokens consumed)",
            "",
            "FAST-PATH 1-CYCLE REPAIR INSTRUCTIONS:",
        ]

        if (
            "anchor" in lower_err
            or "ambiguous" in lower_err
            or "not found in source" in lower_err
        ):
            feedback_lines.extend(
                [
                    "1. Target context anchor was missing or matched multiple times.",
                    "2. Check exact source file text including indentation, comments, and line breaks.",
                    "3. Include additional unique context lines around the target snippet to guarantee exactly 1 match.",
                ]
            )
        elif "failed reading" in lower_err:
            feedback_lines.extend(
                [
                    "1. The target file exists on disk but could not be read (check file permissions, encoding, or file locks).",
                    "2. Verify the file is accessible or provide 'source_content' directly in the tool arguments.",
                ]
            )
        elif "does not exist" in lower_err or "missing source file" in lower_err:
            feedback_lines.extend(
                [
                    "1. The target file specified for the diff does not exist on disk.",
                    "2. Verify the file path before attempting an edit, or create the file first with a write tool.",
                ]
            )
        elif "sla breach" in lower_err or "exceeded sla" in lower_err:
            feedback_lines.extend(
                [
                    "1. Pre-flight validation exceeded the 2ms CPU execution budget.",
                    "2. Optimize payload size or disable strict sub-2ms enforcement for large payloads.",
                ]
            )
        elif "syntaxerror" in lower_err or "json" in lower_err or "yaml" in lower_err:
            feedback_lines.extend(
                [
                    "1. Fix the syntax error at the reported line and column position.",
                    "2. Ensure all quotes, brackets, and language constructs are balanced and closed.",
                    "3. If applying a diff, verify that the resulting file after replacement is valid syntax.",
                ]
            )
        elif (
            "traversal" in lower_err
            or "outside allowed" in lower_err
            or "forbidden" in lower_err
        ):
            feedback_lines.extend(
                [
                    "1. Ensure file paths do not contain directory traversal sequences ('..') or illegal characters.",
                    "2. Keep all target file paths strictly inside the project root directory.",
                ]
            )
        else:
            feedback_lines.append(
                "1. Review tool parameter schema and adjust the failing arguments according to the diagnostic."
            )

        return "\n".join(feedback_lines)
