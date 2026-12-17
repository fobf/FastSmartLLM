"""Comprehensive unit tests for Zero-Token Reality Gate & Virtual Shadow Buffer (Phase 2).

Tests:
1. VirtualShadowBuffer (normal matching, CRLF/LF normalization, missing anchor, duplicate anchor).
2. ASTSyntaxValidator (valid/invalid Python snippets, virtual shadow file diffs).
3. PathSecurityValidator (path traversal rejection, invalid Windows chars, reserved names, root containment).
4. MultiFormatSyntaxValidator (polymorphic routing for .py, .json, .yaml, and .md/text).
5. ZeroTokenToolGate (end-to-end coordinator, sub-5ms timing assertion, synthetic 1-cycle repair feedback).
6. FastSmartToolRegistry integration with ToolGate pre-flight validation.
"""
from pathlib import Path
import time
import pytest

from fast_smart_llm import (
    ValidationResult,
    ToolPreFlightError,
    AnchorNotFoundError,
    AmbiguousAnchorError,
    ToolPreFlightValidator,
    VirtualShadowBuffer,
    ASTSyntaxValidator,
    PathSecurityValidator,
    MultiFormatSyntaxValidator,
    ZeroTokenToolGate,
    FastSmartToolRegistry,
)


# =====================================================================
# 1. VirtualShadowBuffer Tests
# =====================================================================


def test_shadow_buffer_basic_replacement():
    source = "def compute_total(a, b):\n" "    result = a + b\n" "    return result\n"
    buffer = VirtualShadowBuffer(source)
    updated = buffer.apply_replacement(
        target="    result = a + b\n",
        replacement="    result = a * b\n",
    )
    expected = "def compute_total(a, b):\n" "    result = a * b\n" "    return result\n"
    assert updated == expected
    assert buffer.content == expected


def test_shadow_buffer_crlf_lf_normalization():
    # Source has CRLF (\r\n), target has Unix LF (\n)
    source_crlf = "line1\r\nline2\r\nline3\r\n"
    target_lf = "line2\n"
    replacement_lf = "line2_modified\n"

    buffer = VirtualShadowBuffer(source_crlf)
    result = buffer.apply_replacement(target_lf, replacement_lf)
    assert result == "line1\nline2_modified\nline3\n"

    # Preserving line endings restores CRLF when original had CRLF
    buffer2 = VirtualShadowBuffer(source_crlf)
    result_crlf = buffer2.apply_replacement(
        target_lf, replacement_lf, preserve_line_endings=True
    )
    assert result_crlf == "line1\r\nline2_modified\r\nline3\r\n"


def test_shadow_buffer_lf_to_crlf_target():
    # Source has LF (\n), target has CRLF (\r\n)
    source_lf = "header\nbody\nfooter\n"
    target_crlf = "body\r\n"
    replacement = "new_body\r\n"

    buffer = VirtualShadowBuffer(source_lf)
    result = buffer.apply_replacement(target_crlf, replacement)
    assert result == "header\nnew_body\nfooter\n"


def test_shadow_buffer_missing_anchor_error():
    source = "def add(x, y):\n    return x + y\n"
    buffer = VirtualShadowBuffer(source)
    with pytest.raises(AnchorNotFoundError) as exc_info:
        buffer.apply_replacement(
            target="def multiply(x, y):",
            replacement="def multiply(x, y, z):",
        )
    assert "0 matches" in str(exc_info.value)


def test_shadow_buffer_duplicate_anchor_error():
    source = "item = 1\nitem = 1\nresult = 2\n"
    buffer = VirtualShadowBuffer(source)
    with pytest.raises(AmbiguousAnchorError) as exc_info:
        buffer.apply_replacement(
            target="item = 1",
            replacement="item = 99",
        )
    assert "2 occurrences" in str(exc_info.value)


def test_shadow_buffer_empty_anchor_error():
    buffer = VirtualShadowBuffer("content")
    with pytest.raises(ValueError) as exc_info:
        buffer.apply_replacement("", "replacement")
    assert "cannot be empty" in str(exc_info.value)


def test_shadow_buffer_simulate_replacement():
    source = "x = 10\ny = 20\n"
    buffer = VirtualShadowBuffer(source)

    # Success case does not mutate buffer
    success, simulated, err = buffer.simulate_replacement("y = 20", "y = 99")
    assert success is True
    assert simulated == "x = 10\ny = 99\n"
    assert err is None
    assert buffer.content == "x = 10\ny = 20\n"

    # Failure case
    success, sim_fail, err_msg = buffer.simulate_replacement("z = 30", "z = 99")
    assert success is False
    assert sim_fail == source
    assert "0 matches" in err_msg


def test_shadow_buffer_class_methods():
    source = "a = 1\nb = 2"
    result = VirtualShadowBuffer.apply(source, "b = 2", "b = 42")
    assert result == "a = 1\nb = 42"

    ok, res, err = VirtualShadowBuffer.try_apply(source, "not_found", "b = 42")
    assert ok is False
    assert "0 matches" in err


# =====================================================================
# 2. ASTSyntaxValidator Tests
# =====================================================================


def test_ast_valid_python_snippet():
    validator = ASTSyntaxValidator()
    code = (
        "class Processor:\n"
        "    def run(self, data: list[int]) -> int:\n"
        "        return sum(x * 2 for x in data if x > 0)\n"
    )
    result = validator.validate_code(code)
    assert result.is_valid is True
    assert bool(result) is True
    assert result.error_message is None
    assert result.elapsed_ms >= 0.0


def test_ast_invalid_python_snippet():
    validator = ASTSyntaxValidator()
    broken_code = "def foo(\n    return 42"
    result = validator.validate_code(broken_code, filename="broken.py")
    assert result.is_valid is False
    assert bool(result) is False
    assert "SyntaxError" in result.error_message
    assert "broken.py" in result.error_message
    assert result.details is not None
    assert result.details["lineno"] >= 1


def test_ast_shadow_buffer_diff_valid():
    validator = ASTSyntaxValidator()
    source = "def compute(a, b):\n" "    # Placeholder\n" "    return a + b\n"
    # The replacement snippet on its own is NOT valid standalone Python
    # ("    return a * b + 1\n" has indentation error outside of context)
    target = "    return a + b\n"
    replacement = "    return a * b + 1\n"

    result = validator.validate_diff(source, target, replacement, filename="math.py")
    assert result.is_valid is True
    assert result.error_message is None


def test_ast_shadow_buffer_diff_syntax_error():
    validator = ASTSyntaxValidator()
    source = "def compute(a, b):\n    return a + b\n"
    target = "    return a + b\n"
    # Replacement introduces invalid python syntax
    replacement = "    return a +++ \n"

    result = validator.validate_diff(source, target, replacement, filename="math.py")
    assert result.is_valid is False
    assert "SyntaxError" in result.error_message


def test_ast_shadow_buffer_diff_missing_anchor():
    validator = ASTSyntaxValidator()
    source = "def compute(a, b):\n    return a + b\n"
    target = "non_existent_anchor"
    replacement = "    return 0\n"

    result = validator.validate_diff(source, target, replacement)
    assert result.is_valid is False
    assert "Diff anchor error" in result.error_message


def test_ast_tool_call_routing():
    validator = ASTSyntaxValidator()

    # Python file write
    res1 = validator.validate("write_file", {"path": "src/app.py", "content": "x = 1"})
    assert res1.is_valid is True

    # Python file invalid syntax
    res2 = validator.validate("write_file", {"path": "src/app.py", "content": "x =="})
    assert res2.is_valid is False

    # Non-python file should skip AST validation
    res3 = validator.validate(
        "write_file", {"path": "config.json", "content": "not python at all"}
    )
    assert res3.is_valid is True

    # Diff with source_content provided
    res4 = validator.validate(
        "edit_file",
        {
            "path": "module.py",
            "source_content": "val = 1\n",
            "target": "val = 1",
            "replacement": "val = 2",
        },
    )
    assert res4.is_valid is True


# =====================================================================
# 3. PathSecurityValidator Tests
# =====================================================================


def test_path_security_valid_paths(tmp_path: Path):
    validator = PathSecurityValidator(allowed_roots=[tmp_path])
    valid_file = tmp_path / "src" / "script.py"

    res = validator.validate_path(str(valid_file))
    assert res.is_valid is True

    # Relative path inside allowed root
    res_rel = validator.validate_path("sub/file.py")
    assert res_rel.is_valid is True


def test_path_security_traversal_rejection(tmp_path: Path):
    validator = PathSecurityValidator(allowed_roots=[tmp_path])

    # Simple traversal
    res1 = validator.validate_path("../outside.py")
    assert res1.is_valid is False
    assert "outside allowed workspace root" in res1.error_message

    # Nested traversal
    res2 = validator.validate_path("sub/../../escape.py")
    assert res2.is_valid is False

    # URL-encoded traversal
    res3 = validator.validate_path("sub/%2e%2e/escape.py")
    assert res3.is_valid is False
    assert "%2e%2e" in res3.error_message

    # Null byte injection
    res4 = validator.validate_path("file.py\0.txt")
    assert res4.is_valid is False
    assert "Null byte" in res4.error_message


def test_path_security_invalid_windows_characters():
    validator = PathSecurityValidator()

    illegal_samples = [
        "file<name>.py",
        "file>name.py",
        'file"name.py',
        "file|pipe.txt",
        "file?quest.json",
        "file*star.md",
        "sub/dir:stream.txt",
    ]
    for sample in illegal_samples:
        res = validator.validate_path(sample)
        assert res.is_valid is False, f"Expected invalid for {sample}"


def test_path_security_reserved_device_names():
    validator = PathSecurityValidator()
    reserved_samples = [
        "con.txt",
        "CON.py",
        "aux.json",
        "PRN",
        "NUL.log",
        "com1.dat",
        "lpt9.bin",
        "dir/aux.py",
    ]
    for sample in reserved_samples:
        res = validator.validate_path(sample)
        assert res.is_valid is False, f"Expected reserved device error for {sample}"
        assert "reserved Windows device name" in res.error_message


def test_path_security_allow_absolute_false():
    validator = PathSecurityValidator(allow_absolute=False)
    # Absolute paths rejected
    res_abs = validator.validate_path("C:/Projects/script.py")
    assert res_abs.is_valid is False
    assert "allow_absolute=False" in res_abs.error_message

    # Relative paths allowed
    res_rel = validator.validate_path("src/script.py")
    assert res_rel.is_valid is True


def test_path_security_normalize_path(tmp_path: Path):
    validator = PathSecurityValidator(allowed_roots=[tmp_path])
    norm = validator.normalize_path("src/app.py")
    assert norm == (tmp_path / "src" / "app.py").resolve()

    abs_p = (tmp_path / "file.txt").resolve()
    norm_abs = validator.normalize_path(str(abs_p))
    assert norm_abs == abs_p


def test_path_security_tool_args_validation(tmp_path: Path):
    validator = PathSecurityValidator(allowed_roots=[tmp_path])

    res_ok = validator.validate("read_file", {"path": str(tmp_path / "doc.txt")})
    assert res_ok.is_valid is True

    res_fail = validator.validate("read_file", {"path": "../secret_key.pem"})
    assert res_fail.is_valid is False


# =====================================================================
# 4. MultiFormatSyntaxValidator Tests
# =====================================================================


def test_multi_format_python():
    validator = MultiFormatSyntaxValidator()
    res_ok = validator.validate_content("def f(): return 1", "test.py")
    assert res_ok.is_valid is True

    res_fail = validator.validate_content("def f(: return 1", "test.py")
    assert res_fail.is_valid is False
    assert "SyntaxError" in res_fail.error_message


def test_multi_format_json():
    validator = MultiFormatSyntaxValidator()
    valid_json = '{"name": "FastSmartLLM", "version": [0, 1, 0], "enabled": true}'
    res_ok = validator.validate_content(valid_json, "config.json")
    assert res_ok.is_valid is True

    invalid_json = '{"name": "FastSmartLLM", trailing_comma,}'
    res_fail = validator.validate_content(invalid_json, "config.json")
    assert res_fail.is_valid is False
    assert "JSON SyntaxError" in res_fail.error_message


def test_multi_format_yaml():
    validator = MultiFormatSyntaxValidator()
    valid_yaml = (
        "project: FastSmartLLM\n" "settings:\n" "  cache: true\n" "  timeout: 30\n"
    )
    res_ok = validator.validate_content(valid_yaml, "config.yaml")
    assert res_ok.is_valid is True

    # Broken YAML
    invalid_yaml = "project: FastSmartLLM\nsettings: : : broken : :"
    res_fail = validator.validate_content(invalid_yaml, "config.yml")
    assert res_fail.is_valid is False
    assert "YAML SyntaxError" in res_fail.error_message


def test_multi_format_yaml_fallback_tabs():
    # Verify fallback checks tabs in indentation
    err_ok, err_msg = MultiFormatSyntaxValidator._fallback_yaml_check(
        "root:\n\tinvalid_tab_indent: true"
    )
    assert err_ok is False
    assert "Tab characters are forbidden" in err_msg


def test_multi_format_text_and_markdown():
    validator = MultiFormatSyntaxValidator()
    valid_md = "# Architecture\n\n- Radix Prefix Caching\n- Zero-Token Reality Gate\n"
    res_ok = validator.validate_content(valid_md, "README.md")
    assert res_ok.is_valid is True

    valid_txt = "Plain text configuration values\nLine 2\n"
    res_txt = validator.validate_content(valid_txt, "notes.txt")
    assert res_txt.is_valid is True


def test_multi_format_diff_validation():
    validator = MultiFormatSyntaxValidator()
    source_json = '{\n  "status": "pending"\n}\n'
    target = '  "status": "pending"'
    replacement = '  "status": "active"'

    res_ok = validator.validate_diff(
        source_json, target, replacement, filename_or_ext="state.json"
    )
    assert res_ok.is_valid is True

    # Diff producing invalid JSON
    bad_replacement = '  "status": "active",'  # illegal trailing comma
    res_fail = validator.validate_diff(
        source_json, target, bad_replacement, filename_or_ext="state.json"
    )
    assert res_fail.is_valid is False
    assert "JSON SyntaxError" in res_fail.error_message


# =====================================================================
# 5. ZeroTokenToolGate Tests & Timing Assertions
# =====================================================================


def test_zero_token_gate_valid_call(tmp_path: Path):
    gate = ZeroTokenToolGate(workspace_root=tmp_path)
    file_path = str(tmp_path / "main.py")

    res = gate.validate_tool_call(
        "write_file",
        {
            "path": file_path,
            "content": "def run():\n    return 'OK'\n",
        },
    )
    assert res.is_valid is True
    assert res.error_message is None
    # CPU latency verification (<5ms assertion, typical <1ms)
    assert res.elapsed_ms < 5.0


def test_zero_token_gate_sub_5ms_timing_benchmark():
    gate = ZeroTokenToolGate()
    args = {
        "path": "test_script.py",
        "content": (
            "def benchmark(n: int) -> int:\n"
            "    total = 0\n"
            "    for i in range(n):\n"
            "        total += i\n"
            "    return total\n"
        ),
    }

    # Run 10 consecutive pre-flight evaluations to benchmark CPU timing
    latencies = []
    for _ in range(10):
        res = gate.validate_tool_call("write_file", args)
        assert res.is_valid is True
        latencies.append(res.elapsed_ms)

    avg_latency = sum(latencies) / len(latencies)
    max_latency = max(latencies)
    # Strict sub-5ms SLA
    assert max_latency < 5.0, f"Max latency was {max_latency}ms (exceeds 5ms SLA)"
    assert avg_latency < 2.0, f"Avg latency was {avg_latency}ms (exceeds 2ms target)"


def test_zero_token_gate_rejects_path_traversal(tmp_path: Path):
    gate = ZeroTokenToolGate(workspace_root=tmp_path)
    res = gate.validate_tool_call(
        "write_file",
        {
            "path": "../evil.py",
            "content": "print('exploit')",
        },
    )
    assert res.is_valid is False
    assert "outside allowed workspace root" in res.error_message
    assert res.elapsed_ms < 5.0


def test_zero_token_gate_rejects_syntax_error(tmp_path: Path):
    gate = ZeroTokenToolGate(workspace_root=tmp_path)
    res = gate.validate_tool_call(
        "write_file",
        {
            "path": str(tmp_path / "module.py"),
            "content": "class BadSyntax(\n",
        },
    )
    assert res.is_valid is False
    assert "SyntaxError" in res.error_message


def test_zero_token_gate_assert_valid():
    gate = ZeroTokenToolGate()
    # Should not raise for valid tool call
    gate.assert_valid("write_file", {"path": "src/ok.py", "content": "x = 1\n"})

    # Should raise ToolPreFlightError for invalid tool call
    with pytest.raises(ToolPreFlightError) as exc_info:
        gate.assert_valid(
            "write_file", {"path": "src/broken.py", "content": "x = == 2\n"}
        )
    assert exc_info.value.validation_result is not None
    assert exc_info.value.validation_result.is_valid is False


def test_zero_token_gate_synthetic_feedback():
    gate = ZeroTokenToolGate()

    # 1. Anchor mismatch feedback
    res_anchor = ValidationResult(
        is_valid=False,
        error_message="Diff anchor error in 'app.py': Target search anchor not found in source text (0 matches).",
        validator_name="ASTSyntaxValidator",
        elapsed_ms=0.45,
    )
    fb_anchor = gate.generate_synthetic_feedback(res_anchor)
    assert "[ZERO-TOKEN REALITY GATE: PRE-FLIGHT REJECTION]" in fb_anchor
    assert "Target context anchor was missing or matched multiple times" in fb_anchor
    assert "FAST-PATH 1-CYCLE REPAIR INSTRUCTIONS:" in fb_anchor

    # 2. Syntax error feedback
    res_syntax = ValidationResult(
        is_valid=False,
        error_message="Python SyntaxError in 'calc.py' at line 3, col 5: invalid syntax",
        validator_name="ASTSyntaxValidator",
        elapsed_ms=0.32,
    )
    fb_syntax = gate.generate_synthetic_feedback(res_syntax)
    assert "Fix the syntax error at the reported line and column" in fb_syntax

    # 3. Path traversal feedback
    res_path = ValidationResult(
        is_valid=False,
        error_message="Path traversal / access error: Path '../secret.env' is outside allowed workspace root(s).",
        validator_name="PathSecurityValidator",
        elapsed_ms=0.18,
    )
    fb_path = gate.generate_synthetic_feedback(res_path)
    assert "Keep all target file paths strictly inside the project root" in fb_path

    # 4. Valid result returns empty feedback
    res_valid = ValidationResult(is_valid=True)
    assert gate.generate_synthetic_feedback(res_valid) == ""


# =====================================================================
# 6. FastSmartToolRegistry Integration Tests
# =====================================================================


def test_tool_registry_with_gate_integration(tmp_path: Path):
    gate = ZeroTokenToolGate(workspace_root=tmp_path)
    registry = FastSmartToolRegistry(tool_gate=gate)

    @registry.register
    def save_code(path: str, content: str) -> str:
        """Saves code to target file.

        :param path: Destination file path
        :param content: Code content to save
        """
        return f"Saved {len(content)} bytes to {path}"

    # Valid execution passes through gate and succeeds
    valid_path = str(tmp_path / "valid.py")
    test_content = "def test():\n    return 42\n"
    res = registry.execute("save_code", path=valid_path, content=test_content)
    assert res == f"Saved {len(test_content)} bytes to {valid_path}"

    # Invalid execution (syntax error) blocked by gate before tool executes
    with pytest.raises(ToolPreFlightError) as exc_info:
        registry.execute("save_code", path=valid_path, content="def broken_syntax(:\n")
    assert "SyntaxError" in str(exc_info.value)

    # Invalid execution (path traversal) blocked by gate before tool executes
    with pytest.raises(ToolPreFlightError) as exc_info:
        registry.execute("save_code", path="../escaped.py", content="print('hello')\n")
    assert "outside allowed workspace root" in str(exc_info.value)


@pytest.mark.asyncio
async def test_tool_registry_async_gate_integration(tmp_path: Path):
    gate = ZeroTokenToolGate(workspace_root=tmp_path)
    registry = FastSmartToolRegistry(tool_gate=gate)

    @registry.register
    async def asave_code(path: str, content: str) -> str:
        """Asynchronously saves code.

        :param path: Destination file path
        :param content: Code content
        """
        return f"Async saved {path}"

    # Valid async execution
    valid_path = str(tmp_path / "async_valid.py")
    res = await registry.aexecute("asave_code", path=valid_path, content="x = 100\n")
    assert res == f"Async saved {valid_path}"

    # Invalid async execution blocked
    with pytest.raises(ToolPreFlightError):
        await registry.aexecute("asave_code", path=valid_path, content="broken def (\n")


# =====================================================================
# 7. Edge Cases & Boundary Value Tests
# =====================================================================


def test_shadow_buffer_sequential_edits():
    source = "def foo():\n    step1 = True\n    step2 = False\n    return 0\n"
    buf = VirtualShadowBuffer(source)
    buf.apply_replacement("    step1 = True\n", "    step1 = 'done'\n")
    buf.apply_replacement("    step2 = False\n", "    step2 = 'done'\n")
    expected = "def foo():\n    step1 = 'done'\n    step2 = 'done'\n    return 0\n"
    assert buf.content == expected


def test_shadow_buffer_unicode_content():
    source = "title = 'Привіт Світ' # Ukrainian greeting 🚀\nversion = 1\n"
    buf = VirtualShadowBuffer(source)
    buf.apply_replacement("version = 1", "version = 2")
    assert "Привіт Світ" in buf.content
    assert "version = 2" in buf.content


def test_path_security_empty_and_whitespace_paths():
    validator = PathSecurityValidator()
    assert validator.validate_path("").is_valid is False
    assert validator.validate_path("   ").is_valid is False


def test_path_security_case_insensitivity(tmp_path: Path):
    validator = PathSecurityValidator(allowed_roots=[tmp_path])
    file_path = tmp_path / "SubDir" / "Module.py"
    # Mixed-case variant of the path should still be within allowed root
    mixed_path = str(file_path).swapcase()
    res = validator.validate_path(mixed_path)
    # On Windows, filesystem paths are case-insensitive
    import os

    if os.name == "nt":
        assert res.is_valid is True


def test_ast_validator_empty_code():
    validator = ASTSyntaxValidator()
    # Empty string is valid Python module
    res = validator.validate_code("")
    assert res.is_valid is True


def test_multi_format_unknown_extension_fallback():
    validator = MultiFormatSyntaxValidator()
    # Unknown extension should fall back to UTF-8 validation
    res = validator.validate_content("configuration = value", "settings.ini")
    assert res.is_valid is True


def test_multi_format_corrupt_surrogate_text():
    validator = MultiFormatSyntaxValidator()
    # Lone surrogate cannot be encoded to UTF-8
    bad_unicode = "broken text \ud800 string"
    res = validator.validate_content(bad_unicode, "notes.txt")
    assert res.is_valid is False
    assert "UTF-8 encoding error" in res.error_message


def test_zero_token_gate_custom_validator():
    class DisallowFooValidator(ToolPreFlightValidator):
        def validate(self, tool_name: str, tool_args: dict) -> ValidationResult:
            if "foo" in tool_args.get("content", ""):
                return ValidationResult(
                    is_valid=False,
                    error_message="The word 'foo' is forbidden.",
                    validator_name=self.name,
                )
            return ValidationResult(is_valid=True, validator_name=self.name)

    gate = ZeroTokenToolGate(validators=[DisallowFooValidator()])
    res_fail = gate.validate_tool_call("write", {"content": "contains foo here"})
    assert res_fail.is_valid is False
    assert "DisallowFooValidator" in res_fail.validator_name

    res_ok = gate.validate_tool_call("write", {"content": "clean content"})
    assert res_ok.is_valid is True


def test_multi_format_python_eval_without_path():
    gate = ZeroTokenToolGate()

    # Invalid Python syntax in tool without path argument should be caught
    res_bad = gate.validate_tool_call("python_eval", {"code": "def broken(:"})
    assert res_bad.is_valid is False
    assert "SyntaxError" in res_bad.error_message

    # Valid Python in tool without path
    res_good = gate.validate_tool_call("py_repl", {"code": "def ok(): return 1\n"})
    assert res_good.is_valid is True

    # Python argument key detection
    res_key = gate.validate_tool_call("custom_tool", {"python_code": "x =="})
    assert res_key.is_valid is False
    assert "SyntaxError" in res_key.error_message


def test_tool_gate_enforce_sub_2ms_sla():
    class SlowValidator(ToolPreFlightValidator):
        def validate(self, tool_name: str, tool_args: dict) -> ValidationResult:
            time.sleep(0.003)  # 3ms delay
            return ValidationResult(is_valid=True, validator_name=self.name)

    gate = ZeroTokenToolGate(validators=[SlowValidator()], enforce_sub_2ms=True)
    res = gate.validate_tool_call("any_tool", {})
    assert res.is_valid is False
    assert "SLA breach" in res.error_message
    assert res.elapsed_ms >= 2.0


def test_diff_validation_missing_file_rejected(caplog, tmp_path):
    gate = ZeroTokenToolGate()

    # Diff on non-existent file
    res = gate.validate_tool_call(
        "edit_file",
        {
            "path": "non_existent_file_xyz_9876.py",
            "target": "foo",
            "replacement": "bar",
        },
    )
    assert res.is_valid is False
    assert "does not exist on disk" in res.error_message

    # Diff without path and without source_content
    res_no_source = gate.validate_tool_call(
        "edit_file",
        {
            "target": "foo",
            "replacement": "bar",
        },
    )
    assert res_no_source.is_valid is False
    assert "missing source file or source_content" in res_no_source.error_message

    # Diff on existing file that fails to read (e.g. PermissionError or OS lock)
    existing_py = tmp_path / "locked_file.py"
    existing_py.write_text("x = 10\n", encoding="utf-8")

    from unittest.mock import patch
    import logging

    with caplog.at_level(logging.DEBUG):
        with patch(
            "builtins.open", side_effect=PermissionError("Access denied (mock test)")
        ):
            gate_tmp = ZeroTokenToolGate(workspace_root=tmp_path)
            res_locked = gate_tmp.validate_tool_call(
                "edit_file",
                {
                    "path": str(existing_py),
                    "target": "x = 10\n",
                    "replacement": "x = 20\n",
                },
            )
            assert res_locked.is_valid is False
            assert "Failed reading target file" in res_locked.error_message
            assert "Access denied" in res_locked.error_message

            feedback = gate.generate_synthetic_feedback(res_locked)
            assert "exists on disk but could not be read" in feedback

            # Confirm logger.debug logged the failure
            log_records = [
                r for r in caplog.records if "Failed reading file" in r.message
            ]
            assert len(log_records) >= 1
            assert "Access denied" in log_records[0].message

    # Also test MultiFormatSyntaxValidator directly for non-py diff (e.g. .json)
    existing_json = tmp_path / "locked_file.json"
    existing_json.write_text('{"a": 1}\n', encoding="utf-8")
    multi_validator = MultiFormatSyntaxValidator()

    with caplog.at_level(logging.DEBUG):
        with patch(
            "builtins.open", side_effect=OSError("Sharing violation (mock test)")
        ):
            res_json = multi_validator.validate(
                "edit_file",
                {
                    "path": str(existing_json),
                    "target": '"a": 1',
                    "replacement": '"a": 2',
                },
            )
            assert res_json.is_valid is False
            assert "Failed reading target file" in res_json.error_message
            assert "Sharing violation" in res_json.error_message


def test_defensive_none_inputs():
    # VirtualShadowBuffer with None
    buf = VirtualShadowBuffer(None)
    assert buf.content == ""

    # ASTSyntaxValidator with None code
    ast_val = ASTSyntaxValidator()
    res1 = ast_val.validate_code(None)
    assert res1.is_valid is False
    assert "cannot be None" in res1.error_message

    res2 = ast_val.validate_diff(None, "a", "b")
    assert res2.is_valid is False
    assert "source content is None" in res2.error_message

    # MultiFormatSyntaxValidator with None
    mf_val = MultiFormatSyntaxValidator()
    res3 = mf_val.validate_content(None, "notes.txt")
    assert res3.is_valid is False
    assert "cannot be None" in res3.error_message


def test_path_security_unc_paths():
    validator = PathSecurityValidator(allowed_roots=None)

    # Windows UNC network path with backslashes
    res_unc = validator.validate_path(r"\\evil-server\share\file.txt")
    assert res_unc.is_valid is False
    assert "UNC network paths are forbidden" in res_unc.error_message

    # Forward slash UNC path
    res_unc_fwd = validator.validate_path("//evil-server/share/file.txt")
    assert res_unc_fwd.is_valid is False
    assert "UNC network paths are forbidden" in res_unc_fwd.error_message


def test_path_security_reserved_device_trailing_spaces_and_dots():
    validator = PathSecurityValidator()

    # Trailing space before extension on reserved device name
    res_space = validator.validate_path("con .txt")
    assert res_space.is_valid is False

    res_nul = validator.validate_path("nul .py")
    assert res_nul.is_valid is False

    # Trailing space in directory component
    res_dir = validator.validate_path("sub/dir /file.txt")
    assert res_dir.is_valid is False
    assert "trailing whitespace or dot" in res_dir.error_message


def test_shadow_buffer_apply_preserve_line_endings():
    source_crlf = "a = 1\r\nb = 2\r\n"
    res = VirtualShadowBuffer.apply(
        source_crlf, "b = 2\r\n", "b = 99\r\n", preserve_line_endings=True
    )
    assert res == "a = 1\r\nb = 99\r\n"

    ok, simulated, err = VirtualShadowBuffer.try_apply(
        source_crlf, "b = 2\r\n", "b = 99\r\n", preserve_line_endings=True
    )
    assert ok is True
    assert simulated == "a = 1\r\nb = 99\r\n"


def test_fallback_yaml_escaped_quotes():
    # Escaped single quote via double single-quotes in YAML
    ok1, err1 = MultiFormatSyntaxValidator._fallback_yaml_check(
        "title: 'It''s working'"
    )
    assert ok1 is True
    assert err1 is None

    # Escaped double quotes
    ok2, err2 = MultiFormatSyntaxValidator._fallback_yaml_check(
        'message: "He said \\"Antigravity\\""'
    )
    assert ok2 is True
    assert err2 is None


def test_registry_execute_unregistered_tool_keyerror():
    gate = ZeroTokenToolGate()
    registry = FastSmartToolRegistry(tool_gate=gate)

    with pytest.raises(KeyError) as exc_info:
        registry.execute("completely_unknown_tool", path="bad<path>")
    assert "not registered" in str(exc_info.value)


def test_tool_gate_empty_string_args_not_skipped_by_falsy_or():
    gate = ZeroTokenToolGate()

    # Empty target anchor must be rejected, not skipped
    res_empty_target = gate.validate_tool_call(
        "edit_file",
        {
            "path": "app.py",
            "source_content": "x = 1\n",
            "target": "",
            "replacement": "x = 2\n",
        },
    )
    assert res_empty_target.is_valid is False
    assert "cannot be empty" in (res_empty_target.error_message or "")

    # Empty replacement deleting body of `def` causes IndentationError
    res_empty_replacement = gate.validate_tool_call(
        "edit_file",
        {
            "path": "app.py",
            "source_content": "def f():\n    return 1\n",
            "target": "    return 1\n",
            "replacement": "",
        },
    )
    assert res_empty_replacement.is_valid is False
    assert "SyntaxError" in (res_empty_replacement.error_message or "")

    # Empty content for JSON file must fail JSON validation
    res_empty_json = gate.validate_tool_call(
        "write_file",
        {"path": "config.json", "content": ""},
    )
    assert res_empty_json.is_valid is False
    assert "JSON SyntaxError" in (res_empty_json.error_message or "")


def test_tool_gate_nested_dicts_and_pydantic_models(tmp_path: Path):
    from pydantic import BaseModel

    class NestedWriteParams(BaseModel):
        path: str
        content: str

    gate = ZeroTokenToolGate(workspace_root=tmp_path)

    # Nested dict path traversal
    res_nested_path = gate.validate_tool_call(
        "write_file",
        {"params": {"path": "../evil.py", "content": "x = 1\n"}},
    )
    assert res_nested_path.is_valid is False
    assert "outside allowed workspace root" in (res_nested_path.error_message or "")

    # Nested dict syntax error
    res_nested_syntax = gate.validate_tool_call(
        "write_file",
        {"params": {"path": "ok.py", "content": "def broken(:\n"}},
    )
    assert res_nested_syntax.is_valid is False
    assert "SyntaxError" in (res_nested_syntax.error_message or "")

    # Nested Pydantic model instance
    res_model = gate.validate_tool_call(
        "write_file",
        {"params": NestedWriteParams(path="../escape.py", content="x = 1\n")},
    )
    assert res_model.is_valid is False
    assert "outside allowed workspace root" in (res_model.error_message or "")


def test_tool_gate_workspace_root_does_not_fallback_to_cwd(tmp_path: Path):
    # pyproject.toml exists in CWD, NOT in tmp_path
    assert Path("pyproject.toml").is_file()
    gate = ZeroTokenToolGate(workspace_root=tmp_path)
    res = gate.validate_tool_call(
        "edit_file",
        {
            "path": "pyproject.toml",
            "target": "name",
            "replacement": "other",
        },
    )
    assert res.is_valid is False
    assert "does not exist on disk" in (res.error_message or "")


def test_path_security_trailing_and_leading_whitespace_not_masked():
    validator = PathSecurityValidator()
    res_trailing = validator.validate_path("file.txt ")
    assert res_trailing.is_valid is False
    assert "trailing whitespace" in (res_trailing.error_message or "")

    res_leading = validator.validate_path(" ../evil.txt")
    assert res_leading.is_valid is False
    assert "leading whitespace" in (res_leading.error_message or "")


def test_zero_token_gate_blocks_absolute_paths_when_workspace_root_none():
    gate = ZeroTokenToolGate()
    res_posix = gate.validate_tool_call("read_file", {"path": "/etc/passwd"})
    assert res_posix.is_valid is False
    assert "allow_absolute=False" in (res_posix.error_message or "")

    res_win = gate.validate_tool_call(
        "read_file", {"path": "C:/Windows/System32/cmd.exe"}
    )
    assert res_win.is_valid is False
    assert "allow_absolute=False" in (res_win.error_message or "")
