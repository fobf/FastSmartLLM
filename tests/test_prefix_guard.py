"""Tests for prefix_guard: PrefixCacheAuditor and PrefixCacheViolationError.
"""
import pytest
from fast_smart_llm.prefix_guard import (
    PrefixCacheAuditor,
    PrefixCacheViolationError,
)


def test_prefix_cache_auditor_clean_prefix():
    """Verify clean static prefix produces zero violations."""
    auditor = PrefixCacheAuditor(strict=True)
    clean_prefix = (
        "You are an Institutional Senior Security Auditor. "
        "Analyze code snippets with mathematical rigor and AST safety."
    )
    violations = auditor.audit(clean_prefix)
    assert len(violations) == 0
    # Should not raise
    auditor.check_or_raise(clean_prefix)


def test_prefix_cache_auditor_no_false_positives_on_date_formats():
    """Verify static date format instructions do not trigger false positives."""
    auditor = PrefixCacheAuditor(strict=True)
    schema_instructions = [
        "You must output dates in format YYYY-MM-DD or 2026-01-01.",
        "Expected JSON schema: {lesson_id: string, score: integer}.",
        "Allowed statuses are: ['PENDING', 'ACTIVE', 'COMPLETED'].",
    ]
    for prompt in schema_instructions:
        violations = auditor.audit(prompt)
        assert len(violations) == 0, f"False positive triggered for: {prompt}"
        auditor.check_or_raise(prompt)


def test_prefix_cache_auditor_detects_template_variables():
    """Verify template placeholders like {date} or ${ts} are detected."""
    auditor = PrefixCacheAuditor(strict=False)

    prefix1 = "You are an assistant. Current date is {date}."
    v1 = auditor.audit(prefix1)
    assert len(v1) == 1
    assert "Dynamic template placeholder" in v1[0]

    prefix2 = "System prompt generated at ${timestamp}."
    v2 = auditor.audit(prefix2)
    assert len(v2) == 1
    assert "Dynamic template placeholder" in v2[0]


def test_prefix_cache_auditor_detects_iso_datetime():
    """Verify runtime ISO timestamps are detected."""
    auditor = PrefixCacheAuditor(strict=False)
    prefix = "Audit started at 2026-11-22T14:32:10Z."
    violations = auditor.audit(prefix)
    assert len(violations) == 1
    assert "Runtime ISO timestamp" in violations[0]


def test_prefix_cache_auditor_detects_uuid_and_session():
    """Verify UUIDs and session parameter assignments are detected."""
    auditor = PrefixCacheAuditor(strict=False)
    prefix = "User session_id=sess_948123 with id 123e4567-e89b-12d3-a456-426614174000."
    violations = auditor.audit(prefix)
    assert len(violations) >= 2


def test_prefix_cache_auditor_strict_mode_raises():
    """Verify strict mode raises PrefixCacheViolationError on violations."""
    auditor = PrefixCacheAuditor(strict=True)
    bad_prefix = "Process for user {user_id}."
    with pytest.raises(PrefixCacheViolationError) as exc_info:
        auditor.check_or_raise(bad_prefix)
    assert "Prefix cache leak detected" in str(exc_info.value)
    assert "{user_id}" in str(exc_info.value)


def test_prefix_cache_auditor_non_strict_warning(caplog):
    """Verify non-strict mode does not raise, but logs warning."""
    import logging

    auditor = PrefixCacheAuditor(strict=False)
    bad_prefix = "Process for user {user_id}."
    with caplog.at_level(logging.WARNING):
        violations = auditor.check_or_raise(bad_prefix)
    assert len(violations) == 1
    assert "Prefix cache leak detected" in caplog.text


def test_prefix_cache_auditor_detects_expanded_template_and_timestamps():
    """Verify auditor catches {current_date}, ${run_id}, and non-T runtime timestamps."""
    auditor = PrefixCacheAuditor(strict=False)

    v1 = auditor.audit("Generated on {current_date} for system.")
    assert len(v1) == 1
    assert "Dynamic template placeholder" in v1[0]

    v2 = auditor.audit("Audit generated at 2026-11-22 14:32:10 UTC.")
    assert len(v2) >= 1

    v3 = auditor.audit("Run tracking code ${run_id}.")
    assert len(v3) == 1
    assert "Dynamic template placeholder" in v3[0]
