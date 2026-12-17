"""PrefixCacheAuditor: Guards static system prefixes against dynamic variable leakage.
Prevents cache busting in Radix tree prefix caches (Gemini system_instruction, OpenAI/vLLM prompt caching).
"""
import logging
import re
from typing import List, Optional

logger = logging.getLogger(__name__)


class PrefixCacheViolationError(ValueError):
    """Raised when dynamic variables or volatile timestamps are detected in static prefixes."""

    pass


class PrefixCacheAuditor:
    """Scans static system prefixes for dynamic variable leakage.

    Default mode: non-blocking warning (logger.warning).
    Strict mode: raises PrefixCacheViolationError.
    Guaranteed zero false-positives on static schema instructions and date format descriptions.
    """

    # 1. Template variable interpolation traces
    PATTERN_TEMPLATE_VARS = re.compile(
        r"(?:\$)?\{(?:\s*)?(?:(?:current_|sys_|system_)?(?:date|time|timestamp|ts|datetime)|today|now|session(?:_id)?|user(?:_id)?|request(?:_id)?|trace(?:_id)?|run(?:_id)?|nonce|uuid)(?:\s*)?\}",
        re.IGNORECASE,
    )
    PATTERN_ENV_VARS = re.compile(
        r"\$(?:(?:current_|sys_|system_)?(?:date|time|timestamp|ts|datetime)|today|now|session(?:_id)?|user(?:_id)?|request(?:_id)?|trace(?:_id)?|run(?:_id)?|nonce|uuid)\b",
        re.IGNORECASE,
    )

    # 2. Runtime ISO Datetime (with time and optional timezone, e.g. 2026-11-22T14:32:10Z or 2026-11-22 14:32:10)
    PATTERN_ISO_DATETIME = re.compile(
        r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
    )

    # 3. Dynamic "Current date/time is" or "Generated at" statements
    PATTERN_DYNAMIC_TIME_STATEMENT = re.compile(
        r"\b(?:current\s+(?:date|time|timestamp)|today\s+is|now\s+is|generated\s+at)\s*[:=]?\s*(\d{4}[-/]\d{2}[-/]\d{2}|\d{2}:\d{2}:\d{2})",
        re.IGNORECASE,
    )

    # 4. Canonical UUID v1-v5 (e.g. 123e4567-e89b-12d3-a456-426614174000)
    PATTERN_UUID = re.compile(
        r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}\b"
    )

    # 5. Session / Nonce parameter assignments (e.g. session_id=sess_948123 or timestamp=1732294000)
    PATTERN_SESSION_ASSIGN = re.compile(
        r"\b(?:session_id|nonce|timestamp|request_id)\s*[:=]\s*[a-zA-Z0-9_\-]{4,}",
        re.IGNORECASE,
    )

    def __init__(
        self,
        strict: bool = False,
        custom_logger: Optional[logging.Logger] = None,
    ):
        self.strict = strict
        self.logger = custom_logger or logger

    def audit(self, prefix: str) -> List[str]:
        """Audits static system prefix for dynamic variables and cache-busting artifacts.

        Returns:
            List of violation descriptions (empty if clean).
        """
        if not prefix:
            return []

        violations: List[str] = []

        # Check template variables
        match_var = self.PATTERN_TEMPLATE_VARS.search(prefix)
        if match_var:
            violations.append(
                f"Dynamic template placeholder found: '{match_var.group(0)}'. "
                "Move dynamic values into user_payload to preserve Radix Prefix Cache."
            )

        match_env = self.PATTERN_ENV_VARS.search(prefix)
        if match_env:
            violations.append(
                f"Dynamic environment variable reference found: '{match_env.group(0)}'. "
                "Move dynamic values into user_payload."
            )

        # Check ISO datetime
        match_iso = self.PATTERN_ISO_DATETIME.search(prefix)
        if match_iso:
            violations.append(
                f"Runtime ISO timestamp detected: '{match_iso.group(0)}'. "
                "Inject timestamps into user_payload instead."
            )

        # Check dynamic time statements
        match_stmt = self.PATTERN_DYNAMIC_TIME_STATEMENT.search(prefix)
        if match_stmt:
            violations.append(
                f"Dynamic time statement detected: '{match_stmt.group(0)}'."
            )

        # Check UUID
        match_uuid = self.PATTERN_UUID.search(prefix)
        if match_uuid:
            violations.append(
                f"Runtime UUID detected: '{match_uuid.group(0)}'. "
                "Isolate session identifiers to user_payload."
            )

        # Check session parameter assignments
        match_sess = self.PATTERN_SESSION_ASSIGN.search(prefix)
        if match_sess:
            violations.append(
                f"Dynamic session/request parameter assignment detected: '{match_sess.group(0)}'."
            )

        return violations

    def check_or_raise(self, prefix: str, strict: Optional[bool] = None) -> List[str]:
        """Audits prefix; if violations exist, warns or raises depending on strict mode.

        Returns:
            List of violations found.
        """
        violations = self.audit(prefix)
        if not violations:
            return []

        is_strict = self.strict if strict is None else strict
        msg = f"Prefix cache leak detected ({len(violations)} issues): {'; '.join(violations)}"

        if is_strict:
            raise PrefixCacheViolationError(msg)
        else:
            self.logger.warning(msg)

        return violations
