"""Tool output prefix-stabilization sanitizer and thinking-budget router."""
from __future__ import annotations

from collections import OrderedDict
import json
import re
import threading
from typing import Any, List, Optional, Union

from .tools import Tool, ToolMetadata, ToolTier


class ToolOutputSanitizer:
    """Sanitizes tool output to preserve prefix caching and compress verbose context."""

    PATTERN_ISO_TIMESTAMP = re.compile(
        r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?\b"
    )
    PATTERN_RFC_DATE = re.compile(
        r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s+\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}\s+\d{2}:\d{2}:\d{2}(?:\s+[+-]\d{4}|\s+GMT|\s+UTC)?\b"
    )
    PATTERN_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
    PATTERN_TIME = re.compile(r"\b\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?\b")

    PATTERN_PROGRESS_BAR_1 = re.compile(
        r"(?:\d+(?:\.\d+)?\s*(?:[kMG]B)?/(?:\d+(?:\.\d+)?\s*[kMG]B)?\s*)?\[[=\->#\s]{3,}\]\s*\d+(?:\.\d+)?%(?:\s+[\d\.]+\s*[kMG]B/s)?(?:\s+eta\s+[\d:]+)?",
        re.IGNORECASE,
    )
    PATTERN_PROGRESS_BAR_2 = re.compile(r"\d+%\s*\|[█▉▊▋▌▍▎▏=\-#\s]{5,}\|\s*\S*")

    PATTERN_UUID = re.compile(
        r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
    )
    PATTERN_RUN_ID = re.compile(
        r"\b(?:run|session|task|exec|proc|job)[-_][0-9a-fA-F]{8,}\b",
        re.IGNORECASE,
    )

    def __init__(
        self,
        max_lines: int = 40,
        max_chars: int = 2000,
        head_lines: int = 15,
        tail_lines: int = 10,
        strip_volatile_artifacts: bool = True,
        max_scratch_entries: int = 100,
    ) -> None:
        if max_scratch_entries <= 0:
            raise ValueError("max_scratch_entries must be a positive integer > 0.")
        self.max_lines = max_lines
        self.max_chars = max_chars
        self.head_lines = head_lines
        self.tail_lines = tail_lines
        self.strip_volatile_artifacts = strip_volatile_artifacts
        self.max_scratch_entries = max_scratch_entries
        self._virtual_scratch: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()
        self._counter: int = 0

    def strip_volatile(self, text: str) -> str:
        """Strips volatile runtime artifacts from text to ensure prefix stability."""
        if not text:
            return ""
        cleaned = self.PATTERN_PROGRESS_BAR_1.sub("[PROGRESS_BAR]", text)
        cleaned = self.PATTERN_PROGRESS_BAR_2.sub("[PROGRESS_BAR]", cleaned)
        cleaned = self.PATTERN_ISO_TIMESTAMP.sub("[TIMESTAMP]", cleaned)
        cleaned = self.PATTERN_RFC_DATE.sub("[TIMESTAMP]", cleaned)
        cleaned = self.PATTERN_DATE.sub("[DATE]", cleaned)
        cleaned = self.PATTERN_TIME.sub("[TIME]", cleaned)
        cleaned = self.PATTERN_UUID.sub("[UUID]", cleaned)
        cleaned = self.PATTERN_RUN_ID.sub("[RUN_ID]", cleaned)
        return cleaned

    def compress_or_truncate(self, text: str) -> str:
        """Compresses verbose text into compact structured pointer if exceeding limits."""
        lines = text.splitlines()
        char_count = len(text)
        line_count = len(lines)

        if line_count <= self.max_lines and char_count <= self.max_chars:
            return text

        with self._lock:
            self._counter += 1
            ptr_id = f"ptr_{self._counter}"
            self._virtual_scratch[ptr_id] = text
            while len(self._virtual_scratch) > self.max_scratch_entries:
                self._virtual_scratch.popitem(last=False)

        summary_header = (
            f"[OUTPUT TRUNCATED: {line_count} lines, {char_count} characters. "
            f"Full output stored in virtual scratch at pointer '{ptr_id}']"
        )

        if line_count > self.max_lines:
            h, t = self.head_lines, self.tail_lines
            if h + t >= line_count:
                h = max(1, line_count // 2)
                t = max(0, line_count - h - 1)
            head = lines[:h]
            tail = lines[-t:] if t > 0 else []
            omitted = max(1, line_count - len(head) - len(tail))
            omitted_divider = f"--- [{omitted} lines omitted. Use pointer '{ptr_id}' or targeted slice to inspect] ---"
            result = "\n".join([summary_header] + head + [omitted_divider] + tail)
            if len(result) > self.max_chars:
                budget = max(0, self.max_chars - len(summary_header) - 24)
                if budget > 0:
                    body = result[len(summary_header) + 1 :]
                    result = (
                        f"{summary_header}\n{body[:budget]}\n[TRUNCATED TO MAX_CHARS]"
                    )
                else:
                    result = summary_header[: self.max_chars]
                return result[: self.max_chars]
            return result

        target_head = int(self.max_chars * 0.6)
        target_tail = int(self.max_chars * 0.2)
        if target_head + target_tail >= char_count:
            target_head = max(1, char_count // 2)
            target_tail = max(0, char_count - target_head - 1)
        head_str = text[:target_head]
        tail_str = text[-target_tail:] if target_tail > 0 else ""
        omitted_chars = max(1, char_count - len(head_str) - len(tail_str))
        omitted_divider = f"--- [{omitted_chars} characters omitted. Use pointer '{ptr_id}' to inspect] ---"
        return f"{summary_header}\n{head_str}\n{omitted_divider}\n{tail_str}"

    def sanitize(self, output: Any) -> str:
        """Full sanitization pipeline: converts to str, strips volatile artifacts, compresses."""
        if output is None:
            return ""
        if isinstance(output, (dict, list)):
            try:
                text = json.dumps(output, indent=2, ensure_ascii=False)
            except Exception:
                text = str(output)
        else:
            text = str(output)

        if self.strip_volatile_artifacts:
            text = self.strip_volatile(text)
        return self.compress_or_truncate(text)

    def get_stored_output(self, pointer: str) -> Optional[str]:
        """Retrieves raw stored output from virtual scratch by pointer (marks as recently used)."""
        with self._lock:
            if pointer in self._virtual_scratch:
                self._virtual_scratch.move_to_end(pointer)
                return self._virtual_scratch[pointer]
            return None

    def clear_scratch(self) -> None:
        """Clears the virtual scratch storage and resets the pointer counter."""
        with self._lock:
            self._virtual_scratch.clear()
            self._counter = 0


class ThinkingBudgetRouter:
    """Dynamic differential thinking budget router."""

    PROBE_PREFIXES = (
        "read",
        "list",
        "get",
        "find",
        "search",
        "check",
        "inspect",
        "probe",
        "query",
        "view",
        "cat",
        "fetch",
        "scan",
    )
    ACTION_PREFIXES = (
        "write",
        "edit",
        "update",
        "modify",
        "delete",
        "remove",
        "run",
        "exec",
        "apply",
        "create",
        "patch",
        "dispatch",
        "send",
        "fix",
        "refactor",
        "replace",
        "repair",
    )

    def __init__(
        self,
        probe_budget: int = 0,
        action_budget: int = 1024,
        default_budget: int = 0,
        probe_model: Optional[str] = None,
        action_model: Optional[str] = None,
    ) -> None:
        self.probe_budget = probe_budget
        self.action_budget = action_budget
        self.default_budget = default_budget
        self.probe_model = probe_model
        self.action_model = action_model
        self.history_tiers: List[ToolTier] = []

    def route_budget(
        self,
        target: Union[ToolTier, Tool, ToolMetadata, str, None] = None,
        is_repair: bool = False,
    ) -> int:
        """Determines appropriate thinking budget for upcoming step."""
        if is_repair:
            return self.probe_budget

        if isinstance(target, ToolTier):
            return self.probe_budget if target == ToolTier.PROBE else self.action_budget

        if isinstance(target, (Tool, ToolMetadata)):
            return (
                self.probe_budget
                if target.tier == ToolTier.PROBE
                else self.action_budget
            )

        if isinstance(target, str):
            t_upper = target.strip().upper()
            if t_upper in ("PROBE", "READ", "QUERY"):
                return self.probe_budget
            if t_upper in ("ACTION", "WRITE", "EXEC"):
                return self.action_budget

            t_lower = target.strip().lower()
            if any(t_lower.startswith(p) for p in self.PROBE_PREFIXES):
                return self.probe_budget
            if any(t_lower.startswith(a) for a in self.ACTION_PREFIXES):
                return self.action_budget

            words = set(re.findall(r"\b\w+\b", t_lower))
            if any(a in words for a in self.ACTION_PREFIXES):
                return self.action_budget
            if any(p in words for p in self.PROBE_PREFIXES):
                return self.probe_budget

        if target is None and self.history_tiers:
            last_tier = self.history_tiers[-1]
            return (
                self.probe_budget if last_tier == ToolTier.PROBE else self.action_budget
            )

        return self.default_budget

    def route_model(
        self,
        target: Union[ToolTier, Tool, ToolMetadata, str, None] = None,
        default_model: str = "gemini-4-hydrogen",
    ) -> str:
        """Selects optimal model tier (e.g. lightweight model for PROBE steps)."""
        budget = self.route_budget(target)
        if budget == self.probe_budget and self.probe_model:
            return self.probe_model
        if budget == self.action_budget and self.action_model:
            return self.action_model
        return default_model

    def record_step(self, tier: ToolTier) -> None:
        """Records executed tool tier into history."""
        self.history_tiers.append(tier)

    def reset(self) -> None:
        """Resets tier history."""
        self.history_tiers.clear()
