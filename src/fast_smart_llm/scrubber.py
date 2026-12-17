"""Secret Scrubber, Logging Filter, and CJK Leak Sanitizer.
Masks credentials, API keys, private keys, and sanitizes unintended CJK leaks.
"""
from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

REDACTION_MARKER = "[REDACTED_SECRET]"

# Strict regex patterns for credentials and high-risk secrets
PATTERNS = [
    # Private keys (PEM format)
    (
        re.compile(
            r"-----BEGIN\s+([A-Z\s]+)?PRIVATE\s+KEY-----[\s\S]*?-----END\s+([A-Z\s]+)?PRIVATE\s+KEY-----"
        ),
        REDACTION_MARKER,
    ),
    # Cogito Decart API keys
    (re.compile(r"cog-live-[A-Za-z0-9_-]{20,}"), REDACTION_MARKER),
    # Google AI / Gemini API keys
    (re.compile(r"\b(AIzaSy[A-Za-z0-9_-]{30,})\b"), REDACTION_MARKER),
    # OpenAI, Anthropic, generic sk- keys
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{20,})\b"), REDACTION_MARKER),
    # Cerebras keys
    (re.compile(r"\b(csk-[A-Za-z0-9_-]{20,})\b"), REDACTION_MARKER),
    # Groq keys
    (re.compile(r"\b(gsk_[A-Za-z0-9_-]{20,})\b"), REDACTION_MARKER),
    # Cloudflare tokens (cfat_ / cfut_)
    (re.compile(r"\b(cf[au]t_[A-Za-z0-9_-]{20,})\b"), REDACTION_MARKER),
    # Telegram Bot tokens (standalone or in https://api.telegram.org/bot<TOKEN>/...)
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?:bot)?(\d{6,15}:[A-Za-z0-9_-]{30,})(?![A-Za-z0-9_-])"
        ),
        REDACTION_MARKER,
    ),
    # Poolside keys
    (re.compile(r"\b(sky_[A-Za-z0-9_\.-]{20,})\b"), REDACTION_MARKER),
    # GitHub personal access tokens
    (re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{30,})\b"), REDACTION_MARKER),
    # Bearer JWT / authorization tokens
    (
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9_\-\.]{20,}\b"),
        f"Bearer {REDACTION_MARKER}",
    ),
    # Generic password / secret assignments in JSON, YAML, code
    (
        re.compile(
            r"""(?i)(["']?(?:password|secret_key|api_key|access_token|private_key)["']?\s*[:=]\s*)(["'])(?:\\.|(?!\2)[^\\\r\n]){8,}\2"""
        ),
        rf"\g<1>\g<2>{REDACTION_MARKER}\g<2>",
    ),
]

CJK_REGEX = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")

CJK_LEAK_MAP = {
    "害虫": "шкідників",
    "害蟲": "шкідників",
}


def scrub_secrets(text: str) -> str:
    """Replaces sensitive credentials with [REDACTED_SECRET]."""
    if not text or not isinstance(text, str):
        return text

    scrubbed = text
    for pattern, replacement in PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)

    return scrubbed


_EXC_FORMATTER = logging.Formatter()


class ScrubberLoggingFilter(logging.Filter):
    """Logging filter that scrubs sensitive credentials from all log records and tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = scrub_secrets(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: (scrub_secrets(v) if isinstance(v, str) else v)
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    (scrub_secrets(arg) if isinstance(arg, str) else arg)
                    for arg in record.args
                )
        if isinstance(record.exc_info, tuple) and record.exc_info[0] is not None:
            if not record.exc_text:
                record.exc_text = _EXC_FORMATTER.formatException(record.exc_info)
            record.exc_info = None
        if record.exc_text:
            record.exc_text = scrub_secrets(record.exc_text)
        if record.stack_info:
            record.stack_info = scrub_secrets(record.stack_info)
        return True


def contains_cjk(data: Any) -> bool:
    """Recursively checks if any string within data contains Chinese/CJK characters."""
    if isinstance(data, str):
        return bool(CJK_REGEX.search(data))
    if isinstance(data, dict):
        return any(contains_cjk(v) for v in data.values())
    if isinstance(data, (list, tuple, set)):
        return any(contains_cjk(item) for item in data)
    return False


def sanitize_cjk_leaks(text: str) -> str:
    """Replaces known CJK leaks and strips any stray CJK characters."""
    if not text or not isinstance(text, str):
        return text if text is not None else ""
    result = text
    for k, v in CJK_LEAK_MAP.items():
        result = result.replace(k, v)
    return CJK_REGEX.sub("", result)


class StreamingTagScrubber:
    """Real-time streaming scrubber suppressing thinking tags and leaks.

    Filters:
    - <thought>...</thought> (Gemini thinking chunks)
    - <think>...</think> (DeepSeek-R1 / Qwen thinking chunks)
    - [THOUGHT]...[/THOUGHT]
    - Stray CJK characters if sanitize_cjk=True.
    """

    TAG_PAIRS = [
        ("<thought>", "</thought>"),
        ("<think>", "</think>"),
        ("[thought]", "[/thought]"),
        ("[THOUGHT]", "[/THOUGHT]"),
    ]

    def __init__(self, sanitize_cjk: bool = False) -> None:
        self.sanitize_cjk = sanitize_cjk
        self._buffer: str = ""
        self._in_tag: bool = False
        self._current_closing_tag: str = ""

    def feed(self, chunk: str) -> str:
        """Processes an incoming text chunk and yields clean text."""
        if not chunk:
            return ""

        self._buffer += chunk
        output: list[str] = []

        while self._buffer:
            if not self._in_tag:
                earliest_pos = -1
                matched_pair = None

                for open_tag, close_tag in self.TAG_PAIRS:
                    pos = self._buffer.lower().find(open_tag.lower())
                    if pos != -1 and (earliest_pos == -1 or pos < earliest_pos):
                        earliest_pos = pos
                        matched_pair = (open_tag, close_tag)

                if earliest_pos != -1 and matched_pair:
                    clean_pre = self._buffer[:earliest_pos]
                    if clean_pre:
                        output.append(clean_pre)
                    self._buffer = self._buffer[earliest_pos + len(matched_pair[0]) :]
                    self._in_tag = True
                    self._current_closing_tag = matched_pair[1]
                else:
                    max_partial = 0
                    buf_lower = self._buffer.lower()
                    for open_tag, _ in self.TAG_PAIRS:
                        open_lower = open_tag.lower()
                        for k in range(len(open_tag) - 1, 0, -1):
                            if buf_lower.endswith(open_lower[:k]):
                                if k > max_partial:
                                    max_partial = k
                                break

                    if max_partial > 0:
                        if max_partial < len(self._buffer):
                            output.append(self._buffer[:-max_partial])
                            self._buffer = self._buffer[-max_partial:]
                        break
                    else:
                        output.append(self._buffer)
                        self._buffer = ""
            else:
                close_pos = self._buffer.lower().find(self._current_closing_tag.lower())
                if close_pos != -1:
                    self._buffer = self._buffer[
                        close_pos + len(self._current_closing_tag) :
                    ]
                    self._in_tag = False
                    self._current_closing_tag = ""
                else:
                    # Preserve trailing suffix that could be a split closing tag
                    close_lower = self._current_closing_tag.lower()
                    buf_lower = self._buffer.lower()
                    kept_suffix = ""
                    for k in range(len(self._current_closing_tag) - 1, 0, -1):
                        if buf_lower.endswith(close_lower[:k]):
                            kept_suffix = self._buffer[-k:]
                            break
                    self._buffer = kept_suffix
                    break

        clean_text = "".join(output)
        if self.sanitize_cjk and clean_text:
            clean_text = sanitize_cjk_leaks(clean_text)

        return clean_text

    def flush(self) -> str:
        """Flushes any remaining text in the buffer."""
        if self._in_tag:
            self._buffer = ""
            self._in_tag = False
            self._current_closing_tag = ""
            return ""

        remaining = self._buffer
        self._buffer = ""
        if self.sanitize_cjk and remaining:
            remaining = sanitize_cjk_leaks(remaining)
        return remaining
