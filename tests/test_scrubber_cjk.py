"""Tests for secret scrubber, logging filter, and CJK leak sanitization.
"""
import logging
from fast_smart_llm.scrubber import (
    scrub_secrets,
    ScrubberLoggingFilter,
    contains_cjk,
    sanitize_cjk_leaks,
    StreamingTagScrubber,
    REDACTION_MARKER,
)


def test_scrub_api_keys():
    # OpenAI sk-
    raw = (
        "My OpenAI key is "
        + "sk-"
        + "1234567890abcdef1234567890 and it should be masked."
    )
    res = scrub_secrets(raw)
    assert "sk-" not in res
    assert REDACTION_MARKER in res

    # Cerebras csk-
    raw = "csk-" + "abcdef1234567890abcdef1234567890 is Cerebras."
    assert REDACTION_MARKER in scrub_secrets(raw)

    # Groq gsk_
    raw = "gsk_" + "1234567890abcdef1234567890abcdef is Groq."
    assert REDACTION_MARKER in scrub_secrets(raw)

    # Cloudflare cfut_
    raw = "cfut_" + "1234567890abcdef1234567890abcdef is Cloudflare."
    assert REDACTION_MARKER in scrub_secrets(raw)

    # GitHub ghp_
    raw = "ghp_" + "1234567890abcdef1234567890abcdef1234 is GitHub PAT."
    assert REDACTION_MARKER in scrub_secrets(raw)

    # Bearer tokens
    raw = "Authorization: " + "Bearer " + "TEST_BEARER_TOKEN_1234567890"
    assert f"Bearer {REDACTION_MARKER}" in scrub_secrets(raw)

    # Password / API key assignments
    raw = '{"api_key": "super_secret_secret_val", "password": "super_secret_password"}'
    res = scrub_secrets(raw)
    assert "super_secret_secret_val" not in res
    assert "super_secret_password" not in res
    assert REDACTION_MARKER in res


def test_scrub_pem_private_keys():
    pem = (
        "-----BEGIN RSA " + "PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEA0Y1+r...fakecontent...\n"
        "-----END RSA " + "PRIVATE KEY-----"
    )
    res = scrub_secrets(f"Configuration with key:\n{pem}")
    assert "BEGIN RSA PRIVATE KEY" not in res
    assert REDACTION_MARKER in res


def test_scrubber_logging_filter():
    logger = logging.getLogger("test_scrubber_logger")
    logger.setLevel(logging.INFO)
    filt = ScrubberLoggingFilter()

    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="Connecting using " + "sk-" + "abcdef1234567890abcdef1234",
        args=(),
        exc_info=None,
    )
    filt.filter(record)
    assert "sk-" not in record.msg
    assert REDACTION_MARKER in record.msg


def test_contains_cjk():
    assert contains_cjk("Текст українською мовою") is False
    assert contains_cjk("English text here") is False
    assert contains_cjk("Чи є тут 害虫?") is True
    assert contains_cjk({"key": "val", "nested": ["привіт", "測試"]}) is True
    assert contains_cjk([1, 2, "normal", {"a": "你好"}]) is True
    assert contains_cjk({"a": 123, "b": None}) is False


def test_sanitize_cjk_leaks():
    # Known leak replacement
    text_with_leak = "Боротьба проти 害虫 у саду."
    sanitized = sanitize_cjk_leaks(text_with_leak)
    assert "害虫" not in sanitized
    assert "шкідників" in sanitized
    assert sanitized == "Боротьба проти шкідників у саду."

    # Stray CJK stripping
    stray_cjk = "Привіт, світе! 你好! Це тест."
    sanitized = sanitize_cjk_leaks(stray_cjk)
    assert "你好" not in sanitized
    assert "Привіт, світе! ! Це тест." in sanitized

    # Empty / none safe
    assert sanitize_cjk_leaks("") == ""
    assert sanitize_cjk_leaks(None) == ""


def test_scrub_gemini_api_key():
    gemini_key = "AIza" + "SyD1234567890abcdef1234567890abcdef1"
    raw = f"Connecting to Gemini API using key {gemini_key} on endpoint"
    res = scrub_secrets(raw)
    assert gemini_key not in res
    assert REDACTION_MARKER in res


def test_streaming_tag_scrubber_filters_thoughts_and_cjk():
    scrubber = StreamingTagScrubber(sanitize_cjk=True)
    chunks = [
        "Normal text before <thought>internal thinking",
        " more internal reasoning</thought> and text after.",
        " Another [THOUGHT]hidden[/THOUGHT] and stray 你好 CJK.",
    ]
    outputs = [scrubber.feed(c) for c in chunks]
    flushed = scrubber.flush()

    full_output = "".join(outputs) + flushed
    assert "internal thinking" not in full_output
    assert "hidden" not in full_output
    assert "你好" not in full_output
    assert "Normal text before  and text after. Another  and stray  CJK." in full_output


def test_streaming_tag_scrubber_split_closing_tag_across_chunks():
    scrubber = StreamingTagScrubber(sanitize_cjk=True)
    chunks = [
        "Start <thought>secret",
        " thought</tho",
        "ught> Middle <think>r1</thi",
        "nk> End [THOUGHT]box[/THO",
        "UGHT] Done!",
    ]
    out = "".join(scrubber.feed(c) for c in chunks) + scrubber.flush()
    assert out == "Start  Middle  End  Done!"


def test_scrub_secrets_preserves_adjacent_json_fields():
    raw = '{"api_key": "super_secret_secret_val", "public_user": "alice", "role": "admin"}'
    res = scrub_secrets(raw)
    assert "super_secret_secret_val" not in res
    assert '"public_user": "alice"' in res
    assert '"role": "admin"' in res
    assert (
        res
        == f'{{"api_key": "{REDACTION_MARKER}", "public_user": "alice", "role": "admin"}}'
    )

    # Short secret should not spill across quotes into subsequent fields
    raw_short = '{"api_key": "short", "public_field": "hello_world_123"}'
    res_short = scrub_secrets(raw_short)
    assert '"public_field": "hello_world_123"' in res_short


def test_scrubber_logging_filter_scrubs_exc_info_and_stack_info():
    import io

    logger = logging.getLogger("test_scrubber_exc_logger")
    logger.setLevel(logging.ERROR)
    logger.propagate = False
    logger.handlers.clear()

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))
    handler.addFilter(ScrubberLoggingFilter())
    logger.addHandler(handler)

    try:
        try:
            raise RuntimeError(
                "Upstream failed with " + "sk-" + "1234567890abcdef1234567890"
            )
        except RuntimeError:
            logger.error("Call failed", exc_info=True, stack_info=True)
    finally:
        logger.removeHandler(handler)

    output = stream.getvalue()
    assert ("sk-" + "1234567890abcdef1234567890") not in output
    assert REDACTION_MARKER in output
