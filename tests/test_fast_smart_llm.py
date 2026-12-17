import pytest
import json
from pydantic import BaseModel, Field

from fast_smart_llm.models import PromptStructure
from fast_smart_llm.validator import ZeroTokenValidator
from fast_smart_llm.client import FastSmartClient, MockTransport


class LessonSummary(BaseModel):
    lesson_id: str
    topic: str
    score: int = Field(ge=0, le=100)
    key_takeaways: list[str]


def test_prompt_structure_prefix_invariance():
    """Verify that static prefix is preserved and separated from dynamic payload."""
    prompt = PromptStructure(
        system_prefix="You are an expert pedagogical auditor.",
        schema_model=LessonSummary,
        user_payload="Analyze student #42 performance in lesson 3.",
    )

    # Static part must contain system prefix and schema definition
    static_prefix = prompt.get_frozen_prefix()
    assert "You are an expert pedagogical auditor." in static_prefix
    assert "lesson_id" in static_prefix
    assert "key_takeaways" in static_prefix

    # Dynamic payload must be separated
    assert "Analyze student #42" not in static_prefix
    assert prompt.user_payload == "Analyze student #42 performance in lesson 3."


def test_zero_token_validator_valid():
    """Verify local CPU validation succeeds for valid JSON and markdown fenced JSON."""
    raw_markdown = """```json
    {
        "lesson_id": "L102",
        "topic": "English Grammar",
        "score": 95,
        "key_takeaways": ["Present Perfect", "Past Simple contrast"]
    }
    ```"""

    validator = ZeroTokenValidator(LessonSummary)
    is_valid, parsed_obj, error_msg = validator.validate(raw_markdown)

    assert is_valid is True
    assert error_msg is None
    assert parsed_obj.lesson_id == "L102"
    assert parsed_obj.score == 95
    assert len(parsed_obj.key_takeaways) == 2


def test_zero_token_validator_invalid_schema():
    """Verify local CPU validation catches schema violations with surgical error message."""
    raw_json = '{"lesson_id": "L102", "topic": "English Grammar", "score": 150, "key_takeaways": []}'

    validator = ZeroTokenValidator(LessonSummary)
    is_valid, parsed_obj, error_msg = validator.validate(raw_json)

    assert is_valid is False
    assert parsed_obj is None
    assert (
        "score" in error_msg.lower() or "less than or equal to 100" in error_msg.lower()
    )


@pytest.mark.asyncio
async def test_fast_smart_client_streaming_and_metrics():
    """Verify client streams tokens, tracks TTFT and TPS, and returns structured response."""
    mock_chunks = [
        '```json\n{"lesson_id": "L200", ',
        '"topic": "Vocabulary Retention", ',
        '"score": 88, ',
        '"key_takeaways": ["Spaced Repetition", "Active Recall"]}\n```',
    ]

    transport = MockTransport(responses=[mock_chunks])
    client = FastSmartClient(transport=transport)

    prompt = PromptStructure(
        system_prefix="Analyze lessons.",
        schema_model=LessonSummary,
        user_payload="Student 55 report",
    )

    response = await client.generate_structured(prompt)

    assert response.parsed is not None
    assert response.parsed.lesson_id == "L200"
    assert response.ttft_ms >= 0.0
    assert response.tokens_per_second >= 0.0
    assert response.repaired is False


@pytest.mark.asyncio
async def test_fast_smart_client_one_cycle_repair():
    """Verify client automatically recovers from bad output using 1-cycle surgical repair."""
    bad_chunk = [
        '{"lesson_id": "L200", "score": 999}'
    ]  # Missing topic, key_takeaways, score > 100
    good_chunk = [
        '{"lesson_id": "L200", "topic": "Repaired Topic", "score": 90, "key_takeaways": ["Fixed"]}'
    ]

    transport = MockTransport(responses=[bad_chunk, good_chunk])
    client = FastSmartClient(transport=transport, max_repair_cycles=1)

    prompt = PromptStructure(
        system_prefix="Analyze lessons.",
        schema_model=LessonSummary,
        user_payload="Student 55 report",
    )

    response = await client.generate_structured(prompt)

    assert response.parsed is not None
    assert response.parsed.topic == "Repaired Topic"
    assert response.repaired is True


def test_prompt_structure_schema_helpers():
    """Verify PromptStructure helper methods produce compliant schemas."""
    prompt = PromptStructure(
        system_prefix="Pedagogy auditor",
        schema_model=LessonSummary,
        user_payload="Analyze student",
        thinking_budget=0,
    )

    gemini_schema = prompt.to_gemini_schema()
    assert gemini_schema is not None
    assert "$defs" not in gemini_schema
    assert "properties" in gemini_schema
    assert "lesson_id" in gemini_schema["properties"]

    openai_schema = prompt.to_openai_schema()
    assert openai_schema is not None
    assert openai_schema["additionalProperties"] is False
    assert set(openai_schema["required"]) == set(openai_schema["properties"].keys())


@pytest.mark.asyncio
async def test_thinking_budget_and_thought_filtering():
    """Verify thinking budget, thought filtering, and ITL / cache telemetry."""
    # Chunk with thought and clean content
    mock_chunks = [
        "[THOUGHT] Analyzing student performance step by step...",
        '{"lesson_id": "L300", ',
        '"topic": "Geometry", ',
        '"score": 92, ',
        '"key_takeaways": ["Pythagorean theorem"]}',
    ]

    transport = MockTransport(
        responses=[mock_chunks],
        cached_tokens=128,
    )
    client = FastSmartClient(transport=transport)

    prompt = PromptStructure(
        system_prefix="Analyze lessons.",
        schema_model=LessonSummary,
        user_payload="Student 77 report",
        thinking_budget=1024,
    )

    response = await client.generate_structured(prompt)

    # Response content must be clean JSON without [THOUGHT]
    assert "[THOUGHT]" not in response.content
    assert response.parsed is not None
    assert response.parsed.lesson_id == "L300"

    # Telemetry assertions
    assert response.thinking_tokens > 0
    assert response.prompt_cached_tokens == 128
    assert response.cached_tokens == 128
    assert response.cache_hit is True
    assert response.inter_token_latency_ms is not None
    assert response.inter_token_latency_ms >= 0.0

    # Call history check
    assert len(transport.call_history) == 1
    call = transport.call_history[0]
    assert call["thinking_budget"] == 1024
    assert call["response_schema"] is not None


def test_gemini_transport_thinking_guard():
    """Verify GeminiSSETransport correctly identifies models supporting thinkingConfig."""
    from fast_smart_llm.client import GeminiSSETransport

    # Supported models
    assert GeminiSSETransport.is_thinking_supported("gemini-2.0-flash") is True
    assert GeminiSSETransport.is_thinking_supported("gemini-2.5-flash") is True
    assert (
        GeminiSSETransport.is_thinking_supported("gemini-3.1-flash-lite-preview")
        is True
    )
    assert GeminiSSETransport.is_thinking_supported("gemini-flash-lite-latest") is True
    assert (
        GeminiSSETransport.is_thinking_supported("gemini-experimental-thinking") is True
    )

    # Unsupported legacy models
    assert GeminiSSETransport.is_thinking_supported("gemini-1.5-flash") is False
    assert GeminiSSETransport.is_thinking_supported("gemini-1.5-pro") is False
    assert GeminiSSETransport.is_thinking_supported("gemini-1.0-pro") is False


def test_gemini_sse_line_parsing_filters_thoughts():
    """Verify _parse_gemini_sse_line filters thought: true parts and tracks tokens."""
    from fast_smart_llm.client import GeminiSSETransport

    transport = GeminiSSETransport(api_key="mock_key")
    raw_sse_line = (
        b'data: {"candidates": [{"content": {"parts": ['
        b'{"text": "Reasoning step 1...", "thought": true}, '
        b'{"text": "{\\"status\\": \\"success\\"}"}'
        b']}}], "usageMetadata": {"cachedContentTokenCount": 50, "totalTokenCount": 100}}\n'
    )

    texts = transport._parse_gemini_sse_line(raw_sse_line)
    # Only non-thought part should be yielded
    assert texts == ['{"status": "success"}']
    assert transport.last_thinking_tokens > 0
    assert transport.last_cached_tokens == 50
    assert transport.last_total_tokens == 100


@pytest.mark.asyncio
async def test_prefix_guard_integration_in_client():
    """Verify FastSmartClient respects strict_prefix_check from PromptStructure."""
    from fast_smart_llm.prefix_guard import PrefixCacheViolationError

    transport = MockTransport(responses=[['{"status": "ok"}']])
    client = FastSmartClient(transport=transport)

    bad_prompt = PromptStructure(
        system_prefix="System initialized at 2026-11-22T14:32:10Z.",
        user_payload="ping",
        strict_prefix_check=True,
    )

    with pytest.raises(PrefixCacheViolationError):
        await client.generate_structured(bad_prompt)


@pytest.mark.asyncio
async def test_generate_text_strict_prefix_opt_in():
    """generate_text only raises on volatile prefixes when explicitly opted in."""
    from fast_smart_llm.prefix_guard import PrefixCacheViolationError

    client = FastSmartClient(transport=MockTransport(responses=[["ok"]]))

    with pytest.raises(PrefixCacheViolationError):
        await client.generate_text(
            "ping",
            system_prefix="System initialized at 2026-11-22T14:32:10Z.",
            strict_prefix_check=True,
        )

    # Default (non-strict) must stay backward compatible: warn, do not raise.
    res = await client.generate_text(
        "ping",
        system_prefix="System initialized at 2026-11-22T14:32:10Z.",
    )
    assert res.content == "ok"


def test_openai_sse_line_parsing():
    """Verify OpenAISSETransport._parse_openai_sse_line handles reasoning filtering and usage tracking."""
    from fast_smart_llm.client import OpenAISSETransport

    transport = OpenAISSETransport(api_key="mock_openai_key")

    # 1. Reasoning chunk
    reasoning_line = b'data: {"choices": [{"delta": {"reasoning_content": "Deep reasoning step..."}}]}\n'
    res1 = transport._parse_openai_sse_line(reasoning_line)
    assert res1 == []
    assert transport.last_thinking_tokens > 0

    # 2. Content chunk with usage details
    content_line = (
        b'data: {"choices": [{"delta": {"content": "Hello world"}}], '
        b'"usage": {"total_tokens": 42, "prompt_tokens_details": {"cached_tokens": 16}}}\n'
    )
    res2 = transport._parse_openai_sse_line(content_line)
    assert res2 == ["Hello world"]
    assert transport.last_total_tokens == 42
    assert transport.last_cached_tokens == 16

    # 3. [DONE] marker
    done_line = b"data: [DONE]\n"
    assert transport._parse_openai_sse_line(done_line) == []

    # 4. Line with no space after data:
    nospace_line = b'data:{"choices": [{"delta": {"content": " compact"}}]}\n'
    assert transport._parse_openai_sse_line(nospace_line) == [" compact"]


@pytest.mark.asyncio
async def test_empty_chunks_do_not_distort_ttft():
    """Verify empty chunks yielded by transport are skipped without polluting token counts."""
    # Transport yields empty chunk first, then real content
    transport = MockTransport(
        responses=[
            [
                "",
                '{"lesson_id": "L999", "topic": "T", "score": 100, "key_takeaways": []}',
            ]
        ]
    )
    client = FastSmartClient(transport=transport)

    prompt = PromptStructure(
        system_prefix="Analyze",
        schema_model=LessonSummary,
        user_payload="test",
    )
    resp = await client.generate_structured(prompt)
    assert resp.parsed is not None
    assert resp.parsed.lesson_id == "L999"
    # Token count should not have been incremented by the empty chunk
    assert resp.total_tokens > 0


def test_openai_sse_incremental_tool_calls_null_details_and_invalid_utf8():
    from fast_smart_llm.client import OpenAISSETransport

    transport = OpenAISSETransport(api_key="mock_key")

    # 1. Invalid UTF-8 bytes do not crash
    bad_utf8 = b'data: {"choices": [{"delta": {"content": "ok \xff\xfe"}}]}\n'
    res_utf8 = transport._parse_openai_sse_line(bad_utf8)
    assert len(res_utf8) == 1
    assert "ok" in res_utf8[0]

    # 2. prompt_tokens_details: null does not raise AttributeError
    null_usage = b'data: {"choices": [], "usage": {"total_tokens": 77, "prompt_tokens_details": null}}\n'
    assert transport._parse_openai_sse_line(null_usage) == []
    assert transport.last_total_tokens == 77
    assert transport.last_cached_tokens == 0

    # 3. Incremental tool_calls across multiple SSE chunks (without name in subsequent chunks)
    c1 = b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\\"path\\": "}}]}}]}\n'
    c2 = b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\\"app.py\\"}"}}]}}]}\n'
    c3 = b'data: {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}\n'
    assert transport._parse_openai_sse_line(c1) == []
    assert transport._parse_openai_sse_line(c2) == []
    flushed = transport._parse_openai_sse_line(c3)
    assert len(flushed) == 1
    assert json.loads(flushed[0]) == {"tool": "read_file", "args": {"path": "app.py"}}

    # 4. Interleaved parallel tool_calls flushed on [DONE]
    p1 = b'data: {"choices": [{"delta": {"tool_calls": [{"index": 1, "function": {"name": "b_tool", "arguments": "{}"}}, {"index": 0, "function": {"name": "a_tool", "arguments": "{\\"x\\": "}}]}}]}\n'
    p2 = b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}}]}\n'
    assert transport._parse_openai_sse_line(p1) == []
    assert transport._parse_openai_sse_line(p2) == []
    done_flushed = transport._parse_openai_sse_line(b"data: [DONE]\n")
    assert [json.loads(item) for item in done_flushed] == [
        {"tool": "a_tool", "args": {"x": 1}},
        {"tool": "b_tool", "args": {}},
    ]


@pytest.mark.asyncio
async def test_client_cache_key_includes_system_prefix_and_thinking_budget():
    from fast_smart_llm.cache import ResponseCache

    cache = ResponseCache(db_path=":memory:")
    transport = MockTransport(
        responses=[
            ['{"lesson_id": "L1", "topic": "A", "score": 80, "key_takeaways": []}'],
            ['{"lesson_id": "L2", "topic": "B", "score": 90, "key_takeaways": []}'],
            ['{"lesson_id": "L3", "topic": "C", "score": 95, "key_takeaways": []}'],
            ["Answer for prefix 1"],
            ["Answer for prefix 2"],
            ["Answer for thinking 1024"],
        ]
    )
    client = FastSmartClient(transport=transport, cache=cache)

    p1 = PromptStructure(
        system_prefix="System Alpha.",
        schema_model=LessonSummary,
        user_payload="Analyze",
        thinking_budget=0,
    )
    p2 = PromptStructure(
        system_prefix="System Beta.",
        schema_model=LessonSummary,
        user_payload="Analyze",
        thinking_budget=0,
    )
    p3 = PromptStructure(
        system_prefix="System Alpha.",
        schema_model=LessonSummary,
        user_payload="Analyze",
        thinking_budget=1024,
    )

    r1 = await client.generate_structured(p1)
    r2 = await client.generate_structured(p2)
    r3 = await client.generate_structured(p3)
    assert r1.parsed.lesson_id == "L1"
    assert r2.parsed.lesson_id == "L2"
    assert r3.parsed.lesson_id == "L3"

    t1 = await client.generate_text(
        "Same user prompt", system_prefix="Sys 1", thinking_budget=0
    )
    t2 = await client.generate_text(
        "Same user prompt", system_prefix="Sys 2", thinking_budget=0
    )
    t3 = await client.generate_text(
        "Same user prompt", system_prefix="Sys 1", thinking_budget=1024
    )
    assert t1.content == "Answer for prefix 1"
    assert t2.content == "Answer for prefix 2"
    assert t3.content == "Answer for thinking 1024"
    cache.close()


@pytest.mark.asyncio
async def test_client_cache_hit_false_when_cached_tokens_zero():
    transport = MockTransport(
        responses=[
            ['{"lesson_id": "L1", "topic": "T", "score": 99, "key_takeaways": []}'],
            ["Plain fast answer"],
        ],
        cached_tokens=0,
    )
    client = FastSmartClient(transport=transport)

    r_struct = await client.generate_structured(
        PromptStructure(
            system_prefix="Sys", schema_model=LessonSummary, user_payload="Hi"
        )
    )
    assert r_struct.ttft_ms < 600.0
    assert r_struct.cached_tokens == 0
    assert r_struct.cache_hit is False

    r_text = await client.generate_text("Hi", system_prefix="Sys")
    assert r_text.ttft_ms < 600.0
    assert r_text.cached_tokens == 0
    assert r_text.cache_hit is False
