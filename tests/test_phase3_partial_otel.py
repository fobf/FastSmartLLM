"""TDD suite for Phase 3: stream_partial() & optional OTel GenAI adapter."""
from __future__ import annotations

from typing import Any, Literal
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from fast_smart_llm import (
    FastSmartClient,
    MockTransport,
    PromptStructure,
    SessionBudgetGuard,
    ModelPricing,
)
from fast_smart_llm.partial import (
    PartialChunk,
    close_partial_json,
    construct_partial_model,
)
from fast_smart_llm.telemetry.otel import create_otel_hooks


class Item(BaseModel):
    name: str
    qty: int


class OrderDraft(BaseModel):
    status: Literal["draft", "confirmed"]
    title: str = Field(min_length=3)
    items: list[Item] = Field(default_factory=list)
    allowed_code: str

    @field_validator("allowed_code")
    @classmethod
    def check_code(cls, v: str, info: ValidationInfo) -> str:
        ctx = info.context or {}
        allowed = ctx.get("allowed_codes")
        if allowed is not None and v not in allowed:
            raise ValueError(f"code {v!r} not in allowed_codes")
        return v


def test_close_partial_json_handles_split_keys_strings_and_preamble():
    # Preamble + fenced block + split string + nested array
    raw = 'Sure! Here is the JSON:\n```json\n{"status": "conf", "title": "Al\\u0410", "items": [{"name": "pen", "qty": 2}, {"name": "bo'
    closed = close_partial_json(raw)
    assert closed is not None
    import json

    data = json.loads(closed)
    assert data["status"] == "conf"
    assert data["title"] == "Al\u0410"
    assert data["items"][0] == {"name": "pen", "qty": 2}
    assert data["items"][1]["name"] == "bo"


def test_close_partial_json_drops_dangling_key_and_trailing_comma():
    raw = '{"status": "draft", "ti'
    closed = close_partial_json(raw)
    import json

    assert json.loads(closed) == {"status": "draft"}

    raw2 = '{"status": "draft", "title": "Abc", "qty": '
    closed2 = close_partial_json(raw2)
    assert json.loads(closed2) == {"status": "draft", "title": "Abc"}


def test_construct_partial_model_bypasses_strict_validators_on_interim():
    # Even though title has min_length=3 and status is Literal["draft", "confirmed"],
    # interim construction must succeed without crashing UI streaming.
    model = construct_partial_model(
        OrderDraft,
        {"status": "in_prog", "title": "A", "items": [{"name": "book"}]},
    )
    assert isinstance(model, OrderDraft)
    assert model.status == "in_prog"
    assert model.title == "A"
    assert len(model.items) == 1
    assert model.items[0].name == "book"


@pytest.mark.asyncio
async def test_stream_partial_emits_interim_and_validates_final_with_context():
    chunks = [
        'Sure:\n{"status": "conf',
        'irmed", "title": "Order 1", ',
        '"items": [{"name": "Pen", "qty": 3}], ',
        '"allowed_code": "OK-1"}',
    ]
    transport = MockTransport(responses=[chunks])
    client = FastSmartClient(transport=transport)

    prompt = PromptStructure(
        system_prefix="Extract order.",
        user_payload="Order 1 with 3 pens",
        schema_model=OrderDraft,
        validation_context={"allowed_codes": {"OK-1"}},
    )

    received: list[PartialChunk[OrderDraft]] = []
    async for ch in client.stream_partial(prompt, throttle_ms=0.0):
        received.append(ch)

    assert len(received) >= 2
    assert any(not c.is_final for c in received)
    final = received[-1]
    assert final.is_final is True
    assert final.error is None
    assert final.data is not None
    assert final.data.status == "confirmed"
    assert final.data.allowed_code == "OK-1"
    assert final.data.items[0].qty == 3


@pytest.mark.asyncio
async def test_stream_partial_final_validation_error_and_budget_rollback():
    # Invalid code according to validation_context -> final chunk reports error
    bad_chunks = [
        '{"status": "draft", "title": "Test", "items": [], "allowed_code": "BAD"}'
    ]
    transport = MockTransport(responses=[bad_chunks])
    guard = SessionBudgetGuard(
        max_budget_usd=1.0,
        pricing={"gemini-2.5-flash": ModelPricing(input_per_1m=1.0, output_per_1m=2.0)},
    )
    client = FastSmartClient(
        primary_model="gemini-2.5-flash", transport=transport, budget_guard=guard
    )
    prompt = PromptStructure(
        system_prefix="Extract.",
        user_payload="hello",
        schema_model=OrderDraft,
        validation_context={"allowed_codes": {"OK-1"}},
    )

    out = [c async for c in client.stream_partial(prompt, throttle_ms=0.0)]
    assert out[-1].is_final is True
    assert out[-1].data is None
    assert out[-1].error is not None
    assert guard.reserved_usd == 0.0
    assert guard.spent_usd > 0.0


@pytest.mark.asyncio
async def test_stream_partial_exception_rolls_back_budget_and_emits_error_hook():
    class FailingTransport(MockTransport):
        async def stream_chunks(self, **kwargs: Any):
            yield '{"status": "draft"'
            raise RuntimeError("network drop mid-stream")

    guard = SessionBudgetGuard(
        max_budget_usd=1.0,
        pricing={"gemini-2.5-flash": ModelPricing(input_per_1m=1.0, output_per_1m=2.0)},
    )
    errors: list[Exception] = []
    from fast_smart_llm import LifecycleHooks

    class ErrorRecorderHooks(LifecycleHooks):
        def on_error(self, ctx, state, err):
            errors.append(err)

    hooks = ErrorRecorderHooks()
    client = FastSmartClient(
        primary_model="gemini-2.5-flash",
        transport=FailingTransport(responses=[]),
        budget_guard=guard,
        hooks=hooks,
    )
    prompt = PromptStructure(
        system_prefix="Extract.", user_payload="hi", schema_model=OrderDraft
    )

    with pytest.raises(RuntimeError, match="network drop"):
        async for _ in client.stream_partial(prompt, throttle_ms=0.0):
            pass

    assert guard.reserved_usd == 0.0
    assert guard.spent_usd == 0.0
    assert len(errors) == 1


@pytest.mark.asyncio
async def test_otel_adapter_uses_seconds_namespace_and_privacy_flag():
    spans: list[MagicMock] = []

    class FakeTracer:
        def start_span(self, name: str, attributes: dict[str, Any] | None = None):
            sp = MagicMock()
            sp.name = name
            sp.attrs = dict(attributes or {})
            sp.set_attribute = lambda k, v: sp.attrs.__setitem__(k, v)
            sp.ended = False
            sp.end = lambda: setattr(sp, "ended", True)
            spans.append(sp)
            return sp

    tracer = FakeTracer()
    hooks = create_otel_hooks(tracer, capture_content=False)

    transport = MockTransport(
        responses=[
            [
                '{"status": "draft", "title": "Order A", "items": [], "allowed_code": "OK-1"}'
            ]
        ]
    )
    client = FastSmartClient(transport=transport, hooks=hooks)
    prompt = PromptStructure(
        system_prefix="Extract.",
        user_payload="secret user prompt",
        schema_model=OrderDraft,
        validation_context={"allowed_codes": {"OK-1"}},
    )

    resp = await client.generate_structured(prompt)
    assert resp.parsed is not None
    assert len(spans) == 1
    sp = spans[0]
    assert sp.ended is True
    # GenAI semconv uses seconds, not ms
    assert "gen_ai.server.time_to_first_token" in sp.attrs
    assert sp.attrs["gen_ai.server.time_to_first_token"] == pytest.approx(
        resp.ttft_ms / 1000.0
    )
    # Custom attributes under fast_smart_llm.* namespace
    assert "fast_smart_llm.cache_hit" in sp.attrs
    assert "fast_smart_llm.repaired_locally" in sp.attrs
    # Privacy: capture_content=False must not leak content
    assert "gen_ai.completion" not in sp.attrs
    assert "secret user prompt" not in str(sp.attrs)
