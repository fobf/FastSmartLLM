"""Adversarial Red-Green TDD tests for SAP-lite & validation_context."""
import time
import pytest
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from fast_smart_llm.models import PromptStructure
from fast_smart_llm.validator import SchemaValidationResult, ZeroTokenValidator
from fast_smart_llm.client import FastSmartClient, MockTransport


class ItemContract(BaseModel):
    item_id: str
    note: str = ""
    tags: list[str] = Field(default_factory=list)

    @field_validator("item_id")
    @classmethod
    def check_allowed_id(cls, v: str, info: ValidationInfo) -> str:
        ctx = info.context or {}
        allowed = ctx.get("allowed_ids")
        if allowed is not None and v not in allowed:
            raise ValueError(f"item_id '{v}' is not in allowed set")
        return v


def test_fast_path_clean_json_sets_repaired_locally_false():
    validator = ZeroTokenValidator(ItemContract)
    raw = '{"item_id": "A1", "note": "clean", "tags": ["x"]}'
    res = validator.validate_with_meta(raw)
    assert isinstance(res, SchemaValidationResult)
    assert res.is_valid is True
    assert res.repaired_locally is False
    assert res.parsed.item_id == "A1"


def test_validate_legacy_3_tuple_preserved():
    validator = ZeroTokenValidator(ItemContract)
    is_valid, parsed, err = validator.validate('{"item_id": "A1"}')
    assert is_valid is True
    assert parsed.item_id == "A1"
    assert err is None


def test_sap_lite_handles_braces_and_backticks_inside_strings():
    validator = ZeroTokenValidator(ItemContract)
    raw = (
        "Here is the output:\n"
        '{"item_id": "A1", "note": "code: ```{not json}``` and } brace", "tags": ["a",],}\n'
        "Done!"
    )
    res = validator.validate_with_meta(raw)
    assert res.is_valid is True
    assert res.repaired_locally is True
    assert res.parsed.note == "code: ```{not json}``` and } brace"
    assert res.parsed.tags == ["a"]


def test_sap_lite_prefers_last_valid_json_over_preamble_draft():
    validator = ZeroTokenValidator(ItemContract)
    raw = (
        'Draft example: {"item_id": "DRAFT", "note": "ignore"}\n'
        "Final answer:\n"
        '{"item_id": "FINAL", "note": "use this", "tags": ["ok",]}'
    )
    res = validator.validate_with_meta(raw)
    assert res.is_valid is True
    assert res.repaired_locally is True
    assert res.parsed.item_id == "FINAL"


def test_sap_lite_handles_unescaped_newlines_and_top_level_array():
    validator = ZeroTokenValidator(ItemContract)
    raw = '[{"item_id": "A1", "note": "line1\nline2",},]'
    res = validator.validate_with_meta(raw)
    assert res.is_valid is True
    assert res.repaired_locally is True
    assert len(res.parsed) == 1
    assert res.parsed[0].note == "line1\nline2"


def test_sap_lite_linear_time_complexity_50kb():
    validator = ZeroTokenValidator(ItemContract)
    small_payload = (
        "noise " * 500 + '{"item_id": "A1", "note": "' + ("x" * 2000) + '",}'
    )
    large_payload = (
        "noise " * 5000 + '{"item_id": "A1", "note": "' + ("x" * 40000) + '",}'
    )

    t0 = time.perf_counter()
    res_small = validator.validate_with_meta(small_payload)
    dt_small = max(time.perf_counter() - t0, 1e-6)

    t1 = time.perf_counter()
    res_large = validator.validate_with_meta(large_payload)
    dt_large = time.perf_counter() - t1

    assert res_small.is_valid is True
    assert res_large.is_valid is True
    assert dt_large / dt_small < 25.0


@pytest.mark.asyncio
async def test_validation_context_rejects_on_cpu_and_repairs_without_context_dump():
    secret_allowed = ["VALID_1", "VALID_2"]
    transport = MockTransport(
        responses=[
            ['{"item_id": "BAD_ID", "note": "first"}'],
            ['{"item_id": "VALID_1", "note": "fixed"}'],
        ]
    )
    client = FastSmartClient(transport=transport, max_repair_cycles=1)
    prompt = PromptStructure(
        system_prefix="Extract item.",
        schema_model=ItemContract,
        user_payload="Item is VALID_1",
        validation_context={"allowed_ids": secret_allowed},
    )

    resp = await client.generate_structured(prompt)
    assert resp.parsed.item_id == "VALID_1"
    assert resp.repaired is True
    # Ensure validation_context secret list was NOT dumped into repair prompt
    assert len(transport.call_history) == 2
    repair_prompt_sent = transport.call_history[1]["user_prompt"]
    assert "VALID_2" not in repair_prompt_sent
