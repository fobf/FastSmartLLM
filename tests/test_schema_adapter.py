"""Tests for schema_adapter: inline_schema_defs, to_gemini_response_schema, and to_openai_strict_schema.
"""
from typing import List, Optional
from pydantic import BaseModel, Field

from fast_smart_llm.schema_adapter import (
    inline_schema_defs,
    to_gemini_response_schema,
    to_openai_strict_schema,
)


class Address(BaseModel):
    street: str
    city: str
    zip_code: Optional[str] = None


class Student(BaseModel):
    student_id: str
    name: str
    address: Address
    notes: Optional[str] = None


class Classroom(BaseModel):
    room_name: str
    capacity: int
    students: List[Student]
    head_student: Optional[Student] = None


def test_inline_schema_defs_nested():
    """Verify $defs and $ref are fully resolved and eliminated."""
    raw_schema = Classroom.model_json_schema()
    assert "$defs" in raw_schema

    inlined = inline_schema_defs(raw_schema)
    assert "$defs" not in inlined
    assert "definitions" not in inlined

    # Check students items have inlined Student schema, not $ref
    items = inlined["properties"]["students"]["items"]
    assert "$ref" not in items
    assert "properties" in items
    assert "student_id" in items["properties"]

    # Check address inside Student is also inlined
    addr_schema = items["properties"]["address"]
    assert "$ref" not in addr_schema
    assert "street" in addr_schema["properties"]


def test_inline_schema_defs_without_defs():
    """Verify inline_schema_defs works safely on flat schema without defs."""
    flat = {"type": "object", "properties": {"name": {"type": "string"}}}
    result = inline_schema_defs(flat)
    assert result == flat


def test_to_gemini_response_schema():
    """Verify Gemini response schema has inlined defs, stripped titles, and nullable handling."""
    gemini_schema = to_gemini_response_schema(Classroom)

    # Invariants for Gemini
    assert "$defs" not in gemini_schema
    assert "$ref" not in str(gemini_schema)
    assert "title" not in gemini_schema
    assert "additionalProperties" not in gemini_schema

    props = gemini_schema["properties"]
    assert "room_name" in props
    assert "students" in props

    # Check student properties
    student_props = props["students"]["items"]["properties"]
    assert "title" not in student_props["student_id"]
    assert "address" in student_props

    # Check optional fields have nullable: True and no anyOf
    assert "anyOf" not in student_props["notes"]
    assert student_props["notes"].get("nullable") is True

    # Check optional nested model head_student
    head = props["head_student"]
    assert "anyOf" not in head
    assert head.get("nullable") is True


def test_to_openai_strict_schema():
    """Verify OpenAI strict schema has additionalProperties: False, all in required, and nullables."""
    openai_schema = to_openai_strict_schema(Classroom)

    # Invariants for OpenAI Strict
    assert openai_schema["type"] == "object"
    assert openai_schema["additionalProperties"] is False
    assert "$defs" not in openai_schema

    # All root properties must be in required
    root_props = openai_schema["properties"]
    assert set(openai_schema["required"]) == set(root_props.keys())

    # Nested Student object check
    student_obj = root_props["students"]["items"]
    assert student_obj["type"] == "object"
    assert student_obj["additionalProperties"] is False
    student_props = student_obj["properties"]
    assert set(student_obj["required"]) == set(student_props.keys())

    # Optional field 'notes' in Student must be in required and nullable via anyOf
    assert "notes" in student_obj["required"]
    notes_schema = student_props["notes"]
    assert "anyOf" in notes_schema
    assert any(b.get("type") == "null" for b in notes_schema["anyOf"])

    # Optional nested model 'head_student' must be in required and nullable via anyOf
    assert "head_student" in openai_schema["required"]
    head_schema = root_props["head_student"]
    assert "anyOf" in head_schema
    assert any(b.get("type") == "null" for b in head_schema["anyOf"])

    # Nested Address object check
    addr_obj = student_props["address"]
    assert addr_obj["type"] == "object"
    assert addr_obj["additionalProperties"] is False
    assert set(addr_obj["required"]) == set(addr_obj["properties"].keys())


def test_inline_schema_defs_circular_reference():
    """Verify circular references are safely handled without infinite loop."""
    cyclic_schema = {
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "val": {"type": "integer"},
                    "next": {"$ref": "#/$defs/Node"},
                },
            }
        },
        "type": "object",
        "properties": {"head": {"$ref": "#/$defs/Node"}},
    }

    inlined = inline_schema_defs(cyclic_schema)
    assert "$defs" not in inlined
    assert inlined["properties"]["head"]["type"] == "object"
    # The next pointer in head is inlined, and circular ref breaks gracefully
    next_node = inlined["properties"]["head"]["properties"]["next"]
    assert "Recursive reference" in next_node.get("description", "")


def test_gemini_schema_multi_type_union():
    """Verify Gemini schema preserves multi-type anyOf branches without truncating to first type."""
    from typing import Union

    class MultiTypeModel(BaseModel):
        identifier: Union[int, str]
        optional_multi: Optional[Union[int, float]] = None

    schema = to_gemini_response_schema(MultiTypeModel)
    props = schema["properties"]

    # Multi-type Union should keep anyOf with all branches
    assert "anyOf" in props["identifier"]
    types = [b.get("type") for b in props["identifier"]["anyOf"]]
    assert "integer" in types
    assert "string" in types

    # Optional multi-type Union should keep anyOf and have nullable: True
    assert "anyOf" in props["optional_multi"]
    assert props["optional_multi"].get("nullable") is True


def test_openai_strict_schema_tuple_prefix_items():
    """Verify OpenAI strict schema enforces additionalProperties: False on prefixItems in tuples."""
    from typing import Tuple

    class ItemA(BaseModel):
        code: str

    class ItemB(BaseModel):
        count: int

    class Container(BaseModel):
        pair: Tuple[ItemA, ItemB]

    schema = to_openai_strict_schema(Container)
    prefix_items = schema["properties"]["pair"]["prefixItems"]
    assert len(prefix_items) == 2

    for item in prefix_items:
        assert item["type"] == "object"
        assert item["additionalProperties"] is False
        assert set(item["required"]) == set(item["properties"].keys())


def test_schema_adapter_supports_model_instances():
    """Verify adapters accept instantiated BaseModel instances as well as classes."""
    addr = Address(street="Main St", city="Kyiv")
    gemini_schema = to_gemini_response_schema(addr)
    openai_schema = to_openai_strict_schema(addr)

    assert "street" in gemini_schema["properties"]
    assert openai_schema["additionalProperties"] is False
    assert "street" in openai_schema["required"]


def test_clean_for_gemini_strips_unsupported_preserves_desc_and_empty_object():
    from typing import Dict, Union

    class EmptyModel(BaseModel):
        pass

    class ComplexModel(BaseModel):
        code: str = Field(
            pattern=r"^[A-Z]+$", min_length=2, max_length=10, description="Code"
        )
        identifier: Union[int, str] = Field(description="Numeric or string ID")
        empty: EmptyModel
        meta: Dict[str, str]

    raw = ComplexModel.model_json_schema()
    raw["properties"]["fixed"] = {"type": "string", "const": "V1", "examples": ["V1"]}
    raw["properties"]["pair"] = {
        "type": "array",
        "prefixItems": [{"type": "string"}, {"type": "integer"}],
    }

    gemini = to_gemini_response_schema(raw)
    props = gemini["properties"]

    for forbidden in (
        "const",
        "examples",
        "prefixItems",
        "pattern",
        "minLength",
        "maxLength",
    ):
        assert forbidden not in str(gemini), f"Found forbidden key {forbidden}"

    assert props["identifier"].get("description") == "Numeric or string ID"
    assert props["empty"]["type"] == "object"
    assert props["empty"]["properties"] == {}
    assert props["meta"]["type"] == "object"
    assert props["meta"]["properties"] == {}


def test_openai_strict_schema_handles_gemini_nullable_flag():
    gemini_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "nickname": {"type": "string", "nullable": True},
            "tag": {
                "anyOf": [{"type": "string"}, {"type": "integer"}],
                "nullable": True,
            },
        },
        "required": ["name", "nickname", "tag"],
    }
    openai_schema = to_openai_strict_schema(gemini_schema)
    assert "nullable" not in str(openai_schema)
    nick = openai_schema["properties"]["nickname"]
    assert "anyOf" in nick
    assert any(b.get("type") == "null" for b in nick["anyOf"])
    tag = openai_schema["properties"]["tag"]
    assert any(b.get("type") == "null" for b in tag["anyOf"])
