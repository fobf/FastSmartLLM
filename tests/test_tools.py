"""Comprehensive unit tests for FastSmartLLM Tools & Skills Engine (Phase 1).

Tests ToolTier, ToolMetadata, @tool decorator, FastSmartToolRegistry,
flat schema resolution (Gemini OpenAPI Function Calling & OpenAI Strict Tools),
tool execution (sync and async), and strict separation between Structured Output and Tools.
"""
from enum import Enum
from typing import List, Optional, Union
import pytest
from pydantic import BaseModel, Field, ValidationError

from fast_smart_llm import (
    ToolTier,
    ToolMetadata,
    Tool,
    tool,
    FastSmartToolRegistry,
    to_gemini_tool_schema,
    PromptStructure,
    FastSmartClient,
    MockTransport,
    GeminiSSETransport,
    OpenAISSETransport,
)


# --- Test Fixtures and Models ---


class SearchCategory(str, Enum):
    WEB = "web"
    CODE = "code"
    DOCS = "docs"


class FilterItem(BaseModel):
    field: str = Field(description="Filter target field name")
    value: str = Field(description="Filter value")


class SearchParams(BaseModel):
    query: str = Field(description="Search search query string")
    category: SearchCategory = Field(
        default=SearchCategory.WEB, description="Target search category"
    )
    filters: List[FilterItem] = Field(
        default_factory=list, description="List of filter items"
    )
    limit: Optional[int] = Field(default=10, description="Max results limit")


# --- 1. ToolTier & ToolMetadata Tests ---


def test_tool_tier_values_and_coercion():
    assert ToolTier.PROBE == "PROBE"
    assert ToolTier.ACTION == "ACTION"
    assert ToolTier("probe") == ToolTier.PROBE
    assert ToolTier("PROBE") == ToolTier.PROBE
    assert ToolTier("action") == ToolTier.ACTION
    assert ToolTier("ACTION") == ToolTier.ACTION


def test_tool_metadata_dataclass():
    meta = ToolMetadata(
        name="test_tool",
        description="A test tool",
        tier="probe",
        is_stateful=True,
        schema_model=SearchParams,
    )
    assert meta.name == "test_tool"
    assert meta.description == "A test tool"
    assert meta.tier == ToolTier.PROBE
    assert meta.is_stateful is True
    assert meta.schema_model is SearchParams


# --- 2. @tool Decorator Tests ---


def test_tool_decorator_bare_with_docstring():
    @tool
    def calculate_tax(amount: float, rate: float = 0.2) -> float:
        """Calculates tax for a given amount.

        Args:
            amount (float): The gross amount.
            rate: The tax rate fraction.
        """
        return amount * rate

    assert isinstance(calculate_tax, Tool)
    assert calculate_tax.name == "calculate_tax"
    assert calculate_tax.description == "Calculates tax for a given amount."
    assert calculate_tax.tier == ToolTier.ACTION
    assert calculate_tax.is_stateful is False
    assert calculate_tax.schema_model is not None

    schema = calculate_tax.schema_model.model_json_schema()
    assert "amount" in schema["properties"]
    assert "rate" in schema["properties"]
    assert schema["properties"]["amount"]["description"] == "The gross amount."
    assert schema["properties"]["rate"]["description"] == "The tax rate fraction."
    assert schema["required"] == ["amount"]

    # Direct call
    assert calculate_tax(100.0, 0.15) == pytest.approx(15.0)


def test_tool_decorator_with_sphinx_docstring():
    @tool(tier=ToolTier.PROBE, is_stateful=False)
    def fetch_user(user_id: str) -> dict:
        """Fetch user by ID.

        :param user_id: The unique identifier of the user
        """
        return {"id": user_id, "name": "Alice"}

    assert fetch_user.tier == ToolTier.PROBE
    assert fetch_user.description == "Fetch user by ID."
    schema = fetch_user.schema_model.model_json_schema()
    assert (
        schema["properties"]["user_id"]["description"]
        == "The unique identifier of the user"
    )


def test_tool_decorator_with_explicit_schema_model():
    @tool(schema_model=SearchParams, tier=ToolTier.PROBE)
    def search_engine(params: SearchParams) -> str:
        """Search across indexed resources."""
        return f"Found results for {params.query} in {params.category.value}"

    assert search_engine.schema_model is SearchParams
    assert search_engine.tier == ToolTier.PROBE
    # Direct invocation
    res = search_engine(
        SearchParams(query="FastSmartLLM", category=SearchCategory.CODE)
    )
    assert res == "Found results for FastSmartLLM in code"


def test_tool_decorator_positional_model_arg():
    @tool(SearchParams)
    def search_docs(params: SearchParams) -> str:
        return f"docs:{params.query}"

    assert search_docs.schema_model is SearchParams
    assert search_docs.name == "search_docs"


def test_tool_decorator_parameterless():
    @tool(tier=ToolTier.PROBE)
    def get_system_time() -> str:
        """Returns the current system timestamp."""
        return "2026-11-22T00:00:00Z"

    assert get_system_time.schema_model is None
    assert get_system_time() == "2026-11-22T00:00:00Z"


# --- 3. FastSmartToolRegistry Tests ---


def test_registry_registration_and_access():
    registry = FastSmartToolRegistry()

    @tool
    def add(a: int, b: int = 1) -> int:
        """Add two numbers."""
        return a + b

    def multiply(x: int, y: int) -> int:
        """Multiply two numbers."""
        return x * y

    # Method 1: Register decorated Tool
    registry.register(add)

    # Method 2: Register plain function (creates Tool internally)
    registry.register(multiply, tier=ToolTier.ACTION)

    # Method 3: Decorator registration
    @registry.register(name="ping_pong", tier=ToolTier.PROBE)
    def ping() -> str:
        return "pong"

    assert len(registry) == 3
    assert "add" in registry
    assert "multiply" in registry
    assert "ping_pong" in registry
    assert "unknown" not in registry

    # Retrieval
    tool_add = registry.get_tool("add")
    assert tool_add is not None
    assert tool_add.name == "add"

    assert registry.get_tool("missing") is None

    # Dict-like access
    assert registry["multiply"].name == "multiply"
    with pytest.raises(KeyError):
        _ = registry["nonexistent"]

    # List tools
    tools_list = registry.list_tools()
    assert len(tools_list) == 3


def test_registry_execute_sync():
    registry = FastSmartToolRegistry()

    @registry.register
    def divide(numerator: float, denominator: float) -> float:
        """Divide numbers."""
        return numerator / denominator

    # Execution with exact kwargs
    res = registry.execute("divide", numerator=10.0, denominator=2.0)
    assert res == 5.0

    # Execution with type coercion via Pydantic model
    res_coerced = registry.execute("divide", numerator="15.0", denominator="3.0")
    assert res_coerced == 5.0

    # Execution error on invalid types
    with pytest.raises(ValidationError):
        registry.execute("divide", numerator="invalid", denominator=2.0)

    # Execution error on missing tool
    with pytest.raises(KeyError):
        registry.execute("ghost_tool", x=1)


def test_registry_execute_with_pydantic_model_param():
    registry = FastSmartToolRegistry()

    @registry.register(schema_model=SearchParams)
    def execute_search(params: SearchParams) -> dict:
        """Perform search."""
        return {
            "query": params.query,
            "category": params.category.value,
            "limit": params.limit,
        }

    # Execute by passing unpacked parameters
    res = registry.execute(
        "execute_search",
        query="Radix Cache",
        category="code",
        limit=5,
    )
    assert res["query"] == "Radix Cache"
    assert res["category"] == "code"
    assert res["limit"] == 5

    # Execute by passing pre-constructed model instance
    res2 = registry.execute(
        "execute_search",
        params=SearchParams(query="Constrained Decoding", category=SearchCategory.DOCS),
    )
    assert res2["query"] == "Constrained Decoding"
    assert res2["category"] == "docs"


@pytest.mark.asyncio
async def test_registry_execute_async():
    registry = FastSmartToolRegistry()

    @registry.register(tier=ToolTier.PROBE)
    async def async_fetch(url: str) -> str:
        """Simulate async fetch."""
        return f"content from {url}"

    @registry.register
    def sync_greet(name: str) -> str:
        return f"Hello, {name}"

    # aexecute handles both async and sync tools
    res_async = await registry.aexecute("async_fetch", url="https://example.com")
    assert res_async == "content from https://example.com"

    res_sync = await registry.aexecute("sync_greet", name="World")
    assert res_sync == "Hello, World"

    # execute returns coroutine for async tool
    coro = registry.execute("async_fetch", url="https://test.org")
    assert await coro == "content from https://test.org"


# --- 4. Flat Schema Generation (Gemini & OpenAI) Tests ---


def test_to_gemini_declarations_recursive_resolution():
    registry = FastSmartToolRegistry()

    @registry.register(schema_model=SearchParams)
    def search(params: SearchParams) -> str:
        """Search the indexed database."""
        return "ok"

    @registry.register
    def ping() -> str:
        """Ping server."""
        return "pong"

    declarations = registry.to_gemini_declarations()
    assert len(declarations) == 2

    search_decl = next(d for d in declarations if d["name"] == "search")
    assert search_decl["name"] == "search"
    assert search_decl["description"] == "Search the indexed database."

    params = search_decl["parameters"]
    assert params["type"] == "object"
    # Strict Gemini invariants: no $defs, no $ref, no title, no default, no additionalProperties
    assert "$defs" not in params
    assert "$ref" not in str(params)
    assert "title" not in params
    assert "additionalProperties" not in params
    assert "default" not in params

    # Nested array items in filters
    filters_prop = params["properties"]["filters"]
    assert filters_prop["type"] == "array"
    assert "items" in filters_prop
    assert filters_prop["items"]["type"] == "object"
    assert "field" in filters_prop["items"]["properties"]
    assert "value" in filters_prop["items"]["properties"]
    assert "$ref" not in str(filters_prop)

    # Enum category
    category_prop = params["properties"]["category"]
    assert category_prop["type"] == "string"
    assert category_prop["enum"] == ["web", "code", "docs"]

    # Parameterless tool
    ping_decl = next(d for d in declarations if d["name"] == "ping")
    assert ping_decl["parameters"] == {"type": "object", "properties": {}}

    # to_gemini_tools payload wrapper
    gemini_tools = registry.to_gemini_tools()
    assert len(gemini_tools) == 1
    assert "function_declarations" in gemini_tools[0]
    assert len(gemini_tools[0]["function_declarations"]) == 2


def test_to_openai_tools_strict_mode():
    registry = FastSmartToolRegistry()

    @registry.register(schema_model=SearchParams)
    def search(params: SearchParams) -> str:
        """Search the indexed database."""
        return "ok"

    @registry.register
    def ping() -> str:
        return "pong"

    openai_tools = registry.to_openai_tools()
    assert len(openai_tools) == 2

    search_tool = next(t for t in openai_tools if t["function"]["name"] == "search")
    assert search_tool["type"] == "function"
    fn = search_tool["function"]
    assert fn["strict"] is True
    assert fn["name"] == "search"
    assert fn["description"] == "Search the indexed database."

    params = fn["parameters"]
    assert params["type"] == "object"
    assert params["additionalProperties"] is False
    assert "$defs" not in params
    assert "$ref" not in str(params)

    # All defined properties must be in required in OpenAI strict mode
    assert set(params["required"]) == set(params["properties"].keys())

    # Optional fields must have nullable anyOf
    limit_prop = params["properties"]["limit"]
    assert "anyOf" in limit_prop
    assert any(b.get("type") == "null" for b in limit_prop["anyOf"])

    # Nested items in filters must also have additionalProperties: false
    filters_prop = params["properties"]["filters"]
    filters_array = (
        filters_prop["anyOf"][0] if "anyOf" in filters_prop else filters_prop
    )
    filters_items = filters_array["items"]
    assert filters_items["type"] == "object"
    assert filters_items["additionalProperties"] is False
    assert set(filters_items["required"]) == set(filters_items["properties"].keys())

    # Parameterless tool in OpenAI format
    ping_tool = next(t for t in openai_tools if t["function"]["name"] == "ping")
    assert ping_tool["function"]["parameters"] == {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
        "required": [],
    }


# --- 5. Strict Separation (Structured Output vs Function Calling) Tests ---


@pytest.mark.asyncio
async def test_gemini_transport_rejects_simultaneous_tools_and_response_schema():
    transport = GeminiSSETransport(api_key="mock-key")
    schema = {"type": "object", "properties": {"res": {"type": "string"}}}
    tools = [{"function_declarations": [{"name": "tool1"}]}]

    with pytest.raises(
        ValueError,
        match="Structured Output mode .* and Function Calling mode .* cannot be enabled simultaneously",
    ):
        async for _ in transport.stream_chunks(
            model="gemini-2.5-flash",
            system_prompt="sys",
            user_prompt="user",
            response_schema=schema,
            tools=tools,
        ):
            pass


@pytest.mark.asyncio
async def test_openai_transport_rejects_simultaneous_tools_and_response_schema():
    transport = OpenAISSETransport(api_key="mock-key")
    schema = {"type": "object", "properties": {"res": {"type": "string"}}}
    tools = [{"type": "function", "function": {"name": "tool1"}}]

    with pytest.raises(ValueError, match="cannot be enabled simultaneously"):
        async for _ in transport.stream_chunks(
            model="gpt-4o",
            system_prompt="sys",
            user_prompt="user",
            response_schema=schema,
            tools=tools,
        ):
            pass


def test_prompt_structure_rejects_both_schema_and_tools():
    class DummyModel(BaseModel):
        val: str

    registry = FastSmartToolRegistry()

    # Model + tools
    with pytest.raises(ValueError, match="are mutually exclusive"):
        PromptStructure(
            system_prefix="System instruction",
            user_payload="Hello",
            schema_model=DummyModel,
            tools=registry,
        )

    # raw_schema_json + tools
    with pytest.raises(ValueError, match="are mutually exclusive"):
        PromptStructure(
            system_prefix="System instruction",
            user_payload="Hello",
            raw_schema_json='{"type": "object"}',
            tools=registry,
        )


@pytest.mark.asyncio
async def test_fast_smart_client_generate_structured_rejects_tools():
    transport = MockTransport([["{}"]])
    client = FastSmartClient(transport=transport)
    registry = FastSmartToolRegistry()

    prompt = PromptStructure(
        system_prefix="System instruction",
        user_payload="Hello",
        tools=registry,
    )

    with pytest.raises(
        ValueError,
        match="Structured Output mode .* and Function Calling mode .* cannot be enabled simultaneously",
    ):
        await client.generate_structured(prompt)


# --- 6. Edge Cases & Robustness Tests ---


def test_tool_no_docstring_fallback_description():
    @tool
    def silent_tool(x: int):
        return x

    assert silent_tool.description == "Tool: silent_tool"
    assert silent_tool.schema_model is not None
    assert "x" in silent_tool.schema_model.model_json_schema()["properties"]


def test_tool_keyword_only_parameters():
    @tool
    def kw_func(a: int, *, b: str = "default_b") -> str:
        return f"{a}:{b}"

    assert kw_func.execute(a=1) == "1:default_b"
    assert kw_func.execute(a=2, b="custom") == "2:custom"


def test_tool_direct_call_positional_and_kwargs():
    @tool
    def multiply_three(a: int, b: int, c: int = 1) -> int:
        return a * b * c

    # Positional
    assert multiply_three(2, 3, 4) == 24
    # Mixed
    assert multiply_three(2, 3, c=5) == 30
    # Kwargs
    assert multiply_three(a=2, b=3, c=2) == 12


def test_registry_overwrite_tool():
    registry = FastSmartToolRegistry()

    @registry.register(name="calc")
    def version1(x: int) -> int:
        return x + 1

    assert registry.execute("calc", x=10) == 11

    @registry.register(name="calc")
    def version2(x: int) -> int:
        return x * 10

    assert registry.execute("calc", x=10) == 100
    assert len(registry) == 1


@pytest.mark.asyncio
async def test_registry_aexecute_missing_tool_raises_key_error():
    registry = FastSmartToolRegistry()
    with pytest.raises(KeyError, match="Tool 'missing_async' is not registered"):
        await registry.aexecute("missing_async", arg="value")


def test_to_gemini_declarations_multi_type_union_and_lists():
    class MultiTypeToolParams(BaseModel):
        target: Union[int, str] = Field(description="Target ID or Name")
        tags: List[str] = Field(description="List of tag strings")
        optional_ratio: Optional[float] = Field(default=None, description="Ratio")

    registry = FastSmartToolRegistry()

    @registry.register(schema_model=MultiTypeToolParams)
    def multi_tool(params: MultiTypeToolParams):
        return "ok"

    decls = registry.to_gemini_declarations()
    assert len(decls) == 1
    params = decls[0]["parameters"]

    assert "$defs" not in params
    assert "$ref" not in str(params)
    assert "title" not in params
    assert "additionalProperties" not in params

    # Multi-type anyOf preserved
    target_prop = params["properties"]["target"]
    assert "anyOf" in target_prop
    assert len(target_prop["anyOf"]) == 2

    # Array of strings
    tags_prop = params["properties"]["tags"]
    assert tags_prop["type"] == "array"
    assert tags_prop["items"]["type"] == "string"

    # Optional float has nullable: True
    ratio_prop = params["properties"]["optional_ratio"]
    assert ratio_prop["type"] == "number"
    assert ratio_prop.get("nullable") is True
    assert ratio_prop["description"] == "Ratio"


def test_registry_register_preserves_tool_tier_probe():
    registry = FastSmartToolRegistry()

    @tool(tier=ToolTier.PROBE, is_stateful=True)
    def probe_sensor() -> str:
        """Probe sensor data."""
        return "sensor_ok"

    # Register pre-built Tool
    registered = registry.register(probe_sensor)

    assert registered.tier == ToolTier.PROBE
    assert registered.is_stateful is True
    assert registry.get_tool("probe_sensor").tier == ToolTier.PROBE
    assert probe_sensor.tier == ToolTier.PROBE


def test_tool_execution_preserves_nested_base_model_instance():
    class Address(BaseModel):
        city: str
        zip_code: str

    @tool
    def dispatch_package(recipient: str, address: Address, priority: int = 1) -> str:
        """Dispatch package to address."""
        # Must be Address instance, not raw dict!
        assert isinstance(address, Address)
        return f"Package for {recipient} to {address.city} (zip: {address.zip_code})"

    registry = FastSmartToolRegistry()
    registry.register(dispatch_package)

    res = registry.execute(
        "dispatch_package",
        recipient="Alice",
        address={"city": "Kyiv", "zip_code": "01001"},
        priority=2,
    )
    assert res == "Package for Alice to Kyiv (zip: 01001)"


def test_submodel_field_description_override():
    class AddressInfo(BaseModel):
        """Generic address model description."""

        city: str

    class OrderPayload(BaseModel):
        shipping_addr: AddressInfo = Field(description="Custom shipping address")
        billing_addr: AddressInfo = Field(description="Custom billing address")

    schema = to_gemini_tool_schema(OrderPayload)
    assert (
        schema["properties"]["shipping_addr"]["description"]
        == "Custom shipping address"
    )
    assert (
        schema["properties"]["billing_addr"]["description"] == "Custom billing address"
    )


def test_tool_single_parameter_name_collision_with_schema_fields():
    class UserProfile(BaseModel):
        user: str
        extra: int = 100

    @tool(schema_model=UserProfile)
    def process_profile(user):  # Parameter name matches field in UserProfile
        assert isinstance(user, UserProfile)
        return f"{user.user}:{user.extra}"

    res = process_profile.execute(user="John", extra=200)
    assert res == "John:200"


def test_schema_cleaning_strips_unsupported_constraint_keywords():
    from fast_smart_llm import to_openai_strict_schema

    class ConstrainedParams(BaseModel):
        code: str = Field(pattern=r"^[A-Z]{3}-\d{4}$", description="Code format")
        score: int = Field(ge=0, le=100, description="Score value")
        tags: List[str] = Field(min_length=1, max_length=5)

    gemini_s = to_gemini_tool_schema(ConstrainedParams)
    openai_s = to_openai_strict_schema(ConstrainedParams)

    # Gemini must not have pattern, minLength, maxLength, minimum, maximum
    assert "pattern" not in gemini_s["properties"]["code"]
    assert "minimum" not in gemini_s["properties"]["score"]
    assert "maximum" not in gemini_s["properties"]["score"]
    assert "minLength" not in gemini_s["properties"]["tags"]
    # The pattern should be preserved as context in description
    assert "format: ^[A-Z]{3}-\\d{4}$" in gemini_s["properties"]["code"]["description"]

    # OpenAI strict mode must not have pattern, minLength, maxLength, minimum, maximum
    assert "pattern" not in openai_s["properties"]["code"]
    assert "minimum" not in openai_s["properties"]["score"]
    assert "maximum" not in openai_s["properties"]["score"]
    assert "minLength" not in openai_s["properties"]["tags"]


def test_unannotated_parameter_generates_valid_gemini_type():
    @tool
    def generic_handler(raw_data) -> str:
        return str(raw_data)

    schema = to_gemini_tool_schema(generic_handler.schema_model)
    prop = schema["properties"]["raw_data"]
    # Must have a valid Gemini type (string)
    assert prop.get("type") == "string"


@pytest.mark.asyncio
async def test_transports_auto_convert_fast_smart_tool_registry():
    registry = FastSmartToolRegistry()

    @registry.register
    def ping() -> str:
        """Ping server."""
        return "pong"

    # GeminiSSETransport converts registry to Gemini tool format
    gemini_transport = GeminiSSETransport(api_key="mock-key")
    assert gemini_transport.api_key == "mock-key"
    # OpenAISSETransport converts registry to OpenAI tool format
    openai_transport = OpenAISSETransport(api_key="mock-key")
    assert openai_transport.api_key == "mock-key"

    mock_transport = MockTransport([["hello"]])
    # stream_chunks should accept registry as tools
    chunks = []
    async for c in mock_transport.stream_chunks(
        model="m",
        system_prompt="s",
        user_prompt="u",
        tools=registry,
    ):
        chunks.append(c)
    assert chunks == ["hello"]
    assert mock_transport.call_history[0]["tools"] is not None
