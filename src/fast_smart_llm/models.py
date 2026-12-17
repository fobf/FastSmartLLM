"""Data models for FastSmartLLM: PromptStructure and LLMResponse.
"""
from typing import Any, Optional, Type
import json
from pydantic import BaseModel, ConfigDict, model_validator

from .schema_adapter import (
    to_gemini_response_schema,
    to_openai_strict_schema,
)


class PromptStructure(BaseModel):
    """Encapsulates prompt components to guarantee Radix Prefix Caching.

    The static prefix (system prompt + schema contract) is strictly frozen and placed
    at the very beginning of the context. Dynamic variables are isolated to user_payload.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    system_prefix: str
    schema_model: Optional[Type[BaseModel]] = None
    raw_schema_json: Optional[str] = None
    user_payload: str
    thinking_budget: Optional[int] = 0
    strict_prefix_check: bool = False
    tools: Optional[Any] = None
    validation_context: Optional[dict[str, Any]] = None

    @model_validator(mode="after")
    def validate_tool_and_schema_mutual_exclusion(self):
        has_schema = self.schema_model is not None or self.raw_schema_json is not None
        has_tools = self.tools is not None
        if has_schema and has_tools:
            raise ValueError(
                "Structured Output mode (schema_model/raw_schema_json) and Function Calling mode (tools) "
                "are mutually exclusive to prevent API errors."
            )
        return self

    def to_gemini_schema(self) -> Optional[dict]:
        """Generates Gemini v1beta responseSchema from schema_model or raw_schema_json."""
        if self.schema_model is not None:
            return to_gemini_response_schema(self.schema_model)
        if self.raw_schema_json:
            try:
                parsed = json.loads(self.raw_schema_json)
                return to_gemini_response_schema(parsed)
            except Exception:
                return None
        return None

    def to_openai_schema(self) -> Optional[dict]:
        """Generates OpenAI Strict mode JSON schema from schema_model or raw_schema_json."""
        if self.schema_model is not None:
            return to_openai_strict_schema(self.schema_model)
        if self.raw_schema_json:
            try:
                parsed = json.loads(self.raw_schema_json)
                return to_openai_strict_schema(parsed)
            except Exception:
                return None
        return None

    def get_frozen_prefix(self) -> str:
        """Constructs the deterministic, frozen static prefix for prefix cache reuse."""
        parts = [self.system_prefix.strip()]

        schema_str = None
        if self.schema_model is not None:
            schema_str = json.dumps(self.schema_model.model_json_schema(), indent=2)
        elif self.raw_schema_json is not None:
            schema_str = self.raw_schema_json.strip()

        if schema_str:
            parts.append(
                "You MUST respond ONLY with valid JSON matching this exact schema:\n"
                f"```json\n{schema_str}\n```"
            )

        return "\n\n".join(parts)


class LLMResponse(BaseModel):
    """Execution telemetry and parsed payload from FastSmartClient."""

    content: str
    parsed: Optional[Any] = None
    ttft_ms: float = 0.0
    total_latency_s: float = 0.0
    tokens_per_second: float = 0.0
    cached_tokens: int = 0
    prompt_cached_tokens: Optional[int] = 0
    thinking_tokens: Optional[int] = 0
    inter_token_latency_ms: Optional[float] = None
    total_tokens: int = 0
    model_used: str = "default"
    cache_hit: bool = False
    repaired: bool = False
    repaired_locally: bool = False
    error: Optional[str] = None
