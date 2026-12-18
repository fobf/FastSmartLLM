"""FastSmartLLM: SOTA High-Throughput & High-Intelligence Engine.
Implements Radix Prefix Caching, Zero-Token CPU Reality Gate, Constrained Decoding, and Resilient Fallbacks.
"""
from .models import PromptStructure, LLMResponse
from .validator import SchemaValidationResult, ZeroTokenValidator
from .budget import (
    BudgetExceededError,
    ModelPricing,
    SessionBudgetGuard,
    UnknownPricingError,
)
from .hooks import HookContext, LifecycleHooks
from .prefix_guard import (
    PrefixCacheAuditor,
    PrefixCacheViolationError,
)
from .schema_adapter import (
    inline_schema_defs,
    to_gemini_response_schema,
    to_gemini_tool_schema,
    to_openai_strict_schema,
)
from .tools import (
    RunContext,
    ToolTier,
    ToolMetadata,
    Tool,
    tool,
    FastSmartToolRegistry,
)
from .tool_gate import (
    ValidationResult,
    ToolPreFlightError,
    ShadowBufferError,
    AnchorNotFoundError,
    AmbiguousAnchorError,
    ToolPreFlightValidator,
    VirtualShadowBuffer,
    ASTSyntaxValidator,
    PathSecurityValidator,
    MultiFormatSyntaxValidator,
    ZeroTokenToolGate,
)
from .client import (
    FastSmartClient,
    MockTransport,
    GeminiSSETransport,
    OpenAISSETransport,
    LLMTransport,
)
from .transports import (
    StreamContext,
    TransportRequest,
)
from .cascade import (
    CascadeTier,
    CascadeTransport,
    TierCooldownManager,
    AllTiersExhaustedError,
)
from .cache import (
    ResponseCache,
    atomic_write,
    canonical_cache_key,
)
from .scrubber import (
    scrub_secrets,
    ScrubberLoggingFilter,
    contains_cjk,
    sanitize_cjk_leaks,
    StreamingTagScrubber,
)
from .agent import (
    FastSmartAgent,
    AgentStepResult,
    AgentRunResult,
    ToolOutputSanitizer,
    ThinkingBudgetRouter,
    AgentSessionMetrics,
)
from .partial import PartialChunk
from .telemetry.otel import create_otel_hooks

__version__ = "2.4.1"

__all__ = [
    "__version__",
    "PromptStructure",
    "LLMResponse",
    "SchemaValidationResult",
    "ZeroTokenValidator",
    "BudgetExceededError",
    "ModelPricing",
    "SessionBudgetGuard",
    "UnknownPricingError",
    "HookContext",
    "LifecycleHooks",
    "PartialChunk",
    "create_otel_hooks",
    "PrefixCacheAuditor",
    "PrefixCacheViolationError",
    "inline_schema_defs",
    "to_gemini_response_schema",
    "to_gemini_tool_schema",
    "to_openai_strict_schema",
    "RunContext",
    "ToolTier",
    "ToolMetadata",
    "Tool",
    "tool",
    "FastSmartToolRegistry",
    "ValidationResult",
    "ToolPreFlightError",
    "ShadowBufferError",
    "AnchorNotFoundError",
    "AmbiguousAnchorError",
    "ToolPreFlightValidator",
    "VirtualShadowBuffer",
    "ASTSyntaxValidator",
    "PathSecurityValidator",
    "MultiFormatSyntaxValidator",
    "ZeroTokenToolGate",
    "FastSmartClient",
    "MockTransport",
    "GeminiSSETransport",
    "OpenAISSETransport",
    "LLMTransport",
    "CascadeTier",
    "CascadeTransport",
    "TierCooldownManager",
    "AllTiersExhaustedError",
    "ResponseCache",
    "atomic_write",
    "canonical_cache_key",
    "scrub_secrets",
    "ScrubberLoggingFilter",
    "contains_cjk",
    "sanitize_cjk_leaks",
    "StreamingTagScrubber",
    "FastSmartAgent",
    "AgentStepResult",
    "AgentRunResult",
    "ToolOutputSanitizer",
    "ThinkingBudgetRouter",
    "AgentSessionMetrics",
]
