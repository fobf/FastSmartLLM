"""Optional OpenTelemetry GenAI adapter built on top of LifecycleHooks.

Zero mandatory dependencies: if opentelemetry-api is not installed, works with
any duck-typed tracer implementing start_span(name, attributes=...) -> span.
"""
from __future__ import annotations

from typing import Any

from ..hooks import HookContext, LifecycleHooks
from ..models import LLMResponse

try:
    from opentelemetry import context as otel_context
    from opentelemetry import trace as otel_trace
except ImportError:  # pragma: no cover - optional dependency
    otel_context = None  # type: ignore[assignment]
    otel_trace = None  # type: ignore[assignment]


class OTelGenAIHooks(LifecycleHooks):
    """LifecycleHooks plugin emitting GenAI-compliant OpenTelemetry spans."""

    def __init__(
        self,
        tracer: Any = None,
        *,
        capture_content: bool = False,
        namespace: str = "fast_smart_llm",
    ) -> None:
        self.tracer = tracer or (
            otel_trace.get_tracer(namespace) if otel_trace is not None else None
        )
        self.capture_content = capture_content
        self.namespace = namespace

    def on_request_start(self, ctx: HookContext) -> Any:
        if self.tracer is None:
            return None
        attrs = {
            "gen_ai.request.model": ctx.model,
            f"{self.namespace}.request_id": ctx.request_id,
        }
        span = self.tracer.start_span("fast_smart_llm.request", attributes=attrs)
        token = None
        if otel_context is not None and otel_trace is not None:
            try:
                token = otel_context.attach(otel_trace.set_span_in_context(span))
            except Exception:
                token = None
        return (span, token)

    def _close_state(self, state: Any) -> None:
        if not state:
            return
        span, token = state
        try:
            span.end()
        finally:
            if token is not None and otel_context is not None:
                otel_context.detach(token)

    def on_response(self, ctx: HookContext, state: Any, response: LLMResponse) -> None:
        if not state:
            return
        span, _ = state
        ns = self.namespace
        try:
            span.set_attribute("gen_ai.response.model", response.model_used)
            span.set_attribute(
                "gen_ai.server.time_to_first_token", response.ttft_ms / 1000.0
            )
            if response.inter_token_latency_ms is not None:
                span.set_attribute(
                    "gen_ai.server.time_per_output_token",
                    response.inter_token_latency_ms / 1000.0,
                )
            span.set_attribute("gen_ai.usage.output_tokens", response.total_tokens)
            span.set_attribute(f"{ns}.cache_hit", response.cache_hit)
            span.set_attribute(f"{ns}.repaired", response.repaired)
            span.set_attribute(f"{ns}.repaired_locally", response.repaired_locally)
            span.set_attribute(f"{ns}.cached_tokens", response.cached_tokens)
            if self.capture_content and response.content:
                span.set_attribute("gen_ai.completion", response.content)
        finally:
            self._close_state(state)

    def on_error(self, ctx: HookContext, state: Any, error: Exception) -> None:
        if not state:
            return
        span, _ = state
        try:
            span.set_attribute("error.type", type(error).__name__)
            span.set_attribute("error.message", str(error))
        finally:
            self._close_state(state)


def create_otel_hooks(
    tracer: Any = None,
    *,
    capture_content: bool = False,
    namespace: str = "fast_smart_llm",
) -> OTelGenAIHooks:
    """Factory returning an OTelGenAIHooks instance."""
    return OTelGenAIHooks(
        tracer=tracer, capture_content=capture_content, namespace=namespace
    )
