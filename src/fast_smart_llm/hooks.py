"""Context-aware Lifecycle Hooks for FastSmartLLM (OTel-compatible via state & request_id)."""
from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import logging
from typing import Any, Dict
import uuid

logger = logging.getLogger(__name__)


@dataclass
class HookContext:
    """Correlation metadata shared across start/end hooks in the same coroutine."""

    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    model: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class LifecycleHooks:
    """Base class for non-intrusive lifecycle observability and telemetry plugins.

    All hooks are executed safely: exceptions inside user hooks are logged and
    never abort the primary LLM request. Async hooks are awaited in-coroutine so
    contextvars (e.g., OpenTelemetry spans) remain intact from start to end.
    """

    async def _invoke(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            res = fn(*args, **kwargs)
            if inspect.isawaitable(res):
                return await res
            return res
        except Exception as exc:
            logger.warning(
                f"[LifecycleHooks] Hook {getattr(fn, '__name__', fn)} failed: {exc}"
            )
            return None

    def on_request_start(self, ctx: HookContext) -> Any:
        return None

    def on_response(self, ctx: HookContext, state: Any, response: Any) -> Any:
        return None

    def on_error(self, ctx: HookContext, state: Any, error: Exception) -> Any:
        return None

    def on_tool_call(
        self, ctx: HookContext, tool_name: str, args: Dict[str, Any]
    ) -> Any:
        return None

    def on_cache_hit(self, ctx: HookContext, cache_key: str) -> Any:
        return None

    def on_cascade(
        self, ctx: HookContext, from_tier: str, to_tier: str, reason: str
    ) -> Any:
        return None

    def on_repair(self, ctx: HookContext, attempt: int, error: str) -> Any:
        return None

    def on_budget_exceeded(self, ctx: HookContext, error: Exception) -> Any:
        return None

    async def emit_request_start(self, ctx: HookContext) -> Any:
        return await self._invoke(self.on_request_start, ctx)

    async def emit_response(self, ctx: HookContext, state: Any, response: Any) -> None:
        await self._invoke(self.on_response, ctx, state, response)

    async def emit_error(self, ctx: HookContext, state: Any, error: Exception) -> None:
        await self._invoke(self.on_error, ctx, state, error)

    async def emit_tool_call(
        self, ctx: HookContext, tool_name: str, args: Dict[str, Any]
    ) -> None:
        await self._invoke(self.on_tool_call, ctx, tool_name, args)

    async def emit_cache_hit(self, ctx: HookContext, cache_key: str) -> None:
        await self._invoke(self.on_cache_hit, ctx, cache_key)

    async def emit_cascade(
        self, ctx: HookContext, from_tier: str, to_tier: str, reason: str
    ) -> None:
        await self._invoke(self.on_cascade, ctx, from_tier, to_tier, reason)

    async def emit_repair(self, ctx: HookContext, attempt: int, error: str) -> None:
        await self._invoke(self.on_repair, ctx, attempt, error)

    async def emit_budget_exceeded(self, ctx: HookContext, error: Exception) -> None:
        await self._invoke(self.on_budget_exceeded, ctx, error)
