"""Session Budget Guard for FastSmartLLM with atomic reservation and cached-token pricing."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
from typing import Any, AsyncIterator, Dict, Literal, Optional

logger = logging.getLogger(__name__)


class BudgetExceededError(Exception):
    """Raised when max_budget_usd would be exceeded by a request or reservation."""


class UnknownPricingError(Exception):
    """Raised when on_unknown_pricing='error' and model pricing is missing."""


@dataclass(frozen=True)
class ModelPricing:
    """Per-1M-token pricing in USD with provider-specific cached-token semantics."""

    input_per_1m: float
    output_per_1m: float
    cached_input_per_1m: float = 0.0
    cache_creation_per_1m: float = 0.0
    reasoning_per_1m: Optional[float] = None
    # OpenAI/Gemini report cached_tokens as a subset of input_tokens (True).
    # Anthropic reports cache_read_input_tokens separately from input_tokens (False).
    cached_tokens_included_in_input: bool = True


class BudgetLease:
    """Tracks an active reservation and commits actual spend on completion."""

    def __init__(
        self, guard: "SessionBudgetGuard", model: str, reserved_usd: float
    ) -> None:
        self._guard = guard
        self.model = model
        self.reserved_usd = reserved_usd
        self.committed = False
        self.actual_cost_usd: float = 0.0

    def commit(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        cache_creation_tokens: int = 0,
        reasoning_tokens: int = 0,
    ) -> float:
        """Records actual token usage; finalizes on lease exit."""
        self.actual_cost_usd = self._guard.calculate_cost(
            self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            cache_creation_tokens=cache_creation_tokens,
            reasoning_tokens=reasoning_tokens,
        )
        self.committed = True
        return self.actual_cost_usd


class SessionBudgetGuard:
    """Thread/coroutine-safe session USD budget enforcer with atomic pre-call reservations."""

    def __init__(
        self,
        max_budget_usd: float,
        pricing: Optional[Dict[str, ModelPricing]] = None,
        on_unknown_pricing: Literal["warn", "error"] = "error",
    ) -> None:
        if max_budget_usd < 0:
            raise ValueError("max_budget_usd must be non-negative.")
        self.max_budget_usd = float(max_budget_usd)
        self.pricing: Dict[str, ModelPricing] = dict(pricing or {})
        self.on_unknown_pricing = on_unknown_pricing
        self._lock = asyncio.Lock()
        self.spent_usd: float = 0.0
        self.reserved_usd: float = 0.0

    def _lookup_pricing(self, model: str) -> Optional[ModelPricing]:
        if model in self.pricing:
            return self.pricing[model]
        lower = model.lower()
        for k, v in self.pricing.items():
            if k.lower() == lower:
                return v
        return None

    def estimate_cost(
        self,
        model: str,
        prompt_chars: int = 0,
        max_output_tokens: int = 512,
    ) -> float:
        """Conservative pre-call USD estimate when caller does not supply one."""
        p = self._lookup_pricing(model)
        if p is None:
            if self.on_unknown_pricing == "error":
                raise UnknownPricingError(f"No pricing configured for model '{model}'.")
            logger.warning(
                f"[BudgetGuard] Unknown pricing for model '{model}'; estimating $0.0."
            )
            return 0.0
        est_input = max(1, prompt_chars // 4)
        return (
            est_input * p.input_per_1m + max_output_tokens * p.output_per_1m
        ) / 1_000_000.0

    def calculate_cost(
        self,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        cache_creation_tokens: int = 0,
        reasoning_tokens: int = 0,
    ) -> float:
        """Computes exact USD cost respecting provider cached-token semantics."""
        p = self._lookup_pricing(model)
        if p is None:
            if self.on_unknown_pricing == "error":
                raise UnknownPricingError(f"No pricing configured for model '{model}'.")
            logger.warning(
                f"[BudgetGuard] Unknown pricing for model '{model}'; charging $0.0."
            )
            return 0.0

        inp = max(0, int(input_tokens))
        out = max(0, int(output_tokens))
        cached = max(0, int(cached_tokens))
        created = max(0, int(cache_creation_tokens))
        reas = max(0, int(reasoning_tokens))

        if p.cached_tokens_included_in_input:
            regular_input = max(0, inp - cached)
        else:
            regular_input = inp

        reas_rate = (
            p.reasoning_per_1m if p.reasoning_per_1m is not None else p.output_per_1m
        )

        cost = (
            regular_input * p.input_per_1m
            + cached * p.cached_input_per_1m
            + created * p.cache_creation_per_1m
            + out * p.output_per_1m
            + reas * reas_rate
        ) / 1_000_000.0
        return cost

    @asynccontextmanager
    async def reserve(
        self,
        model: str,
        estimated_cost_usd: Optional[float] = None,
        prompt_chars: int = 0,
        max_output_tokens: int = 512,
    ) -> AsyncIterator[BudgetLease]:
        """Atomically reserves budget before network dispatch and settles/rolls back in finally."""
        if estimated_cost_usd is None:
            est = self.estimate_cost(
                model, prompt_chars=prompt_chars, max_output_tokens=max_output_tokens
            )
        else:
            if (
                self._lookup_pricing(model) is None
                and self.on_unknown_pricing == "error"
            ):
                raise UnknownPricingError(f"No pricing configured for model '{model}'.")
            est = max(0.0, float(estimated_cost_usd))

        async with self._lock:
            projected = self.spent_usd + self.reserved_usd + est
            if projected > self.max_budget_usd + 1e-12:
                raise BudgetExceededError(
                    f"Budget limit ${self.max_budget_usd:.6f} exceeded "
                    f"(spent=${self.spent_usd:.6f}, reserved=${self.reserved_usd:.6f}, est=${est:.6f})."
                )
            self.reserved_usd += est

        lease = BudgetLease(self, model=model, reserved_usd=est)
        try:
            yield lease
        finally:
            async with self._lock:
                self.reserved_usd = max(0.0, self.reserved_usd - est)
                if lease.committed:
                    self.spent_usd += lease.actual_cost_usd


async def run_guarded_stream(
    budget_guard: Optional[SessionBudgetGuard],
    hooks: Any,
    hook_ctx: Any,
    hook_state: Any,
    model: str,
    prompt_chars: int,
    stream_fn: Any,
    commit_fn: Any,
) -> Any:
    """Executes an async stream call under SessionBudgetGuard reservation and hook notification."""
    from contextlib import nullcontext

    lease_cm = (
        budget_guard.reserve(model, prompt_chars=prompt_chars)
        if budget_guard is not None
        else nullcontext(None)
    )
    try:
        async with lease_cm as lease:
            result = await stream_fn()
            if lease is not None:
                commit_fn(lease, result)
            return result
    except (BudgetExceededError, UnknownPricingError) as b_err:
        if hooks is not None and hook_ctx is not None:
            await hooks.emit_budget_exceeded(hook_ctx, b_err)
            await hooks.emit_error(hook_ctx, hook_state, b_err)
        raise


def commit_stream_lease(
    lease: BudgetLease, ctx: Any, transport: Any, prompt_len: int, out_tok: int
) -> None:
    """Commits token usage from StreamContext/transport onto a BudgetLease."""
    c_tok = ctx.cached_tokens or getattr(transport, "last_cached_tokens", 0)
    t_tok = ctx.total_tokens or getattr(transport, "last_total_tokens", 0) or out_tok
    in_tok = max(c_tok, prompt_len // 4)
    lease.commit(
        input_tokens=in_tok,
        output_tokens=max(0, t_tok - in_tok) or out_tok,
        cached_tokens=c_tok,
    )
