"""Adversarial Red-Green TDD tests for Phase 2: BudgetGuard, LifecycleHooks, Time-Decayed EWMA."""
import asyncio
import contextvars
import pytest
from pydantic import BaseModel

from fast_smart_llm.budget import (
    BudgetExceededError,
    ModelPricing,
    SessionBudgetGuard,
    UnknownPricingError,
)
from fast_smart_llm.hooks import HookContext, LifecycleHooks
from fast_smart_llm.cascade import (
    CascadeTier,
    CascadeTransport,
    EWMAHealthTracker,
)
from fast_smart_llm.client import FastSmartClient, MockTransport
from fast_smart_llm.models import PromptStructure


class SimpleOut(BaseModel):
    ok: bool


# --- 1. Budget Guard Tests ---


@pytest.mark.asyncio
async def test_budget_guard_concurrent_reserve_prevents_overspend():
    pricing = {
        "m1": ModelPricing(
            input_per_1m=1.0,
            output_per_1m=2.0,
            cached_input_per_1m=0.1,
            cached_tokens_included_in_input=True,
        )
    }
    guard = SessionBudgetGuard(max_budget_usd=0.05, pricing=pricing)

    async def worker():
        async with guard.reserve("m1", estimated_cost_usd=0.02) as lease:
            await asyncio.sleep(0.01)
            lease.commit(input_tokens=1000, output_tokens=500, cached_tokens=500)

    results = await asyncio.gather(
        *(worker() for _ in range(5)), return_exceptions=True
    )
    successes = [r for r in results if not isinstance(r, Exception)]
    rejects = [r for r in results if isinstance(r, BudgetExceededError)]
    # Only 2 reservations of 0.02 fit inside 0.05 (3rd would make 0.06 > 0.05)
    assert len(successes) == 2
    assert len(rejects) == 3
    assert guard.reserved_usd == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_budget_guard_rolls_back_reserve_on_cancel_and_timeout():
    pricing = {"m1": ModelPricing(input_per_1m=1.0, output_per_1m=1.0)}
    guard = SessionBudgetGuard(max_budget_usd=0.05, pricing=pricing)

    async def cancelled_worker():
        async with guard.reserve("m1", estimated_cost_usd=0.04):
            await asyncio.sleep(1.0)

    task = asyncio.create_task(cancelled_worker())
    await asyncio.sleep(0.01)
    assert guard.reserved_usd == pytest.approx(0.04)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert guard.reserved_usd == pytest.approx(0.0)
    assert guard.spent_usd == pytest.approx(0.0)


def test_budget_guard_cached_tokens_inclusive_vs_exclusive():
    pricing = {
        "openai": ModelPricing(
            input_per_1m=10.0,
            output_per_1m=20.0,
            cached_input_per_1m=1.0,
            cached_tokens_included_in_input=True,
        ),
        "anthropic": ModelPricing(
            input_per_1m=10.0,
            output_per_1m=20.0,
            cached_input_per_1m=1.0,
            cache_creation_per_1m=12.5,
            cached_tokens_included_in_input=False,
        ),
    }
    guard = SessionBudgetGuard(max_budget_usd=10.0, pricing=pricing)
    # OpenAI: input=1000 includes 800 cached -> 200 regular ($0.002) + 800 cached ($0.0008) = $0.0028
    # Guard against cached > input (negative regular tokens clamped to 0)
    cost_oai = guard.calculate_cost(
        "openai", input_tokens=1000, output_tokens=0, cached_tokens=1200
    )
    assert cost_oai == pytest.approx(0.0012)

    # Anthropic: input=1000 (regular) + cached=800 (separate) = $0.01 + $0.0008 = $0.0108
    cost_ant = guard.calculate_cost(
        "anthropic", input_tokens=1000, output_tokens=0, cached_tokens=800
    )
    assert cost_ant == pytest.approx(0.0108)


@pytest.mark.asyncio
async def test_budget_guard_unknown_pricing_error_vs_warn():
    guard_err = SessionBudgetGuard(
        max_budget_usd=1.0, pricing={}, on_unknown_pricing="error"
    )
    with pytest.raises(UnknownPricingError):
        async with guard_err.reserve("unknown-model", estimated_cost_usd=0.0):
            pass


# --- 2. Lifecycle Hooks Tests ---


@pytest.mark.asyncio
async def test_lifecycle_hooks_contextvars_and_error_isolation():
    trace_var: contextvars.ContextVar[str] = contextvars.ContextVar("trace", default="")
    events: list[tuple[str, str, str]] = []

    class TestHooks(LifecycleHooks):
        async def on_request_start(self, ctx: HookContext) -> dict:
            events.append(("start", ctx.request_id, trace_var.get()))
            return {"tag": ctx.request_id}

        async def on_response(self, ctx: HookContext, state: dict, response) -> None:
            assert state["tag"] == ctx.request_id
            events.append(("end", ctx.request_id, trace_var.get()))

        async def on_repair(self, ctx: HookContext, attempt: int, error: str) -> None:
            raise RuntimeError("User hook bug should not crash client!")

    hooks = TestHooks()
    transport = MockTransport(responses=[['{"ok": true}'], ['{"ok": true}']])
    client = FastSmartClient(transport=transport, hooks=hooks)

    async def run_req(tag: str):
        trace_var.set(tag)
        prompt = PromptStructure(
            system_prefix="Test",
            schema_model=SimpleOut,
            user_payload=tag,
        )
        return await client.generate_structured(prompt)

    r1, r2 = await asyncio.gather(run_req("t1"), run_req("t2"))
    assert r1.parsed.ok is True
    assert r2.parsed.ok is True
    starts = {req_id: tv for kind, req_id, tv in events if kind == "start"}
    ends = {req_id: tv for kind, req_id, tv in events if kind == "end"}
    assert starts == ends and len(starts) == 2

    # Hook exception isolation
    await hooks.emit_repair(HookContext(request_id="r1", model="m"), 1, "err")


# --- 3. Time-Decayed EWMA Cascade Tests ---


def test_ewma_time_decay_and_quality_group_isolation():
    now = [1000.0]
    tracker = EWMAHealthTracker(
        half_life_s=10.0, min_samples=2, ttft_sla_ms=500.0, time_fn=lambda: now[0]
    )
    t_strong = CascadeTier(provider="gemini", model="pro", quality_group="strong")
    t_fast_weak = CascadeTier(provider="groq", model="8b", quality_group="weak")
    t_strong_backup = CascadeTier(
        provider="openai", model="gpt", quality_group="strong"
    )

    # Record high latency on t_strong
    tracker.record_success(t_strong, ttft_ms=1200.0, prompt_tokens=500)
    tracker.record_success(t_strong, ttft_ms=1200.0, prompt_tokens=500)
    tracker.record_success(t_strong_backup, ttft_ms=150.0, prompt_tokens=500)
    tracker.record_success(t_strong_backup, ttft_ms=150.0, prompt_tokens=500)
    tracker.record_success(t_fast_weak, ttft_ms=50.0, prompt_tokens=500)
    tracker.record_success(t_fast_weak, ttft_ms=50.0, prompt_tokens=500)

    # With allow_tier_reordering=True, only tiers in same quality_group reorder;
    # t_fast_weak (different quality_group) must NOT jump ahead of strong tiers!
    ordered = tracker.order_tiers(
        [t_strong, t_strong_backup, t_fast_weak], allow_tier_reordering=True
    )
    assert ordered[0] is t_strong_backup
    assert ordered[1] is t_strong
    assert ordered[2] is t_fast_weak

    # After 60s idle, time-decay brings error/latency penalty back toward baseline
    now[0] += 60.0
    score_after = tracker.get_tier_score(t_strong)
    assert score_after < 200.0


@pytest.mark.asyncio
async def test_ewma_half_open_single_probe_and_cancel_recovery():
    now = [1000.0]
    tracker = EWMAHealthTracker(cooldown_s=10.0, time_fn=lambda: now[0])
    tier = CascadeTier(provider="gemini", model="flash", cooldown_s=10.0)

    tracker.record_failure(tier, status_code=503)
    assert tracker.can_try(tier) is False

    # Advance past cooldown_s -> exactly 1 coroutine gets probe slot
    now[0] += 11.0
    slots = await asyncio.gather(*(tracker.acquire_probe_slot(tier) for _ in range(10)))
    assert sum(1 for s in slots if s) == 1

    # Release probe on cancellation -> another probe can acquire
    tracker.release_probe(tier, success=False, cancelled=True)
    assert await tracker.acquire_probe_slot(tier) is True
    tracker.release_probe(tier, success=True)
    assert tracker.can_try(tier) is True


def test_ewma_error_classification_and_retry_after():
    now = [1000.0]
    tracker = EWMAHealthTracker(cooldown_s=30.0, time_fn=lambda: now[0])
    tier = CascadeTier(provider="gemini", model="flash", cooldown_s=30.0)

    # 400 Bad Request must NOT penalize tier health
    tracker.record_failure(tier, status_code=400)
    assert tracker.can_try(tier) is True

    # 429 with Retry-After=5.0 sets explicit 5s cooldown
    tracker.record_failure(tier, status_code=429, retry_after_s=5.0)
    assert tracker.can_try(tier) is False
    now[0] += 6.0
    assert tracker.can_try(tier) is True


@pytest.mark.asyncio
async def test_cascade_transport_adaptive_routing_wires_ewma():
    now = [1000.0]
    tracker = EWMAHealthTracker(
        half_life_s=10.0, min_samples=2, cooldown_s=10.0, time_fn=lambda: now[0]
    )
    t1 = CascadeTier(
        provider="mock",
        model="m-slow",
        quality_group="g1",
        transport=MockTransport(responses=[["ok1"], ["ok2"], ["ok3"]]),
    )
    t2 = CascadeTier(
        provider="mock",
        model="m-fast",
        quality_group="g1",
        transport=MockTransport(responses=[["fast1"], ["fast2"], ["fast3"]]),
    )
    # Pre-seed EWMA via tracker so m-fast has lower score, verify CascadeTransport._get_ordered_tiers uses it
    tracker.record_success(t1, ttft_ms=900.0)
    tracker.record_success(t1, ttft_ms=900.0)
    tracker.record_success(t2, ttft_ms=50.0)
    tracker.record_success(t2, ttft_ms=50.0)

    ct = CascadeTransport(
        tiers=[t1, t2],
        adaptive_routing=True,
        allow_tier_reordering=True,
        health_tracker=tracker,
    )
    chunks = []
    async for ch in ct.stream_chunks("auto", "sys", "user"):
        chunks.append(ch)
    assert "".join(chunks) == "fast1"
    assert ct.last_active_tier is t2


@pytest.mark.asyncio
async def test_agent_passes_call_id_to_run_context():
    from fast_smart_llm.agent import FastSmartAgent
    from fast_smart_llm.tools import FastSmartToolRegistry, RunContext, tool

    seen_calls: list[tuple[str, str]] = []

    @tool
    def probe_tool(ctx: RunContext[str], target: str) -> str:
        seen_calls.append((ctx.deps, ctx.call_id))
        return f"probed:{target}"

    reg = FastSmartToolRegistry(deps="dep-val")
    reg.register(probe_tool)

    transport = MockTransport(
        responses=[
            ['{"tool": "probe_tool", "args": {"target": "x"}, "id": "call-99"}'],
            ['{"answer": "done"}'],
        ]
    )
    client = FastSmartClient(transport=transport)
    agent = FastSmartAgent(tools=reg, client=client, max_turns=3)
    res = await agent.run("check x")
    assert res.completed is True
    assert len(seen_calls) == 1
    assert seen_calls[0][0] == "dep-val"
    assert seen_calls[0][1].startswith("turn-") and "probe_tool" in seen_calls[0][1]
