"""Single-turn execution step and tool-dispatch pipeline for FastSmartAgent."""
from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from .agent_types import AgentStepResult
from .scrubber import sanitize_cjk_leaks, scrub_secrets
from .tools import ToolTier

if TYPE_CHECKING:
    from .agent import FastSmartAgent

logger = logging.getLogger(__name__)


def _record_tool_outcome(
    agent: FastSmartAgent,
    step_tool_results: List[Dict[str, Any]],
    *,
    tool_name: str,
    content: str,
    is_error: bool,
    gate_intercepted: bool,
    elapsed_ms: float,
) -> None:
    agent.history.append(
        {
            "role": "tool",
            "tool_name": tool_name,
            "content": content,
            "is_error": is_error,
            "gate_intercepted": gate_intercepted,
        }
    )
    step_tool_results.append(
        {
            "tool": tool_name,
            "content": content,
            "is_error": is_error,
            "gate_intercepted": gate_intercepted,
            "elapsed_ms": elapsed_ms,
        }
    )


def _select_candidate_models(agent: FastSmartAgent, model_to_use: str) -> List[str]:
    if hasattr(agent.client.transport, "tiers") or getattr(agent.client, "tiers", None):
        return [model_to_use]
    candidate_models = (
        [model_to_use]
        + list(agent.fallback_models)
        + list(getattr(agent.client, "fallback_models", []) or [])
    )
    return list(dict.fromkeys(candidate_models))


async def _stream_with_fallback(
    agent: FastSmartAgent,
    models_to_try: List[str],
    frozen_system_prefix: str,
    user_payload: str,
    budget: int,
) -> Tuple[bool, str, float, float, int, Optional[Exception]]:
    last_exc: Optional[Exception] = None
    for candidate_model in models_to_try:
        try:
            (
                raw_text,
                ttft_ms,
                total_lat,
                _,
                token_count,
                _,
            ) = await agent.client.stream_collected(
                model=candidate_model,
                system_prefix=frozen_system_prefix,
                user_prompt=user_payload,
                thinking_budget=budget,
                tools=(agent.registry if len(agent.registry) > 0 else None),
            )
            return True, raw_text, ttft_ms, total_lat, token_count, None
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "Agent step generation attempt with model '%s' failed: %s",
                candidate_model,
                exc,
            )
            if hasattr(agent.client.transport, "tiers"):
                break
    return False, "", 0.0, 0.0, 0, last_exc


async def _dispatch_tool_calls(
    agent: FastSmartAgent, calls: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], bool]:
    step_tool_results: List[Dict[str, Any]] = []
    turn_has_failure = False

    for call in calls:
        t_name = call.get("tool", "")
        t_args = call.get("args", {})

        tool_obj = agent.registry.get_tool(t_name)
        if tool_obj is None:
            err_msg = (
                f"ToolPreFlightError: Tool '{t_name}' is not registered. "
                f"Available tools: {[t.name for t in agent.registry.list_tools()]}"
            )
            _record_tool_outcome(
                agent,
                step_tool_results,
                tool_name=t_name,
                content=err_msg,
                is_error=True,
                gate_intercepted=False,
                elapsed_ms=0.0,
            )
            turn_has_failure = True
            continue

        val_result = agent.tool_gate.validate_tool_call(t_name, t_args)
        if not val_result.is_valid:
            agent.metrics.record_gate_intervention()
            turn_has_failure = True
            feedback = agent.tool_gate.generate_synthetic_feedback(val_result)
            _record_tool_outcome(
                agent,
                step_tool_results,
                tool_name=t_name,
                content=feedback,
                is_error=True,
                gate_intercepted=True,
                elapsed_ms=val_result.elapsed_ms,
            )
            agent.budget_router.record_step(ToolTier.PROBE)
            continue

        t_exec_start = time.perf_counter()
        try:
            raw_output = await agent.registry.aexecute_with_context(
                t_name,
                call_id=call.get("id") or f"turn-{len(agent.history)}-{t_name}",
                attempt=1,
                **t_args,
            )
            exec_ms = (time.perf_counter() - t_exec_start) * 1000.0
            agent.metrics.record_tool_call(
                t_name, duration_ms=exec_ms, gate_blocked=False
            )
            sanitized_output = agent.sanitizer.sanitize(raw_output)
            _record_tool_outcome(
                agent,
                step_tool_results,
                tool_name=t_name,
                content=sanitized_output,
                is_error=False,
                gate_intercepted=False,
                elapsed_ms=exec_ms,
            )
            agent.budget_router.record_step(tool_obj.tier)
        except Exception as exc:
            exec_ms = (time.perf_counter() - t_exec_start) * 1000.0
            turn_has_failure = True
            _record_tool_outcome(
                agent,
                step_tool_results,
                tool_name=t_name,
                content=f"ToolExecutionError in '{t_name}': {str(exc)}",
                is_error=True,
                gate_intercepted=False,
                elapsed_ms=exec_ms,
            )

    return step_tool_results, turn_has_failure


async def execute_agent_step(
    agent: FastSmartAgent,
    user_input: Optional[str] = None,
    target: Optional[Any] = None,
    thinking_budget: Optional[int] = None,
) -> AgentStepResult:
    """Executes a single step in the agent execution loop."""
    if agent.start_time == 0.0:
        agent.start_time = time.perf_counter()
        agent.metrics.start_time = agent.start_time

    if agent.is_terminated:
        return AgentStepResult(
            content="",
            thinking_budget=0,
            done=True,
            error="Agent is already terminated.",
        )

    elapsed = time.perf_counter() - agent.start_time
    if elapsed > agent.timeout_s:
        agent.is_terminated = True
        return AgentStepResult(
            content="",
            thinking_budget=0,
            done=True,
            error=f"Timeout SLA exceeded ({elapsed:.2f}s > {agent.timeout_s}s).",
        )

    if agent.turn_count >= agent.max_turns:
        agent.is_terminated = True
        return AgentStepResult(
            content="",
            thinking_budget=0,
            done=True,
            error=f"Max turns ({agent.max_turns}) reached.",
        )

    if user_input:
        agent.history.append({"role": "user", "content": user_input})

    is_repair = agent.consecutive_failures > 0
    budget = (
        thinking_budget
        if thinking_budget is not None
        else agent.budget_router.route_budget(
            target=target or user_input, is_repair=is_repair
        )
    )
    model_to_use = agent.budget_router.route_model(
        target=target or user_input, default_model=agent.primary_model
    )

    frozen_system_prefix = agent.get_frozen_prefix()
    if getattr(agent.client, "enable_scrubber", True):
        frozen_system_prefix = scrub_secrets(frozen_system_prefix)
    agent.auditor.check_or_raise(frozen_system_prefix, strict=agent.strict_prefix_check)

    user_payload = agent._format_history_payload()
    if getattr(agent.client, "enable_scrubber", True):
        user_payload = scrub_secrets(user_payload)

    models_to_try = _select_candidate_models(agent, model_to_use)
    (
        ok,
        raw_text,
        ttft_ms,
        total_lat,
        token_count,
        last_exc,
    ) = await _stream_with_fallback(
        agent, models_to_try, frozen_system_prefix, user_payload, budget
    )

    if not ok:
        exc = last_exc or RuntimeError("All models failed execution.")
        agent.consecutive_failures += 1
        agent.turn_count += 1
        logger.error("Agent step generation failed: %s", exc, exc_info=True)
        agent.metrics.total_elapsed_s = time.perf_counter() - agent.start_time
        if agent.consecutive_failures >= agent.max_consecutive_failures:
            agent.is_terminated = True
            return AgentStepResult(
                content="",
                thinking_budget=budget,
                done=True,
                error=f"Exceeded max consecutive failures ({agent.max_consecutive_failures}) due to LLM error: {exc}",
            )
        return AgentStepResult(
            content="",
            thinking_budget=budget,
            done=False,
            error=f"LLMGenerationError: {str(exc)}",
        )

    if getattr(agent.client, "sanitize_cjk", False):
        raw_text = sanitize_cjk_leaks(raw_text)

    thinking_tokens = getattr(agent.client.transport, "last_thinking_tokens", 0)
    cached_tokens = getattr(agent.client.transport, "last_cached_tokens", 0)
    reported_tokens = (
        getattr(agent.client.transport, "last_total_tokens", 0) or token_count
    )
    agent.metrics.record_turn(
        ttft_ms=ttft_ms,
        latency_s=total_lat,
        tokens=reported_tokens,
        cached_tokens=cached_tokens,
        thinking_tokens=thinking_tokens,
    )
    agent.turn_count += 1

    calls = agent.parse_tool_calls(raw_text)
    agent.history.append(
        {"role": "assistant", "content": raw_text, "tool_calls": calls}
    )

    if not calls:
        agent.is_terminated = True
        agent.metrics.total_elapsed_s = time.perf_counter() - agent.start_time
        return AgentStepResult(
            content=raw_text,
            thinking_budget=budget,
            done=True,
        )

    step_tool_results, turn_has_failure = await _dispatch_tool_calls(agent, calls)
    agent.consecutive_failures = (
        agent.consecutive_failures + 1 if turn_has_failure else 0
    )
    agent.metrics.total_elapsed_s = time.perf_counter() - agent.start_time

    if agent.consecutive_failures >= agent.max_consecutive_failures:
        agent.is_terminated = True
        return AgentStepResult(
            content=raw_text,
            tool_calls=calls,
            tool_results=step_tool_results,
            thinking_budget=budget,
            done=True,
            error=(
                f"Exceeded max consecutive failures ({agent.max_consecutive_failures}). "
                "Terminating agent loop gracefully."
            ),
        )

    return AgentStepResult(
        content=raw_text,
        tool_calls=calls,
        tool_results=step_tool_results,
        thinking_budget=budget,
        done=False,
    )
