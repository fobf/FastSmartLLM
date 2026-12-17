"""Agentic Execution Loop, Prefix Freezing & Thinking Router for FastSmartLLM (Phase 3).

Provides:
- FastSmartAgent: Multi-turn agent execution loop with in-flight Zero-Token Gate interception,
  prefix determinism, and execution safeguards (max_turns, timeout SLA, consecutive failure guard).
- ToolOutputSanitizer: Strips volatile timestamps, progress bars, and UUIDs to preserve Radix
  prefix cache hits, and compresses verbose tool outputs into structured virtual scratch pointers.
- ThinkingBudgetRouter: Dynamic differential thinking budget adjustment (PROBE=0, ACTION=1024).
- AgentSessionMetrics: Comprehensive telemetry tracking turns, tokens, TTFT, and gate interventions.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from .agent_guards import (
    ThinkingBudgetRouter as ThinkingBudgetRouter,
    ToolOutputSanitizer as ToolOutputSanitizer,
)
from .agent_parser import (
    MAX_JSON_DEPTH,
    check_json_depth,
    extract_balanced_json_candidates,
    normalize_call_data,
    normalize_single_quoted_json,
    parse_dict_or_json,
    parse_tool_calls as _parse_tool_calls,
    strict_json_loads,
)
from .agent_step import execute_agent_step
from .agent_types import (
    AgentRunResult as AgentRunResult,
    AgentSessionMetrics as AgentSessionMetrics,
    AgentStepResult as AgentStepResult,
    _run_coroutine_sync as _run_coroutine_sync,
)
from .client import FastSmartClient
from .prefix_guard import PrefixCacheAuditor
from .tool_gate import ZeroTokenToolGate
from .tools import FastSmartToolRegistry, Tool


class FastSmartAgent:
    """Multi-turn high-throughput agent execution loop with Zero-Token Gate interception."""

    MAX_JSON_DEPTH: int = MAX_JSON_DEPTH

    def __init__(
        self,
        tools: Optional[
            Union[FastSmartToolRegistry, Sequence[Union[Tool, Callable]]]
        ] = None,
        tool_gate: Optional[ZeroTokenToolGate] = None,
        client: Optional[FastSmartClient] = None,
        sanitizer: Optional[ToolOutputSanitizer] = None,
        budget_router: Optional[ThinkingBudgetRouter] = None,
        system_prompt: str = "You are a precise, autonomous problem-solving agent.",
        primary_model: str = "gemini-4-hydrogen",
        fallback_models: Optional[List[str]] = None,
        max_turns: int = 10,
        timeout_s: float = 60.0,
        max_consecutive_failures: int = 3,
        workspace_root: Optional[Union[str, Path]] = None,
        strict_prefix_check: bool = False,
    ) -> None:
        if isinstance(tools, FastSmartToolRegistry):
            self.registry = tools
        else:
            self.registry = FastSmartToolRegistry()
            if tools is not None:
                for t in tools:
                    self.registry.register(t)

        if tool_gate is not None:
            self.tool_gate = tool_gate
        elif self.registry.tool_gate is not None:
            self.tool_gate = self.registry.tool_gate
        else:
            self.tool_gate = ZeroTokenToolGate(workspace_root=workspace_root)

        self.registry.tool_gate = self.tool_gate

        self.client = client or FastSmartClient(primary_model=primary_model)
        self.sanitizer = sanitizer or ToolOutputSanitizer()
        self.budget_router = budget_router or ThinkingBudgetRouter()
        self.auditor = getattr(self.client, "auditor", None) or PrefixCacheAuditor(
            strict=strict_prefix_check
        )
        self.strict_prefix_check = strict_prefix_check
        self.system_prompt = system_prompt
        self.primary_model = primary_model
        self.fallback_models = (
            list(fallback_models)
            if fallback_models is not None
            else ["gemini-flash-lite-latest"]
        )
        self.max_turns = max_turns
        self.timeout_s = timeout_s
        self.max_consecutive_failures = max_consecutive_failures
        self.workspace_root = (
            Path(workspace_root).resolve()
            if workspace_root
            else getattr(self.tool_gate, "workspace_root", None)
        )
        if (
            self.workspace_root
            and getattr(self.tool_gate, "workspace_root", None) is None
        ):
            self.tool_gate.workspace_root = self.workspace_root

        self.history: List[Dict[str, Any]] = []
        self.metrics = AgentSessionMetrics()
        self.turn_count: int = 0
        self.consecutive_failures: int = 0
        self.is_terminated: bool = False
        self.start_time: float = 0.0

    def reset(self) -> None:
        """Resets the agent's conversation history, turn counter, and metrics."""
        self.history.clear()
        self.metrics = AgentSessionMetrics()
        self.turn_count = 0
        self.consecutive_failures = 0
        self.is_terminated = False
        self.start_time = 0.0
        self.sanitizer.clear_scratch()
        self.budget_router.reset()

    def get_frozen_prefix(self) -> str:
        """Constructs deterministic static system prefix containing system rules and tool specs."""
        parts = [self.system_prompt.strip()]
        if len(self.registry) > 0:
            parts.append(self.registry.export_frozen_prefix())
        return "\n\n".join(parts)

    @staticmethod
    def _check_json_depth(raw: str, max_depth: int = MAX_JSON_DEPTH) -> None:
        check_json_depth(raw, max_depth=max_depth)

    @staticmethod
    def _normalize_single_quoted_json(raw: str) -> str:
        return normalize_single_quoted_json(raw)

    @classmethod
    def _strict_json_loads(cls, raw: str, max_depth: Optional[int] = None) -> Any:
        limit = cls.MAX_JSON_DEPTH if max_depth is None else max_depth
        return strict_json_loads(raw, max_depth=limit)

    @classmethod
    def _parse_dict_or_json(cls, val: Any) -> Dict[str, Any]:
        return parse_dict_or_json(val)

    @staticmethod
    def _extract_balanced_json_candidates(text: str) -> List[str]:
        return extract_balanced_json_candidates(text)

    def parse_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """Extracts tool calls from LLM response text across JSON blocks, Markdown, and native structures."""
        return _parse_tool_calls(text)

    def _normalize_call_data(self, data: Any) -> List[Dict[str, Any]]:
        return normalize_call_data(data)

    def _format_history_payload(self) -> str:
        """Formats multi-turn conversation history into deterministic prompt payload."""
        parts: List[str] = []
        for item in self.history:
            role = item.get("role", "")
            content = item.get("content", "")
            if role == "user":
                parts.append(f"User: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
            elif role == "tool":
                t_name = item.get("tool_name", "unknown")
                is_err = item.get("is_error", False)
                status = "ERROR" if is_err else "SUCCESS"
                parts.append(f"[Tool Result: {t_name} ({status})]\n{content}")
        return "\n\n".join(parts)

    async def step(
        self,
        user_input: Optional[str] = None,
        target: Optional[Any] = None,
        thinking_budget: Optional[int] = None,
    ) -> AgentStepResult:
        """Executes a single step in the agent execution loop."""
        return await execute_agent_step(
            self,
            user_input=user_input,
            target=target,
            thinking_budget=thinking_budget,
        )

    def step_sync(
        self,
        user_input: Optional[str] = None,
        target: Optional[Any] = None,
        thinking_budget: Optional[int] = None,
    ) -> AgentStepResult:
        """Synchronous wrapper for step()."""
        return _run_coroutine_sync(
            self.step(
                user_input=user_input,
                target=target,
                thinking_budget=thinking_budget,
            )
        )

    async def run(self, user_prompt: str) -> AgentRunResult:
        """Runs the multi-turn agent execution loop to task completion."""
        self.reset()
        self.start_time = time.perf_counter()
        self.metrics.start_time = self.start_time

        first_step, last_content, last_error = True, "", None
        step_res: Optional[AgentStepResult] = None
        while not self.is_terminated and self.turn_count < self.max_turns:
            inp = user_prompt if first_step else None
            first_step = False
            step_res = await self.step(inp)
            last_content = step_res.content
            last_error = step_res.error if step_res.error else None
            if step_res.done:
                break
        if not self.is_terminated and self.turn_count >= self.max_turns:
            self.is_terminated = True
            last_error = f"Max turns ({self.max_turns}) reached."

        self.metrics.total_elapsed_s = time.perf_counter() - self.start_time
        completed = (
            (last_error is None)
            and self.is_terminated
            and (step_res is not None)
            and step_res.done
            and not step_res.tool_calls
        )

        return AgentRunResult(
            content=last_content,
            history=list(self.history),
            turns=self.turn_count,
            completed=completed,
            metrics=self.metrics,
            error=last_error,
        )

    def run_sync(self, user_prompt: str) -> AgentRunResult:
        """Synchronous wrapper for run()."""
        return _run_coroutine_sync(self.run(user_prompt))
