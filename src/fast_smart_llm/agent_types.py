"""Core result dataclasses, metrics tracker, and coroutine bridge for FastSmartAgent."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional


def _run_coroutine_sync(coro: Any) -> Any:
    """Safely executes an async coroutine from synchronous contexts."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is not None and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(lambda: asyncio.run(coro)).result()
    return asyncio.run(coro)


@dataclass
class AgentStepResult:
    """Outcome of a single agent step."""

    content: str
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    tool_results: List[Dict[str, Any]] = field(default_factory=list)
    thinking_budget: int = 0
    done: bool = False
    error: Optional[str] = None


@dataclass
class AgentSessionMetrics:
    """Comprehensive telemetry tracking multi-turn agent execution metrics."""

    total_turns: int = 0
    total_tool_calls: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    thinking_tokens: int = 0
    gate_interventions: int = 0
    ttft_history: List[float] = field(default_factory=list)
    turn_latencies: List[float] = field(default_factory=list)
    cached_tokens_history: List[int] = field(default_factory=list)
    tool_execution_times: Dict[str, List[float]] = field(default_factory=dict)
    start_time: float = field(default_factory=time.perf_counter)
    total_elapsed_s: float = 0.0

    @property
    def avg_ttft_ms(self) -> float:
        """Average Time to First Token in milliseconds across all turns."""
        if not self.ttft_history:
            return 0.0
        return sum(self.ttft_history) / len(self.ttft_history)

    @property
    def cache_hit_rate_pct(self) -> float:
        """Estimated Radix Prefix cache hit rate percentage."""
        if self.total_turns == 0:
            return 0.0
        hits = 0
        for i, ttft in enumerate(self.ttft_history):
            c_tok = (
                self.cached_tokens_history[i]
                if i < len(self.cached_tokens_history)
                else 0
            )
            if c_tok > 0 or (0.0 < ttft < 600.0):
                hits += 1
        if self.cached_tokens > 0 and hits == 0:
            hits = 1
        return round((hits / self.total_turns) * 100.0, 1)

    def record_turn(
        self,
        ttft_ms: float,
        latency_s: float,
        tokens: int = 0,
        cached_tokens: int = 0,
        thinking_tokens: int = 0,
    ) -> None:
        """Records telemetry for an LLM generation turn."""
        self.total_turns += 1
        self.ttft_history.append(ttft_ms)
        self.turn_latencies.append(latency_s)
        self.cached_tokens_history.append(cached_tokens)
        self.total_tokens += tokens
        self.cached_tokens += cached_tokens
        self.thinking_tokens += thinking_tokens

    def record_tool_call(
        self,
        tool_name: str,
        duration_ms: float,
        gate_blocked: bool = False,
    ) -> None:
        """Records execution telemetry for a tool call."""
        self.total_tool_calls += 1
        if tool_name not in self.tool_execution_times:
            self.tool_execution_times[tool_name] = []
        self.tool_execution_times[tool_name].append(duration_ms)
        if gate_blocked:
            self.gate_interventions += 1

    def record_gate_intervention(self) -> None:
        """Records a Zero-Token Reality Gate in-flight interception."""
        self.gate_interventions += 1

    def to_dict(self) -> Dict[str, Any]:
        """Serializes session metrics into a diagnostic dictionary."""
        return {
            "total_turns": self.total_turns,
            "total_tool_calls": self.total_tool_calls,
            "total_tokens": self.total_tokens,
            "cached_tokens": self.cached_tokens,
            "thinking_tokens": self.thinking_tokens,
            "gate_interventions": self.gate_interventions,
            "avg_ttft_ms": round(self.avg_ttft_ms, 2),
            "cache_hit_rate_pct": self.cache_hit_rate_pct,
            "total_elapsed_s": round(self.total_elapsed_s, 2),
            "tool_execution_times": {
                k: [round(x, 2) for x in v]
                for k, v in self.tool_execution_times.items()
            },
        }


@dataclass
class AgentRunResult:
    """Outcome of a complete multi-turn agent execution run."""

    content: str
    history: List[Dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    completed: bool = False
    metrics: AgentSessionMetrics = field(default_factory=lambda: AgentSessionMetrics())
    error: Optional[str] = None
