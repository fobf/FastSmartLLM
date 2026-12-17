"""Deterministic mock transport for zero-cost unit testing."""
from __future__ import annotations

import asyncio
import threading
from typing import Any, AsyncIterator, Dict, List, Optional

from .transports import StreamContext


class MockTransport:
    """Deterministic mock transport for zero-cost unit testing."""

    def __init__(
        self,
        responses: List[List[str]],
        thinking_tokens: int = 0,
        cached_tokens: int = 0,
    ):
        self._responses = list(responses)
        self.call_history: List[dict] = []
        self._state_lock = threading.Lock()
        self.last_thinking_tokens: int = thinking_tokens
        self.last_cached_tokens: int = cached_tokens
        self.last_total_tokens: int = 0

    async def stream_chunks(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: Optional[dict] = None,
        thinking_budget: Optional[int] = None,
        tools: Optional[List[dict[str, Any]]] = None,
        context: Optional[StreamContext] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        with self._state_lock:
            self.call_history.append(
                {
                    "model": model,
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "response_schema": response_schema,
                    "thinking_budget": thinking_budget,
                    "tools": tools,
                    "messages": messages,
                }
            )
            chunks = self._responses.pop(0) if self._responses else None
        if context is not None:
            context.thinking_tokens = self.last_thinking_tokens
            context.cached_tokens = self.last_cached_tokens
            context.total_tokens = self.last_total_tokens

        if chunks is None:
            yield "{}"
            return

        for chunk in chunks:
            await asyncio.sleep(0.001)  # Minimal non-zero delay for TTFT measurement
            # Filter simulated thinking chunks
            if chunk.startswith("[THOUGHT]") or chunk.startswith("<thought>"):
                delta_t = max(1, len(chunk) // 4)
                if context is not None:
                    context.thinking_tokens += delta_t
                else:
                    self.last_thinking_tokens += delta_t
                continue
            yield chunk
