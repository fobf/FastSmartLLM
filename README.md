# ⚡ FastSmartLLM

**High-throughput async LLM client with Radix Prefix Caching, server-side constrained decoding, EWMA cascade failover, and a zero-token local validation gate.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/fobf/FastSmartLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/fobf/FastSmartLLM/actions/workflows/ci.yml)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

---

## 💡 Why FastSmartLLM?

Most LLM wrappers focus on either schema retries (`instructor`), unified gateway proxies (`litellm`), or full agent frameworks (`pydantic-ai`). **FastSmartLLM** focuses on **minimal-dependency runtime efficiency and determinism** (`pydantic` + `aiohttp` only):

- **Prefix-cache-first design (`PromptStructure` + `PrefixCacheAuditor`):** Prevents accidental cache busting by strictly separating immutable instructions/schemas from dynamic payloads and rejecting leaked timestamps/IDs before hitting the network.
- **Fast local repair before re-prompting:** Uses SAP-lite ($O(N)$ string-aware JSON repair) and `ZeroTokenValidator` locally before spending tokens on a single targeted repair pass.
- **Direct SSE transports + EWMA cascade:** Streams Gemini & OpenAI-compatible SSE endpoints natively with time-decayed health tracking and automatic failover.
- **Pre-flight tool safety (`ZeroTokenToolGate`):** Intercepts unsafe file paths or invalid Python/JSON/YAML edits in-flight before mutating files or spending another turn.

---

## 🚀 Key Architectural Features

1. **Radix Prefix Caching Layout**:
   - Strictly separates static system instructions, frozen tool definitions, and schema definitions from dynamic user payloads so provider prompt caching (Gemini / OpenAI) stays aligned across turns.
2. **`PrefixCacheAuditor` Guard**:
   - Scans static prefixes for dynamic variable leaks (e.g., timestamps, `{user_id}`, UUIDs) before dispatching to the network, preventing cache thrashing.
3. **Server-Side Constrained Decoding**:
   - Automatic translation of Pydantic models to Gemini v1beta OpenAPI schemas (`responseSchema`) and OpenAI Strict mode (`json_schema`).
   - Recursively normalizes `$defs`, handles multi-type unions (`Union[int, str]`), Enums, and enforces `additionalProperties: false`.
4. **Thinking Budget Capping**:
   - Configurable `thinking_budget` (default `0`) for fast-path inference with clean streaming filtering of reasoning chunks (`thought: true`).
5. **Zero-Token CPU Validation Gate**:
   - Validates generated JSON and tool calls locally using Pydantic validators, AST checks, and `VirtualShadowBuffer` before accepting results.
6. **1-Cycle Surgical Self-Repair & Circuit Breaker**:
   - If an output violates schema or validation constraints, performs 1 targeted repair pass with error context.
   - Built-in Fast-Fail (with jitter) on HTTP 429/503 before cascading to fallback models.
7. **Per-Call Telemetry**:
   - Records Time-To-First-Token (`ttft_ms`), total latency (`total_latency_s`), tokens/sec (`tokens_per_second`), and inter-token latency (`inter_token_latency_ms`).
8. **SAP-lite & `validation_context`**:
   - Standard `json.loads()` fast-path with $O(N)$ string-aware JSON repair fallback (`repaired_locally`) and dynamic Pydantic `context` validation without mutating the frozen prefix.
9. **Typed `RunContext[Deps]`**:
   - Dependency injection for tools (`FastSmartToolRegistry(..., deps=...)`) excluded from frozen LLM schemas and docstrings.
10. **Session Budget Guard, Lifecycle Hooks & EWMA Cascade**:
    - Pre-call cost reservation (`SessionBudgetGuard`), coroutine-safe `LifecycleHooks`, and time-decayed `EWMAHealthTracker` adaptive failover.
11. **Incremental Partial Streaming & Optional OTel GenAI**:
    - `client.stream_partial()` with $O(N)$ JSON closing (`close_partial_json`), `model_construct`-based `PartialChunk[T]` interim models, and strict final `validation_context` checks.
    - `create_otel_hooks()` (`pip install "fast-smart-llm[otel]"`) built on `LifecycleHooks` with GenAI semantic conventions (seconds) and `capture_content=False` privacy default.

---

## 📦 Installation

Install directly from GitHub (PyPI distribution planned after initial public release stabilization):

```bash
pip install git+https://github.com/fobf/FastSmartLLM.git
```

Optional extras (`server`, `otel`):

```bash
pip install "fast-smart-llm[server,otel] @ git+https://github.com/fobf/FastSmartLLM.git"
```

Or install in editable mode for local development:

```bash
git clone https://github.com/fobf/FastSmartLLM.git
cd FastSmartLLM
pip install -e ".[dev,server,otel]"
```

---

## ⚡ Quickstart

```python
import asyncio
import os
from pydantic import BaseModel, Field
from fast_smart_llm import FastSmartClient, PromptStructure

# 1. Define your data contract
class LessonSummary(BaseModel):
    topic: str = Field(description="Main topic discussed")
    key_vocabulary: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)

# 2. Construct the prompt with frozen static prefix
prompt = PromptStructure(
    system_prefix="You are an expert educational analyst. Extract concise summaries.",
    schema_model=LessonSummary,
    user_payload="Transcript: Today we covered photosynthesis, chloroplasts, and cellular energy.",
    thinking_budget=0,
    strict_prefix_check=True,  # Audit static prefix against variable leakage
)

# 3. Execute (falls back to MockTransport automatically if api_key is None)
async def main():
    client = FastSmartClient(
        api_key=os.getenv("GEMINI_API_KEY"),
        primary_model="gemini-4-hydrogen",
        fallback_models=["gemini-flash-lite-latest", "gemini-3.1-flash-lite-preview"],
    )

    async with client:
        response = await client.generate_structured(prompt)

    print(f"Model used:     {response.model_used}")
    print(f"TTFT:           {response.ttft_ms:.1f} ms")
    print(f"Total Latency:  {response.total_latency_s:.2f} s")
    print(f"Throughput:     {response.tokens_per_second:.1f} tokens/s")
    print(f"Parsed Content: {response.parsed}")

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 🛡️ Prefix Cache Auditor

Ensure dynamic variables (like runtime timestamps or session IDs) never pollute your static prefix:

```python
from fast_smart_llm import PrefixCacheAuditor, PrefixCacheViolationError

auditor = PrefixCacheAuditor(strict=True)

# Safe: clean prompt
auditor.check_or_raise("You are a helpful assistant. Output format: YYYY-MM-DD.")

# Raises PrefixCacheViolationError: dynamic variable detected!
try:
    auditor.check_or_raise("Current time is 2026-11-22T14:30:00Z. Answer the user.")
except PrefixCacheViolationError as e:
    print(f"Busted: {e}")
```

---

## 🧪 Testing & Linting

Run the test suite and linter locally:

```bash
ruff check .
pytest tests/ --cov=src
```

---

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.
