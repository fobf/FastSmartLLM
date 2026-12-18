# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.4.1] - 2026-12-18

### Changed
- Refreshed PyPI package metadata and README so the PyPI project page documents `pip install fast-smart-llm` (instead of the pre-release GitHub install instructions).
- Aligned the release tag with current `master`: SPDX license expression, PyPI Trusted Publisher workflow, and updated GitHub Actions.
- Replaced a generic `C:/Projects/...` test fixture path with a neutral temporary path.

## [2.4.0] - 2026-12-17

### Added
- **SAP-lite & `validation_context`:** Fast-path `json.loads()` with $O(N)$ string-aware JSON repair fallback (`repaired_locally`) and dynamic Pydantic `context` validation without mutating the frozen prefix.
- **Typed `RunContext[Deps]`:** Dependency injection for tools registered in `FastSmartToolRegistry` while keeping runtime dependencies excluded from LLM tool schemas.
- **Budget & Lifecycle Guards:** Pre-call reservation via `SessionBudgetGuard` (`ModelPricing`, `BudgetExceededError`, `UnknownPricingError`) and coroutine-safe `LifecycleHooks`.
- **EWMA Cascade Failover:** Time-decayed `EWMAHealthTracker` in `CascadeTransport` for adaptive multi-provider routing.
- **Incremental Partial Streaming:** `FastSmartClient.stream_partial()` yielding `PartialChunk[T]` interim objects via $O(N)$ JSON closing and enforcing strict final `validation_context`.
- **OpenTelemetry GenAI Adapter:** Optional `create_otel_hooks()` (`fast-smart-llm[otel]`) following GenAI semantic conventions with `capture_content=False` by default.
- **PEP 561 Typing Support:** Added `py.typed` marker and `pyproject.toml` package-data configuration.
- **Initial Public Release Cleanup:** Updated `requires-python` to `>=3.11`, added `ruff` linting and multi-version CI (`3.11`, `3.12`, `3.13`), and removed internal workspace artifacts.
