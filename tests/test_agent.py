"""Comprehensive test suite for FastSmartLLM Phase 3 (Agentic Execution Loop).

Tests:
- ToolOutputSanitizer: volatile timestamp/date/progress bar/UUID stripping,
  output compression (>40 lines, >2000 chars), virtual scratch pointers.
- ThinkingBudgetRouter: dynamic differential thinking budget routing (PROBE=0, ACTION=1024),
  model routing, and Fast-Path 1-cycle repair.
- AgentSessionMetrics: telemetry tracking (turns, tokens, TTFT, cached tokens, interventions).
- FastSmartAgent: multi-turn loop, Zero-Token Gate in-flight interception & recovery,
  execution safeguards (max_turns, timeout SLA, consecutive failures), sync wrappers,
  and prefix cache determinism with PrefixCacheAuditor.
"""
import asyncio
from pathlib import Path
import tempfile
import pytest

from fast_smart_llm import (
    AgentRunResult,
    AgentSessionMetrics,
    AgentStepResult,
    FastSmartAgent,
    FastSmartClient,
    FastSmartToolRegistry,
    MockTransport,
    PrefixCacheAuditor,
    ThinkingBudgetRouter,
    ToolOutputSanitizer,
    ToolTier,
    ZeroTokenToolGate,
    tool,
)


# --- 1. ToolOutputSanitizer Tests ---


def test_sanitizer_strips_volatile_iso_and_rfc_timestamps():
    sanitizer = ToolOutputSanitizer()
    text = (
        "Log started at 2026-11-23T09:12:49+02:00 by worker.\n"
        "Server responded on Mon, 23 Nov 2026 09:12:49 GMT with status 200.\n"
        "Event recorded on 2026-11-23 at 09:12:49.456Z."
    )
    cleaned = sanitizer.sanitize(text)
    assert "2026-11-23T09:12:49+02:00" not in cleaned
    assert "Mon, 23 Nov 2026 09:12:49 GMT" not in cleaned
    assert "2026-11-23" not in cleaned
    assert "[TIMESTAMP]" in cleaned


def test_sanitizer_strips_progress_bars():
    sanitizer = ToolOutputSanitizer()
    text = (
        "Downloading package...\n"
        "12.4MB/45.0MB [====>    ] 27.5% 1.2MB/s eta 00:27\n"
        "100%|██████████| 10/10 [00:01<00:00, 8.5it/s]\n"
        "Done!"
    )
    cleaned = sanitizer.sanitize(text)
    assert "[====>" not in cleaned
    assert "██████████" not in cleaned
    assert "[PROGRESS_BAR]" in cleaned
    assert "Done!" in cleaned


def test_sanitizer_strips_uuids_and_run_ids():
    sanitizer = ToolOutputSanitizer()
    text = (
        "Execution session session_9f8e7d6c5b4a initialized.\n"
        "Assigned task ID: 123e4567-e89b-12d3-a456-426614174000.\n"
        "Worker process run-1a2b3c4d completed."
    )
    cleaned = sanitizer.sanitize(text)
    assert "123e4567-e89b-12d3-a456-426614174000" not in cleaned
    assert "session_9f8e7d6c5b4a" not in cleaned
    assert "run-1a2b3c4d" not in cleaned
    assert "[UUID]" in cleaned
    assert "[RUN_ID]" in cleaned


def test_sanitizer_preserves_short_clean_output():
    sanitizer = ToolOutputSanitizer()
    short_text = "All 5 unit tests passed successfully in 0.45s."
    cleaned = sanitizer.sanitize(short_text)
    assert cleaned == short_text
    assert sanitizer.get_stored_output("ptr_1") is None


def test_sanitizer_truncates_output_exceeding_max_lines():
    sanitizer = ToolOutputSanitizer(max_lines=10, head_lines=3, tail_lines=2)
    lines = [f"Line {i}: data payload content" for i in range(1, 26)]  # 25 lines
    full_text = "\n".join(lines)

    truncated = sanitizer.sanitize(full_text)
    assert "[OUTPUT TRUNCATED: 25 lines" in truncated
    assert "Line 1:" in truncated
    assert "Line 3:" in truncated
    assert "--- [20 lines omitted." in truncated
    assert "Line 24:" in truncated
    assert "Line 25:" in truncated
    assert "ptr_1" in truncated

    # Retrieve full raw text via pointer
    stored = sanitizer.get_stored_output("ptr_1")
    assert stored == full_text
    assert len(stored.splitlines()) == 25


def test_sanitizer_truncates_output_exceeding_max_chars():
    sanitizer = ToolOutputSanitizer(max_lines=50, max_chars=500)
    # 5 lines, but 1500 chars total
    big_line = "A" * 300
    text = "\n".join([big_line] * 5)

    truncated = sanitizer.sanitize(text)
    assert "[OUTPUT TRUNCATED:" in truncated
    assert "characters" in truncated
    assert "ptr_1" in truncated
    assert sanitizer.get_stored_output("ptr_1") == text


def test_sanitizer_clear_scratch():
    sanitizer = ToolOutputSanitizer(max_lines=5)
    _ = sanitizer.sanitize("\n".join(["row"] * 10))
    assert (
        sanitizer.get_stored_output("ptr_1") is not None
    ), "Pointer ptr_1 should exist"

    sanitizer.clear_scratch()
    assert (
        sanitizer.get_stored_output("ptr_1") is None
    ), "Scratch should be empty after clear"


# --- 2. ThinkingBudgetRouter Tests ---


def test_budget_router_probe_vs_action():
    router = ThinkingBudgetRouter(probe_budget=0, action_budget=1024, default_budget=0)

    # ToolTier enum routing
    assert router.route_budget(ToolTier.PROBE) == 0
    assert router.route_budget(ToolTier.ACTION) == 1024

    # Tool instance routing
    @tool(tier=ToolTier.PROBE)
    def inspect_logs() -> str:
        return "log"

    @tool(tier=ToolTier.ACTION)
    def apply_patch() -> str:
        return "done"

    assert router.route_budget(inspect_logs) == 0
    assert router.route_budget(apply_patch) == 1024


def test_budget_router_name_heuristics():
    router = ThinkingBudgetRouter(probe_budget=0, action_budget=1024)

    # Probe heuristics
    assert router.route_budget("read_file") == 0
    assert router.route_budget("list_directory") == 0
    assert router.route_budget("search_symbols") == 0
    assert router.route_budget("check_status") == 0

    # Action heuristics
    assert router.route_budget("write_diff") == 1024
    assert router.route_budget("edit_file") == 1024
    assert router.route_budget("run_command") == 1024
    assert router.route_budget("delete_resource") == 1024


def test_budget_router_fast_path_repair_override():
    router = ThinkingBudgetRouter(probe_budget=0, action_budget=1024)
    # When is_repair=True, budget MUST be 0 (Fast-Path 1-cycle repair)
    assert router.route_budget(ToolTier.ACTION, is_repair=True) == 0
    assert router.route_budget("write_diff", is_repair=True) == 0


def test_budget_router_model_routing():
    router = ThinkingBudgetRouter(
        probe_model="gemini-flash-lite",
        action_model="gemini-flash",
    )
    assert router.route_model(ToolTier.PROBE) == "gemini-flash-lite"
    assert router.route_model(ToolTier.ACTION) == "gemini-flash"
    assert (
        router.route_model(None, default_model="gemini-2.5-flash")
        == "gemini-flash-lite"
    )


# --- 3. AgentSessionMetrics Tests ---


def test_agent_session_metrics_recording():
    metrics = AgentSessionMetrics()
    assert metrics.total_turns == 0
    assert metrics.avg_ttft_ms == 0.0
    assert metrics.cache_hit_rate_pct == 0.0

    # Record turn 1 (cold cache)
    metrics.record_turn(
        ttft_ms=1200.0,
        latency_s=1.8,
        tokens=150,
        cached_tokens=0,
        thinking_tokens=50,
    )
    assert metrics.total_turns == 1
    assert metrics.avg_ttft_ms == 1200.0
    assert metrics.cache_hit_rate_pct == 0.0

    # Record turn 2 (warm cache hit)
    metrics.record_turn(
        ttft_ms=250.0,
        latency_s=0.6,
        tokens=80,
        cached_tokens=400,
        thinking_tokens=0,
    )
    assert metrics.total_turns == 2
    assert metrics.avg_ttft_ms == pytest.approx(725.0)
    assert metrics.cache_hit_rate_pct == pytest.approx(50.0)

    # Record tool calls & gate interventions
    metrics.record_tool_call("read_file", duration_ms=4.5)
    metrics.record_gate_intervention()
    assert metrics.total_tool_calls == 1
    assert metrics.gate_interventions == 1

    summary = metrics.to_dict()
    assert summary["total_turns"] == 2
    assert summary["total_tool_calls"] == 1
    assert summary["gate_interventions"] == 1
    assert summary["cached_tokens"] == 400


# --- 4. FastSmartAgent Multi-Turn & Interception Tests ---


@pytest.mark.asyncio
async def test_agent_single_turn_no_tools_finishes_cleanly():
    mock_transport = MockTransport(responses=[["Hello, I am ready to assist you!"]])
    client = FastSmartClient(transport=mock_transport)
    agent = FastSmartAgent(client=client)

    result = await agent.run("Hi there")
    assert result.completed is True
    assert result.turns == 1
    assert result.content == "Hello, I am ready to assist you!"
    assert result.error is None
    assert len(result.history) == 2  # user + assistant


@pytest.mark.asyncio
async def test_agent_multi_turn_successful_tool_execution():
    registry = FastSmartToolRegistry()

    @registry.register(tier=ToolTier.PROBE)
    def query_balance(account_id: str) -> str:
        """Query account balance."""
        return f"Account {account_id} balance is $4,200.00"

    # Turn 1: Model requests tool call
    # Turn 2: Model sees tool result and answers
    mock_responses = [
        ['{"tool": "query_balance", "args": {"account_id": "ACC-99"}}'],
        ["Your current balance in account ACC-99 is $4,200.00."],
    ]
    mock_transport = MockTransport(responses=mock_responses)
    client = FastSmartClient(transport=mock_transport)

    agent = FastSmartAgent(tools=registry, client=client)
    result = await agent.run("What is my balance for ACC-99?")

    assert result.completed is True
    assert result.turns == 2
    assert "4,200.00" in result.content
    assert result.metrics.total_tool_calls == 1
    assert result.metrics.gate_interventions == 0


@pytest.mark.asyncio
async def test_agent_in_flight_gate_interception_and_recovery():
    """Validates that invalid tool calls are intercepted on local CPU (0 API tokens, 0 disk writes)

    and that the model can recover in 1 cycle using the synthetic feedback.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        target_file = tmp_path / "service.py"
        target_file.write_text(
            "def handle_request():\n    return 'ok'\n", encoding="utf-8"
        )

        gate = ZeroTokenToolGate(workspace_root=tmp_path)
        registry = FastSmartToolRegistry(tool_gate=gate)

        @registry.register(tier=ToolTier.ACTION)
        def write_diff(path: str, target: str, replacement: str) -> str:
            """Applies diff to file."""
            full_path = tmp_path / path
            content = full_path.read_text(encoding="utf-8")
            from fast_smart_llm import VirtualShadowBuffer

            new_content = VirtualShadowBuffer.apply(content, target, replacement)
            full_path.write_text(new_content, encoding="utf-8")
            return "Diff applied successfully."

        # Turn 1: Model tries a bad diff with invalid Python syntax: `return 'ok':`
        # Turn 2: Model receives Zero-Token Gate synthetic diagnostic feedback and repairs in 1 cycle
        # Turn 3: Model summarizes completion
        mock_responses = [
            [
                '```json\n{"tool": "write_diff", "args": {"path": "service.py", "target": "return \'ok\'", "replacement": "return \'ok\':"}}\n```'
            ],
            [
                '```json\n{"tool": "write_diff", "args": {"path": "service.py", "target": "return \'ok\'", "replacement": "return \'success\'"}}\n```'
            ],
            ["The service handler has been updated to return success."],
        ]
        mock_transport = MockTransport(responses=mock_responses)
        client = FastSmartClient(transport=mock_transport)

        agent = FastSmartAgent(
            tools=registry,
            tool_gate=gate,
            client=client,
            workspace_root=tmp_path,
        )

        result = await agent.run("Update return value to success in service.py")

        assert result.completed is True
        assert result.turns == 3
        assert (
            result.metrics.gate_interventions == 1
        ), "Gate must intercept the invalid tool call"
        assert (
            result.metrics.total_tool_calls == 1
        ), "Only 1 valid tool call should have executed physically"

        # Confirm file was modified correctly and never corrupted
        final_code = target_file.read_text(encoding="utf-8")
        assert "return 'success'" in final_code
        assert "return 'ok':" not in final_code


@pytest.mark.asyncio
async def test_agent_path_traversal_in_flight_interception():
    """Validates that directory traversal attempts are blocked by Zero-Token Gate."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        gate = ZeroTokenToolGate(workspace_root=tmp_path)
        registry = FastSmartToolRegistry(tool_gate=gate)

        @registry.register(tier=ToolTier.PROBE)
        def read_file(path: str) -> str:
            return "file_data"

        # Model attempts path traversal escape
        mock_responses = [
            ['{"tool": "read_file", "args": {"path": "../../etc/passwd"}}'],
            ["I cannot read files outside the project root. Aborting."],
        ]
        mock_transport = MockTransport(responses=mock_responses)
        client = FastSmartClient(transport=mock_transport)

        agent = FastSmartAgent(
            tools=registry,
            tool_gate=gate,
            client=client,
            workspace_root=tmp_path,
        )
        result = await agent.run("Read sensitive file")

        assert result.completed is True
        assert result.metrics.gate_interventions == 1
        assert result.metrics.total_tool_calls == 0  # Physical tool never executed!

        # Check that synthetic error was fed back into history
        tool_records = [item for item in result.history if item.get("role") == "tool"]
        assert len(tool_records) == 1
        assert (
            "ZERO-TOKEN REALITY GATE: PRE-FLIGHT REJECTION"
            in tool_records[0]["content"]
        )
        assert "outside allowed workspace root" in tool_records[0]["content"].lower()


@pytest.mark.asyncio
async def test_agent_max_turns_safeguard():
    # Model loops infinitely calling a dummy tool
    registry = FastSmartToolRegistry()

    @registry.register(tier=ToolTier.PROBE)
    def ping() -> str:
        return "pong"

    mock_responses = [['{"tool": "ping", "args": {}}']] * 10
    mock_transport = MockTransport(responses=mock_responses)
    client = FastSmartClient(transport=mock_transport)

    agent = FastSmartAgent(tools=registry, client=client, max_turns=3)
    result = await agent.run("Keep pinging forever")

    assert result.completed is False
    assert result.turns == 3
    assert "Max turns (3) reached" in (result.error or "")


@pytest.mark.asyncio
async def test_agent_consecutive_failures_safeguard():
    registry = FastSmartToolRegistry()

    # Model repeatedly requests a non-existent tool
    mock_responses = [
        ['{"tool": "ghost_tool", "args": {}}'],
        ['{"tool": "ghost_tool", "args": {}}'],
        ['{"tool": "ghost_tool", "args": {}}'],
    ]
    mock_transport = MockTransport(responses=mock_responses)
    client = FastSmartClient(transport=mock_transport)

    agent = FastSmartAgent(tools=registry, client=client, max_consecutive_failures=3)
    result = await agent.run("Call ghost tool")

    assert result.completed is False
    assert "Exceeded max consecutive failures" in (result.error or "")


@pytest.mark.asyncio
async def test_agent_timeout_sla_safeguard():
    registry = FastSmartToolRegistry()

    @registry.register
    async def slow_tool() -> str:
        await asyncio.sleep(0.05)
        return "slow_done"

    mock_responses = [
        ['{"tool": "slow_tool", "args": {}}'],
        ['{"tool": "slow_tool", "args": {}}'],
    ]
    mock_transport = MockTransport(responses=mock_responses)
    client = FastSmartClient(transport=mock_transport)

    # Tight timeout SLA: 0.03s
    agent = FastSmartAgent(tools=registry, client=client, timeout_s=0.03)
    result = await agent.run("Run slow tool")

    assert result.completed is False
    assert "Timeout SLA exceeded" in (result.error or "")


def test_agent_sync_wrappers():
    mock_transport = MockTransport(responses=[["Sync response ok"]])
    client = FastSmartClient(transport=mock_transport)
    agent = FastSmartAgent(client=client)

    run_res = agent.run_sync("Sync test prompt")
    assert isinstance(run_res, AgentRunResult)
    assert run_res.completed is True
    assert run_res.content == "Sync response ok"

    # step_sync
    agent.reset()
    mock_transport2 = MockTransport(responses=[["Step sync ok"]])
    agent.client = FastSmartClient(transport=mock_transport2)
    step_res = agent.step_sync("Step prompt")
    assert isinstance(step_res, AgentStepResult)
    assert step_res.content == "Step sync ok"
    assert step_res.done is True


def test_agent_frozen_prefix_cache_auditor_compliance():
    """Guarantees that FastSmartAgent frozen prefix passes PrefixCacheAuditor without warnings."""
    registry = FastSmartToolRegistry()

    @registry.register(tier=ToolTier.PROBE)
    def read_file(path: str) -> str:
        """Read file contents."""
        return "content"

    @registry.register(tier=ToolTier.ACTION)
    def write_diff(path: str, target: str, replacement: str) -> str:
        """Apply diff to file."""
        return "diff_applied"

    agent = FastSmartAgent(
        tools=registry,
        system_prompt="You are an autonomous engineering agent.",
    )

    prefix = agent.get_frozen_prefix()
    assert "## AVAILABLE TOOLS" in prefix
    assert "read_file" in prefix
    assert "write_diff" in prefix

    auditor = PrefixCacheAuditor(strict=True)
    violations = auditor.audit(prefix)
    assert len(violations) == 0, f"Violations detected in frozen prefix: {violations}"


# --- 5. Skeptical Hardening Tests (Reviewer Proofs) ---


def test_parse_tool_calls_embedded_nested_json():
    """Confirms that embedded JSON with nested objects (without markdown blocks) is parsed correctly."""
    agent = FastSmartAgent()
    text = (
        "I will now inspect the source file to diagnose the error:\n"
        '{"tool": "read_file", "args": {"path": "src/service.py"}}\n'
        "Please stand by."
    )
    calls = agent.parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]["tool"] == "read_file"
    assert calls[0]["args"] == {"path": "src/service.py"}


def test_parse_tool_calls_single_quotes_and_top_level_args():
    """Confirms that Python dict literals and top-level arguments are safely parsed."""
    agent = FastSmartAgent()
    # 1. Single quotes
    text_sq = "Calling: {'tool': 'read_file', 'args': {'path': 'main.py'}}"
    calls_sq = agent.parse_tool_calls(text_sq)
    assert len(calls_sq) == 1
    assert calls_sq[0]["tool"] == "read_file"
    assert calls_sq[0]["args"] == {"path": "main.py"}

    # 2. Top-level args without nested 'args' key
    text_tl = '{"tool": "read_file", "path": "main.py"}'
    calls_tl = agent.parse_tool_calls(text_tl)
    assert len(calls_tl) == 1
    assert calls_tl[0]["tool"] == "read_file"
    assert calls_tl[0]["args"] == {"path": "main.py"}

    # 3. Action / action_input format
    text_act = '{"action": "read_file", "action_input": {"path": "config.yaml"}}'
    calls_act = agent.parse_tool_calls(text_act)
    assert len(calls_act) == 1
    assert calls_act[0]["tool"] == "read_file"
    assert calls_act[0]["args"] == {"path": "config.yaml"}


def test_parse_tool_calls_stringified_json_args():
    """Confirms that stringified JSON arguments in Case 2 are deserialized rather than wiped."""
    agent = FastSmartAgent()
    text = '{"tool": "write_diff", "args": "{\\"path\\": \\"service.py\\", \\"target\\": \\"a\\", \\"replacement\\": \\"b\\"}"}'
    calls = agent.parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]["tool"] == "write_diff"
    assert calls[0]["args"] == {
        "path": "service.py",
        "target": "a",
        "replacement": "b",
    }


def test_sanitizer_truncation_boundary_arithmetic():
    """Confirms that truncation boundary conditions never yield negative omitted counts or duplicated content."""
    # Line boundary: line_count=12, max_lines=10, head_lines=15, tail_lines=10
    sanitizer = ToolOutputSanitizer(max_lines=10, head_lines=15, tail_lines=10)
    lines_text = "\n".join([f"Line {i}" for i in range(12)])
    truncated_lines = sanitizer.compress_or_truncate(lines_text)

    assert "-10 lines omitted" not in truncated_lines
    assert "lines omitted" in truncated_lines
    # Verify omitted count is strictly positive
    import re

    m = re.search(r"\[(\d+) lines omitted", truncated_lines)
    assert m is not None
    assert int(m.group(1)) > 0

    # Character boundary: char_count=600, max_chars=500
    sanitizer_char = ToolOutputSanitizer(max_lines=100, max_chars=500)
    truncated_chars = sanitizer_char.compress_or_truncate("X" * 600)
    assert "-1000 characters omitted" not in truncated_chars
    m_c = re.search(r"\[(\d+) characters omitted", truncated_chars)
    assert m_c is not None
    assert int(m_c.group(1)) > 0
    # Truncated length must be strictly smaller than original text + header overhead
    assert len(truncated_chars) < 600 + 200


def test_sanitizer_virtual_scratch_lru_eviction():
    """Confirms that virtual scratch performs true LRU eviction and enforces positive max entries."""
    with pytest.raises(
        ValueError, match="max_scratch_entries must be a positive integer"
    ):
        ToolOutputSanitizer(max_scratch_entries=0)

    sanitizer = ToolOutputSanitizer(max_lines=5, max_scratch_entries=3)
    # Generate ptr_1 and ptr_2
    sanitizer.sanitize("Payload 1:\n" + "\n".join(["a"] * 10))
    sanitizer.sanitize("Payload 2:\n" + "\n".join(["b"] * 10))

    # Access ptr_1 so it becomes more recently used than ptr_2
    assert sanitizer.get_stored_output("ptr_1") is not None

    # Now add ptr_3 and ptr_4
    sanitizer.sanitize("Payload 3:\n" + "\n".join(["c"] * 10))
    sanitizer.sanitize("Payload 4:\n" + "\n".join(["d"] * 10))

    # Total capacity = 3.
    # ptr_2 was least recently used, so ptr_2 MUST be evicted!
    # ptr_1 was touched, so ptr_1, ptr_3, ptr_4 MUST be preserved!
    assert len(sanitizer._virtual_scratch) == 3
    assert (
        sanitizer.get_stored_output("ptr_2") is None
    ), "ptr_2 should be evicted by LRU"
    assert (
        sanitizer.get_stored_output("ptr_1") is not None
    ), "ptr_1 was recently accessed and must be preserved"
    assert sanitizer.get_stored_output("ptr_3") is not None
    assert sanitizer.get_stored_output("ptr_4") is not None


def test_sanitizer_python_logging_timestamp_with_comma():
    """Confirms that standard Python logging timestamps with commas are cleanly stripped."""
    sanitizer = ToolOutputSanitizer()
    log_line = "2026-11-23 09:12:49,123 - root - INFO - Application worker started."
    cleaned = sanitizer.sanitize(log_line)
    assert "2026-11-23 09:12:49,123" not in cleaned
    assert ",123" not in cleaned
    assert "[TIMESTAMP]" in cleaned


def test_budget_router_sentence_heuristics():
    """Confirms that natural language prompt sentences are accurately routed."""
    router = ThinkingBudgetRouter(probe_budget=0, action_budget=1024)
    # Action sentences
    assert (
        router.route_budget("Please fix the syntax error in buggy_service.py") == 1024
    )
    assert router.route_budget("Can you refactor and modify the payment API?") == 1024
    # Probe sentences
    assert router.route_budget("Read and inspect the logs in scratch/run.log") == 0
    assert router.route_budget("Check if tests are passing") == 0


def test_metrics_cache_hit_rate_with_per_turn_cached_tokens():
    """Confirms that cache hits are correctly recognized when cached_tokens > 0 even if TTFT > 600ms."""
    metrics = AgentSessionMetrics()
    # Turn 1: 750ms TTFT (network latency), but cached_tokens = 500 (Radix hit on server)
    metrics.record_turn(
        ttft_ms=750.0,
        latency_s=1.2,
        tokens=100,
        cached_tokens=500,
        thinking_tokens=0,
    )
    # Turn 2: 800ms TTFT, cached_tokens = 600
    metrics.record_turn(
        ttft_ms=800.0,
        latency_s=1.1,
        tokens=80,
        cached_tokens=600,
        thinking_tokens=0,
    )
    assert metrics.total_turns == 2
    assert (
        metrics.cache_hit_rate_pct == 100.0
    ), "All turns had cached_tokens > 0 and must count as hits"


@pytest.mark.asyncio
async def test_multi_tool_mixed_success_failure_preserves_repair_state():
    """Confirms that a step with 1 valid tool and 1 invalid tool preserves failure state for 1-cycle repair."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        gate = ZeroTokenToolGate(workspace_root=tmp_path)
        registry = FastSmartToolRegistry(tool_gate=gate)

        @registry.register(tier=ToolTier.PROBE)
        def read_file(path: str) -> str:
            return "valid_content"

        @registry.register(tier=ToolTier.ACTION)
        def write_diff(path: str, target: str, replacement: str) -> str:
            return "diff_ok"

        # Turn 1 requests:
        # Call 1: invalid diff (missing colon / broken syntax) -> gate intercepted
        # Call 2: valid read_file -> executes
        mock_turn1 = (
            "[\n"
            '  {"tool": "write_diff", "args": {"path": "a.py", "target": "x", "replacement": "x:"}},\n'
            '  {"tool": "read_file", "args": {"path": "b.py"}}\n'
            "]"
        )
        # Turn 2 summarizes
        mock_responses = [
            [mock_turn1],
            ["Repaired and verified."],
        ]
        mock_transport = MockTransport(responses=mock_responses)
        client = FastSmartClient(transport=mock_transport)

        agent = FastSmartAgent(
            tools=registry,
            tool_gate=gate,
            client=client,
            workspace_root=tmp_path,
        )

        step1 = await agent.step("Execute both tools")
        assert step1.done is False
        assert len(step1.tool_calls) == 2
        # Gate intercepted call 1
        assert step1.tool_results[0]["gate_intercepted"] is True
        # Call 2 succeeded
        assert step1.tool_results[1]["is_error"] is False
        # Crucial check: consecutive_failures MUST be 1, NOT 0!
        assert (
            agent.consecutive_failures == 1
        ), "Failure must NOT be erased by subsequent successful tool in same turn"

        # Turn 2 step will see is_repair = True
        step2 = await agent.step()
        assert step2.done is True
        assert step2.content == "Repaired and verified."


@pytest.mark.asyncio
async def test_agent_step_handles_transport_exception_gracefully():
    """Confirms that unhandled transport/API exceptions in step() are caught and loop terminates safely."""
    from unittest.mock import AsyncMock

    client = FastSmartClient()
    # Force _execute_stream to throw a network exception
    client._execute_stream = AsyncMock(
        side_effect=ConnectionResetError("Connection closed by remote server.")
    )

    agent = FastSmartAgent(client=client, max_consecutive_failures=2)

    # Step 1: fails, consecutive_failures becomes 1
    step1 = await agent.step("Hello")
    assert step1.done is False
    assert "LLMGenerationError" in (step1.error or "")
    assert agent.consecutive_failures == 1

    # Step 2: fails again, hits max_consecutive_failures=2, terminates gracefully
    step2 = await agent.step()
    assert step2.done is True
    assert "Exceeded max consecutive failures" in (step2.error or "")
    assert agent.is_terminated is True


@pytest.mark.asyncio
async def test_agent_step_passes_registry_and_handles_empty_args():
    registry = FastSmartToolRegistry()

    @registry.register(tier=ToolTier.PROBE)
    def ping() -> str:
        """Ping."""
        return "pong"

    transport = MockTransport(
        responses=[
            ['{"tool": "ping", "args": {}}'],
            ['{"name": "ping", "arguments": {}}'],
            ["All done."],
        ]
    )
    client = FastSmartClient(transport=transport)
    agent = FastSmartAgent(tools=registry, client=client)

    res = await agent.run("Ping twice")
    assert res.completed is True
    assert res.metrics.total_tool_calls == 2
    assert isinstance(transport.call_history[0]["tools"], FastSmartToolRegistry)


@pytest.mark.asyncio
async def test_agent_step_applies_scrubber_cjk_fallback_and_prefix_auditor():
    from fast_smart_llm.prefix_guard import PrefixCacheViolationError

    class FallbackTransport:
        def __init__(self):
            self.calls = []
            self.last_thinking_tokens = 0
            self.last_cached_tokens = 0
            self.last_total_tokens = 0

        async def stream_chunks(self, model, system_prompt, user_prompt, **kwargs):
            self.calls.append({"model": model, "user_prompt": user_prompt})
            if model == "primary-bad":
                raise RuntimeError("Primary unavailable")
            yield "Result without 害虫"

    transport = FallbackTransport()
    client = FastSmartClient(
        primary_model="primary-bad",
        fallback_models=["fallback-ok"],
        transport=transport,
        enable_scrubber=True,
        sanitize_cjk=True,
    )
    agent = FastSmartAgent(
        client=client,
        primary_model="primary-bad",
        fallback_models=["fallback-ok"],
    )

    dummy_secret = "sk-" + "1234567890abcdef" * 2
    step_res = await agent.step(f"Use secret {dummy_secret}")
    assert step_res.done is True
    assert step_res.content == "Result without шкідників"
    assert [c["model"] for c in transport.calls] == ["primary-bad", "fallback-ok"]
    assert dummy_secret not in transport.calls[1]["user_prompt"]
    assert "[REDACTED_SECRET]" in transport.calls[1]["user_prompt"]

    # PrefixCacheAuditor enforcement when strict_prefix_check=True
    strict_agent = FastSmartAgent(
        client=client,
        system_prompt="System started at 2026-11-22T14:32:10Z.",
        strict_prefix_check=True,
    )
    with pytest.raises(PrefixCacheViolationError):
        await strict_agent.step("hello")


def test_parse_tool_calls_rejects_excessive_nesting_depth():
    """Confirms strict json.loads rejects payloads exceeding MAX_JSON_DEPTH without crashing."""
    agent = FastSmartAgent()
    depth = agent.MAX_JSON_DEPTH + 5
    deep_payload = (
        '{"tool": "read_file", "args": '
        + ('{"a": ' * depth)
        + "1"
        + ("}" * depth)
        + "}"
    )
    assert agent.parse_tool_calls(deep_payload) == []

    # Also verify markdown-wrapped deep payload is rejected
    md_payload = f"```json\n{deep_payload}\n```"
    assert agent.parse_tool_calls(md_payload) == []

    # Verify single-quoted edge cases (apostrophes & escaped quotes) still parse cleanly
    sq_edge = """{'tool': 'say', 'args': {'text': "it's ok", 'quoted': 'say "hi"'}}"""
    calls = agent.parse_tool_calls(sq_edge)
    assert len(calls) == 1
    assert calls[0]["tool"] == "say"
    assert calls[0]["args"] == {"text": "it's ok", "quoted": 'say "hi"'}


@pytest.mark.asyncio
async def test_agent_step_scrubs_frozen_system_prefix():
    """Confirms scrub_secrets() is applied to frozen_system_prefix when enable_scrubber=True."""

    class CaptureTransport:
        def __init__(self):
            self.calls = []
            self.last_thinking_tokens = 0
            self.last_cached_tokens = 0
            self.last_total_tokens = 0

        async def stream_chunks(self, model, system_prompt, user_prompt, **kwargs):
            self.calls.append(
                {"system_prompt": system_prompt, "user_prompt": user_prompt}
            )
            yield "ok"

    dummy_secret = "sk-" + "abcdef1234567890" * 2
    transport = CaptureTransport()
    client = FastSmartClient(
        primary_model="test-model",
        transport=transport,
        enable_scrubber=True,
    )
    agent = FastSmartAgent(
        client=client,
        primary_model="test-model",
        system_prompt=f"System key={dummy_secret}",
    )

    res = await agent.step("hello")
    assert res.done is True
    assert dummy_secret not in transport.calls[0]["system_prompt"]
    assert "[REDACTED_SECRET]" in transport.calls[0]["system_prompt"]
