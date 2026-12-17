"""Autonomous Code Investigator & Repair Agent (Phase 4 Pilot Example).

Demonstrates:
- FastSmartAgent multi-turn execution loop with registered tools (list_files, read_file, write_diff).
- Dynamic ThinkingBudgetRouter switching between PROBE (0 budget) and ACTION (1024 budget).
- Zero-Token Reality Gate in-flight interception of invalid code modifications with 0 API tokens spent.
- Fast-Path 1-cycle self-repair recovery.
- End-to-end AST validation and session telemetry reporting.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
import tempfile

# Ensure src/ is on python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fast_smart_llm import (
    FastSmartAgent,
    FastSmartClient,
    FastSmartToolRegistry,
    MockTransport,
    ToolTier,
    VirtualShadowBuffer,
    ZeroTokenToolGate,
)


def create_investigator_tools(workspace_dir: Path) -> FastSmartToolRegistry:
    """Creates and registers code investigation and repair tools bounded to workspace_dir."""
    registry = FastSmartToolRegistry()

    @registry.register(
        tier=ToolTier.PROBE, description="List files in a workspace directory."
    )
    def list_files(directory: str = ".") -> str:
        target = (workspace_dir / directory).resolve()
        if not target.is_dir():
            return f"Error: '{directory}' is not a directory."
        items = [p.name for p in target.iterdir() if not p.name.startswith(".")]
        return "\n".join(items) if items else "(empty directory)"

    @registry.register(
        tier=ToolTier.PROBE, description="Read the full text content of a file."
    )
    def read_file(path: str) -> str:
        target = (workspace_dir / path).resolve()
        if not target.is_file():
            return f"Error: File '{path}' does not exist."
        return target.read_text(encoding="utf-8", errors="replace")

    @registry.register(
        tier=ToolTier.ACTION,
        description="Apply context-anchor diff replacement to an existing file.",
    )
    def write_diff(path: str, target: str, replacement: str) -> str:
        target_path = (workspace_dir / path).resolve()
        if not target_path.is_file():
            return f"Error: File '{path}' does not exist."
        current_text = target_path.read_text(encoding="utf-8")
        updated_text = VirtualShadowBuffer.apply(current_text, target, replacement)
        target_path.write_text(updated_text, encoding="utf-8")
        return f"Successfully applied diff to '{path}'."

    return registry


async def run_investigation_demo() -> None:
    # 1. Setup temporary workspace with intentional code defect
    with tempfile.TemporaryDirectory() as temp_dir:
        workspace_dir = Path(temp_dir).resolve()
        buggy_file = workspace_dir / "buggy_service.py"

        # Intentional syntax bug: missing colon on `if` statement
        initial_source = (
            "def calculate_discount(price: float, discount_rate: float) -> float:\n"
            '    """Calculates discounted price."""\n'
            "    if discount_rate < 0.0 or discount_rate > 1.0\n"
            "        raise ValueError('Discount rate must be between 0.0 and 1.0')\n"
            "    return price * (1.0 - discount_rate)\n"
        )
        buggy_file.write_text(initial_source, encoding="utf-8")

        print("=" * 70)
        print("🤖 FastSmartLLM Autonomous Investigator & Repair Agent")
        print("=" * 70)
        print(f"Workspace initialized at: {workspace_dir}")
        print(f"Target file: {buggy_file.name}")
        print("\n[Initial Buggy Code Content]:")
        for idx, line in enumerate(initial_source.splitlines(), start=1):
            print(f"  {idx:2d} | {line}")

        # 2. Setup Zero-Token Tool Gate & Tool Registry
        gate = ZeroTokenToolGate(workspace_root=workspace_dir)
        registry = create_investigator_tools(workspace_dir)
        registry.tool_gate = gate

        # 3. Configure Client (Live API or Deterministic Mock)
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            print(
                "\n[+] Active GEMINI_API_KEY detected. Connecting via native Gemini transport..."
            )
            client = FastSmartClient(
                api_key=api_key,
                primary_model="gemini-4-hydrogen",
                fallback_models=["gemini-flash-lite-latest"],
            )
        else:
            print(
                "\n[!] No GEMINI_API_KEY detected. Running with deterministic MockTransport..."
            )
            # Multi-turn sequence simulating investigation, flawed diff, gate interception, and recovery:
            import json as _json

            turn1 = _json.dumps({"tool": "list_files", "args": {"directory": "."}})
            turn2 = _json.dumps(
                {"tool": "read_file", "args": {"path": "buggy_service.py"}}
            )
            turn3 = _json.dumps(
                {
                    "tool": "write_diff",
                    "args": {
                        "path": "buggy_service.py",
                        "target": "    if discount_rate < 0.0 or discount_rate > 1.0\n",
                        "replacement": "    if discount_rate < 0.0 or discount_rate > 1.0:\n        broken_syntax((\n",
                    },
                }
            )
            turn4 = _json.dumps(
                {
                    "tool": "write_diff",
                    "args": {
                        "path": "buggy_service.py",
                        "target": "    if discount_rate < 0.0 or discount_rate > 1.0\n",
                        "replacement": "    if discount_rate < 0.0 or discount_rate > 1.0:\n",
                    },
                }
            )
            turn5 = (
                "Autonomous code investigation complete: Located syntax error (missing colon) "
                "in buggy_service.py, verified AST integrity via Zero-Token Gate, and surgically "
                "applied correction. All checks passed."
            )

            mock_turn_responses = [
                [f"```json\n{turn1}\n```"],
                [f"```json\n{turn2}\n```"],
                [f"```json\n{turn3}\n```"],
                [f"```json\n{turn4}\n```"],
                [turn5],
            ]
            client = FastSmartClient(transport=MockTransport(mock_turn_responses))

        # 4. Initialize FastSmartAgent
        agent = FastSmartAgent(
            tools=registry,
            tool_gate=gate,
            client=client,
            workspace_root=workspace_dir,
            system_prompt=(
                "You are an Institutional Autonomous Security & Code Auditor. "
                "Investigate defects, apply surgical diffs, and verify AST safety."
            ),
            max_turns=8,
            timeout_s=30.0,
        )

        # 5. Execute Agent Loop
        print("\n--- Starting Autonomous Investigation Loop ---")
        prompt = (
            "Investigate buggy_service.py, find the syntax error, apply a minimal "
            "context-anchor diff to fix it, and verify the resulting code."
        )
        result = await agent.run(prompt)

        # 6. Display Turn Progression
        print("\n--- Agent Execution History ---")
        for item in result.history:
            role = item.get("role")
            if role == "user":
                print(f"\n👤 [User]: {item.get('content')}")
            elif role == "assistant":
                print(f"\n🤖 [Assistant]:\n{item.get('content')}")
            elif role == "tool":
                is_err = item.get("is_error", False)
                intercepted = item.get("gate_intercepted", False)
                status_tag = (
                    "INTERCEPTED (0-Token)"
                    if intercepted
                    else ("ERROR" if is_err else "SUCCESS")
                )
                print(f"\n⚙️  [Tool Result ({item.get('tool_name')} - {status_tag})]:")
                content = item.get("content", "")
                for line in content.splitlines()[:10]:
                    print(f"   | {line}")
                if len(content.splitlines()) > 10:
                    print(f"   | ... ({len(content.splitlines()) - 10} lines hidden)")

        # 7. Physical Telemetry Report
        print("\n" + "=" * 70)
        print("📊 Physical Session Telemetry (AgentSessionMetrics)")
        print("=" * 70)
        m = result.metrics
        print(f"  - Total Turns:            {m.total_turns}")
        print(f"  - Total Tool Calls:       {m.total_tool_calls}")
        print(
            f"  - Gate Interventions:     {m.gate_interventions} (Zero-Token CPU Interceptions)"
        )
        print(f"  - Avg TTFT:               {m.avg_ttft_ms:.1f} ms")
        print(f"  - Total Elapsed Time:     {m.total_elapsed_s:.3f} s")
        print(f"  - Radix Cache Hit Rate:   {m.cache_hit_rate_pct:.1f}%")
        print(f"  - Task Completed:         {result.completed}")

        # 8. Physical Verification of Repaired File
        print("\n" + "=" * 70)
        print("🔍 Physical Disk Verification")
        print("=" * 70)
        repaired_code = buggy_file.read_text(encoding="utf-8")
        import ast

        try:
            ast.parse(repaired_code)
            print("  ✔ AST Syntax Verification: PASS (valid Python AST)")
        except SyntaxError as e:
            print(f"  ✖ AST Syntax Verification: FAIL ({e})")

        print("\n[Repaired Code Content]:")
        for idx, line in enumerate(repaired_code.splitlines(), start=1):
            print(f"  {idx:2d} | {line}")


if __name__ == "__main__":
    asyncio.run(run_investigation_demo())
