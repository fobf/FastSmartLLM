"""Quickstart example demonstrating FastSmartLLM.
Uses either local mock or active GEMINI_API_KEY from environment.
"""
import asyncio
import os
import sys
from pathlib import Path
from pydantic import BaseModel, Field

# Ensure src is in python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fast_smart_llm import FastSmartClient, PromptStructure


class CodeReviewReport(BaseModel):
    summary: str
    risk_level: str = Field(description="LOW, MEDIUM, HIGH, CRITICAL")
    security_score: int = Field(ge=0, le=100)
    suggestions: list[str]


async def main():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("[!] No GEMINI_API_KEY found. Running in deterministic Mock mode.")
        mock_chunks = [
            '```json\n{\n  "summary": "AST interval checks validated",\n',
            '  "risk_level": "LOW",\n',
            '  "security_score": 98,\n',
            '  "suggestions": ["Add type guard to line 42"]\n}\n```',
        ]
        from fast_smart_llm.client import MockTransport

        client = FastSmartClient(transport=MockTransport([mock_chunks]))
    else:
        print(
            "[+] Active API key detected. Initializing FastSmartClient with high-throughput streaming..."
        )
        client = FastSmartClient(
            api_key=api_key,
            primary_model="gemini-4-hydrogen",
            fallback_models=[
                "gemini-flash-lite-latest",
                "gemini-3.1-flash-lite-preview",
            ],
        )

    # 1. Define Prompt Structure (Frozen prefix for 100% Radix Prefix Cache hits)
    prompt = PromptStructure(
        system_prefix=(
            "You are an Institutional Senior Security Auditor. "
            "Analyze code snippets with mathematical rigor and AST safety."
        ),
        schema_model=CodeReviewReport,
        user_payload="Review this code:\n\ndef fetch(url):\n    return requests.get(url, timeout=5)",
        thinking_budget=0,  # Fast-Path inference (<300ms, 0 reasoning tokens)
    )

    print("\n--- Sending Request via FastSmartLLM ---")
    response = await client.generate_structured(prompt)

    print("\n[Telemetry]")
    print(f"  - Model Used:       {response.model_used}")
    print(f"  - TTFT:             {response.ttft_ms:.1f} ms")
    print(f"  - Total Latency:    {response.total_latency_s:.2f} s")
    print(f"  - Throughput:       {response.tokens_per_second:.1f} tok/s")
    print(f"  - ITL:              {response.inter_token_latency_ms or 0.0:.1f} ms")
    print(f"  - Cached Tokens:    {response.prompt_cached_tokens or 0}")
    print(f"  - Thinking Tokens:  {response.thinking_tokens or 0}")
    print(f"  - Repaired:         {response.repaired}")

    print("\n[Parsed & Validated Object]")
    if response.parsed:
        print(f"  Summary:        {response.parsed.summary}")
        print(f"  Risk Level:     {response.parsed.risk_level}")
        print(f"  Security Score: {response.parsed.security_score}/100")
        print(f"  Suggestions:    {response.parsed.suggestions}")
    else:
        print(f"  Error: {response.error}")


if __name__ == "__main__":
    asyncio.run(main())
