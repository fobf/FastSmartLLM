import asyncio
import json
import os
from pathlib import Path
import time
from typing import Optional
from google import genai
from pydantic import BaseModel

try:
    from dotenv import dotenv_values
except ImportError:
    dotenv_values = None

from fast_smart_llm import FastSmartClient, PromptStructure


# 1. Pydantic contract matching Test 1
class IncidentMetrics(BaseModel):
    latency_spike_ms: float
    error_rate_pct: float


class IncidentReport(BaseModel):
    incident_id: str
    severity: str
    root_cause: str
    affected_services: list[str]
    metrics: IncidentMetrics
    recommended_actions: list[str]


USER_LOG = (
    "2026-11-23T11:42:01Z [ALERT] Gateway timeout detected on cluster-eu-west-3. "
    "Service order-orchestrator reported 504 Gateway Timeout while contacting payment-vault. "
    "P99 latency skyrocketed from normal 45ms to 12450ms. "
    "Error budget consumption reached 87.4% with error rate peaking at 14.2% across 12,000 requests. "
    "Root cause traced to connection pool exhaustion in redis-replica-02 following unindexed key scanning. "
    "Mitigation initiated by restarting worker pods and applying connection pool limit of 200."
)

SYSTEM_INSTRUCTION = (
    "Твоє завдання — проаналізувати неструктурований текст логу і повернути ВИКЛЮЧНО "
    "валідний JSON-об'єкт строго за вказаною схемою. Жодного вступного тексту, жодних "
    "коментарів, жодних блоків ```json. Тільки сирий JSON."
)


async def run_bare_genai(api_key: str, model_name: str) -> dict:
    client = genai.Client(api_key=api_key)
    prompt = f"{SYSTEM_INSTRUCTION}\n\nСхема JSON:\n{IncidentReport.model_json_schema()}\n\nВхідний лог для аналізу:\n{USER_LOG}"

    t0 = time.perf_counter()
    ttft: Optional[float] = None
    chunks: list[str] = []

    response = client.models.generate_content_stream(
        model=model_name,
        contents=prompt,
    )

    for chunk in response:
        if ttft is None and chunk.text:
            ttft = time.perf_counter() - t0
        if chunk.text:
            chunks.append(chunk.text)

    total_time = time.perf_counter() - t0
    full_text = "".join(chunks)
    ttft_val = ttft if ttft is not None else total_time
    gen_time = max(0.001, total_time - ttft_val)
    approx_tokens = round(len(full_text) / 3.5)
    tps = approx_tokens / gen_time if gen_time > 0 else 0

    # Check JSON validity
    is_valid_json = False
    try:
        cleaned = (
            full_text.strip()
            .removeprefix("```json")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
        json.loads(cleaned)
        is_valid_json = True
    except Exception:
        is_valid_json = False

    return {
        "mode": f"Голий API ({model_name})",
        "ttft_ms": ttft_val * 1000,
        "total_s": total_time,
        "tps": tps,
        "valid_json": is_valid_json,
        "tokens": approx_tokens,
    }


async def run_fast_smart_llm(api_key: str, model_name: str) -> dict:
    client = FastSmartClient(
        api_key=api_key,
        primary_model=model_name,
    )
    prompt = PromptStructure(
        system_prefix=SYSTEM_INSTRUCTION,
        schema_model=IncidentReport,
        user_payload=f"Вхідний лог для аналізу:\n{USER_LOG}",
        thinking_budget=0,
    )

    resp = await client.generate_structured(prompt)
    return {
        "mode": f"FastSmartLLM ({model_name})",
        "ttft_ms": resp.ttft_ms,
        "total_s": resp.total_latency_s,
        "tps": resp.tokens_per_second,
        "valid_json": resp.parsed is not None,
        "tokens": resp.output_tokens,
    }


async def main():
    key = os.getenv("GEMINI_API_KEY")
    if not key and dotenv_values is not None:
        env_path = Path(__file__).resolve().parent.parent / ".env"
        if env_path.is_file():
            key = dotenv_values(env_path).get("GEMINI_API_KEY")
    if not key:
        print("ERROR: No GEMINI_API_KEY")
        return

    print("=== STARTING BENCHMARK RUN (TEST 1) ===")

    # 1. Bare Gemini 3.8 Flash
    res_bare = await run_bare_genai(key, "gemini-3.8-flash")
    print(
        f"Bare 3.8 Flash: TTFT={res_bare['ttft_ms']:.1f}ms, Total={res_bare['total_s']:.2f}s, TPS={res_bare['tps']:.1f}"
    )

    # 2. FastSmartLLM + Gemini 3.8 Flash
    res_fast = await run_fast_smart_llm(key, "gemini-3.8-flash")
    print(
        f"FastSmartLLM 3.8 Flash: TTFT={res_fast['ttft_ms']:.1f}ms, Total={res_fast['total_s']:.2f}s, TPS={res_fast['tps']:.1f}"
    )

    # 3. Bare Gemini 4 Hydrogen
    res_hydrogen = await run_bare_genai(key, "gemini-4-hydrogen")
    print(
        f"Bare Gemini 4 Hydrogen: TTFT={res_hydrogen['ttft_ms']:.1f}ms, Total={res_hydrogen['total_s']:.2f}s, TPS={res_hydrogen['tps']:.1f}"
    )

    # 4. Bare Gemini 4 Neon
    res_neon = await run_bare_genai(key, "gemini-4-neon")
    print(
        f"Bare Gemini 4 Neon: TTFT={res_neon['ttft_ms']:.1f}ms, Total={res_neon['total_s']:.2f}s, TPS={res_neon['tps']:.1f}"
    )

    # Summary JSON output
    all_res = [res_bare, res_fast, res_hydrogen, res_neon]
    out_path = Path(__file__).resolve().parent / "benchmark_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_res, f, ensure_ascii=False, indent=2)
    print("=== BENCHMARK COMPLETED ===")


if __name__ == "__main__":
    asyncio.run(main())
