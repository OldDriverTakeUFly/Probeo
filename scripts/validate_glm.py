#!/usr/bin/env python3
"""
GLM API Day 0 Validation Script.

Usage:
    python scripts/validate_glm.py --all
    python scripts/validate_glm.py --test basic --runs 3
    python scripts/validate_glm.py --all --fallback deepseek

Exit code: 0 on PASS, 1 on FAIL.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

GLM_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
GLM_MODEL = "glm-4-plus"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
DEFAULT_RUNS = 3
CONCURRENT_REQUESTS = 5
CONCURRENT_TIMEOUT = 30

REPORT_PATH = Path(__file__).parent / "validation_report.md"


class TestResult(BaseModel):
    test_name: str
    run_index: int
    passed: bool
    latency_s: float = 0.0
    error: str = ""
    detail: str = ""


@dataclass
class TestSummary:
    name: str
    results: list[TestResult] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.passed) / len(self.results)

    @property
    def avg_latency(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.latency_s for r in self.results) / len(self.results)

    @property
    def passed(self) -> bool:
        if not self.results:
            return False
        return self.success_rate >= 2 / 3


def get_client(base_url: str, api_key: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key)


def check_chinese(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def test_basic_chat(client: OpenAI, model: str, run_idx: int) -> TestResult:
    start = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "你好，请用一句话介绍人工智能"}],
            max_tokens=100,
        )
        latency = time.perf_counter() - start
        content = resp.choices[0].message.content or ""
        passed = len(content.strip()) > 0 and check_chinese(content)
        return TestResult(
            test_name="basic_chat",
            run_index=run_idx,
            passed=passed,
            latency_s=round(latency, 3),
            detail=content[:100] if passed else f"Unexpected: {content[:100]}",
            error="" if passed else "Response missing or not Chinese",
        )
    except Exception as e:
        return TestResult(
            test_name="basic_chat",
            run_index=run_idx,
            passed=False,
            latency_s=round(time.perf_counter() - start, 3),
            error=str(e),
        )


TOOLS_DEF: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Perform a mathematical calculation",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression"},
                },
                "required": ["expression"],
            },
        },
    },
]


def test_tool_call(client: OpenAI, model: str, run_idx: int) -> TestResult:
    start = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "北京今天天气怎么样？"}],
            tools=TOOLS_DEF,  # type: ignore[arg-type]
            tool_choice="auto",
        )
        latency = time.perf_counter() - start
        msg = resp.choices[0].message
        tool_calls = msg.tool_calls
        passed = tool_calls is not None and len(tool_calls) > 0
        detail = ""
        if tool_calls:
            detail = ", ".join(
                f"{tc.function.name}({tc.function.arguments})"  # type: ignore[union-attr]
                for tc in tool_calls
            )
        return TestResult(
            test_name="tool_call",
            run_index=run_idx,
            passed=passed,
            latency_s=round(latency, 3),
            detail=detail
            or f"No tool_calls: {msg.content[:80] if msg.content else 'empty'}",
            error="" if passed else "Model did not trigger tool call",
        )
    except Exception as e:
        return TestResult(
            test_name="tool_call",
            run_index=run_idx,
            passed=False,
            latency_s=round(time.perf_counter() - start, 3),
            error=str(e),
        )


class AIInfo(BaseModel):
    name: str = Field(description="Technology name")
    description: str = Field(description="Brief description")
    year: int = Field(description="Year of major milestone")


JSON_SYSTEM_PROMPT = (
    "你是一个JSON输出助手。请严格按照以下JSON schema返回数据，不要输出任何其他文本：\n"
    '{"name": "技术名称", "description": "简要描述", "year": 年份}\n'
    "请介绍人工智能技术。只输出JSON，不要输出markdown代码块标记。"
)


def test_json_output(client: OpenAI, model: str, run_idx: int) -> TestResult:
    start = time.perf_counter()
    content = ""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": JSON_SYSTEM_PROMPT},
                {"role": "user", "content": "请介绍人工智能"},
            ],
            max_tokens=200,
        )
        latency = time.perf_counter() - start
        content = resp.choices[0].message.content or ""
        cleaned = content.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            cleaned = "\n".join(lines[1:])
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
        parsed = json.loads(cleaned)
        validated = AIInfo(**parsed)
        return TestResult(
            test_name="json_output",
            run_index=run_idx,
            passed=True,
            latency_s=round(latency, 3),
            detail=validated.model_dump_json(),
        )
    except json.JSONDecodeError as e:
        return TestResult(
            test_name="json_output",
            run_index=run_idx,
            passed=False,
            latency_s=round(time.perf_counter() - start, 3),
            error=f"JSON parse error: {e}",
            detail=content[:150],
        )
    except ValidationError as e:
        return TestResult(
            test_name="json_output",
            run_index=run_idx,
            passed=False,
            latency_s=round(time.perf_counter() - start, 3),
            error=f"Pydantic validation error: {e}",
        )
    except Exception as e:
        return TestResult(
            test_name="json_output",
            run_index=run_idx,
            passed=False,
            latency_s=round(time.perf_counter() - start, 3),
            error=str(e),
        )


def test_web_search(client: OpenAI, model: str, run_idx: int) -> TestResult:
    start = time.perf_counter()
    try:
        web_tool: dict[str, Any] = {
            "type": "web_search",
            "web_search": {"enable": True, "search_result": True},
        }
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "2024年中国AI市场规模是多少？"}],
            tools=[web_tool],  # type: ignore[arg-type]
            max_tokens=300,
        )
        latency = time.perf_counter() - start
        content = resp.choices[0].message.content or ""
        tool_data = resp.choices[0].message.tool_calls
        search_content = content
        if tool_data:
            for tc in tool_data:
                search_content += " " + str(tc.function.arguments)  # type: ignore[union-attr]
        passed = len(content.strip()) > 20
        return TestResult(
            test_name="web_search",
            run_index=run_idx,
            passed=passed,
            latency_s=round(latency, 3),
            detail=content[:200],
            error="" if passed else "Web search returned insufficient content",
        )
    except Exception as e:
        return TestResult(
            test_name="web_search",
            run_index=run_idx,
            passed=False,
            latency_s=round(time.perf_counter() - start, 3),
            error=str(e),
        )


async def _async_chat(
    session: aiohttp.ClientSession,
    base_url: str,
    api_key: str,
    model: str,
    idx: int,
) -> TestResult:
    start = time.perf_counter()
    url = f"{base_url}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"说一个数字：{idx}"}],
        "max_tokens": 20,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        async with session.post(url, json=payload, headers=headers) as resp:
            latency = time.perf_counter() - start
            if resp.status != 200:
                text = await resp.text()
                return TestResult(
                    test_name="concurrency",
                    run_index=idx,
                    passed=False,
                    latency_s=round(latency, 3),
                    error=f"HTTP {resp.status}: {text[:200]}",
                )
            data = await resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            return TestResult(
                test_name="concurrency",
                run_index=idx,
                passed=len(content.strip()) > 0,
                latency_s=round(latency, 3),
                detail=content[:50],
            )
    except Exception as e:
        return TestResult(
            test_name="concurrency",
            run_index=idx,
            passed=False,
            latency_s=round(time.perf_counter() - start, 3),
            error=str(e),
        )


async def run_concurrency_test(base_url: str, api_key: str, model: str) -> TestSummary:
    summary = TestSummary(name="concurrency")
    start = time.perf_counter()
    connector = aiohttp.TCPConnector(limit=CONCURRENT_REQUESTS)
    timeout = aiohttp.ClientTimeout(total=CONCURRENT_TIMEOUT)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        tasks = [
            _async_chat(session, base_url, api_key, model, i)
            for i in range(CONCURRENT_REQUESTS)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException):
                summary.results.append(
                    TestResult(
                        test_name="concurrency",
                        run_index=-1,
                        passed=False,
                        latency_s=0,
                        error=str(r),
                    )
                )
            else:
                summary.results.append(r)
    total_time = time.perf_counter() - start
    if summary.results:
        summary.results[0].detail += f" | total_wall_time={total_time:.2f}s"
    return summary


TEST_FUNCTIONS = {
    "basic": test_basic_chat,
    "tool_call": test_tool_call,
    "json": test_json_output,
    "web_search": test_web_search,
}

TEST_NAMES = {
    "basic": "Basic Chat",
    "tool_call": "Tool Calling",
    "json": "JSON Structured Output",
    "web_search": "Web Search",
    "concurrency": "Concurrent Requests",
}


def run_test(
    test_key: str,
    client: OpenAI,
    model: str,
    runs: int,
    base_url: str,
    api_key: str,
) -> TestSummary:
    if test_key == "concurrency":
        return asyncio.run(run_concurrency_test(base_url, api_key, model))
    summary = TestSummary(name=test_key)
    func = TEST_FUNCTIONS[test_key]
    for i in range(runs):
        result = func(client, model, i)
        summary.results.append(result)
    return summary


def generate_report(
    glm_summaries: dict[str, TestSummary],
    deepseek_summaries: dict[str, TestSummary] | None = None,
) -> str:
    lines = ["# GLM API Validation Report", ""]

    lines.append("## GLM-4-Plus Results")
    lines.append("")
    lines.append(
        "| Test | Runs | Successes | Success Rate | Avg Latency (s) | Status |"
    )
    lines.append("|------|------|-----------|-------------|-----------------|--------|")
    all_passed = True
    for key, summary in glm_summaries.items():
        display = TEST_NAMES.get(key, key)
        runs = len(summary.results)
        successes = sum(1 for r in summary.results if r.passed)
        rate = f"{summary.success_rate:.0%}"
        latency = f"{summary.avg_latency:.3f}"
        status = "PASS" if summary.passed else "FAIL"
        if not summary.passed:
            all_passed = False
        lines.append(
            f"| {display} | {runs} | {successes} | {rate} | {latency} | {status} |"
        )
    lines.append("")

    lines.append("### Details")
    lines.append("")
    for key, summary in glm_summaries.items():
        display = TEST_NAMES.get(key, key)
        lines.append(f"**{display}**:")
        for r in summary.results:
            status_icon = "PASS" if r.passed else "FAIL"
            err = f" | Error: {r.error}" if r.error else ""
            detail = f" | {r.detail}" if r.detail else ""
            lines.append(
                f"  - Run {r.run_index}: {status_icon} ({r.latency_s}s){err}{detail}"
            )
        lines.append("")

    if deepseek_summaries:
        lines.append("---")
        lines.append("")
        lines.append("## DeepSeek Fallback Results")
        lines.append("")
        lines.append(
            "| Test | Runs | Successes | Success Rate | Avg Latency (s) | Status |"
        )
        lines.append(
            "|------|------|-----------|-------------|-----------------|--------|"
        )
        for key, summary in deepseek_summaries.items():
            display = TEST_NAMES.get(key, key)
            runs = len(summary.results)
            successes = sum(1 for r in summary.results if r.passed)
            rate = f"{summary.success_rate:.0%}"
            latency = f"{summary.avg_latency:.3f}"
            status = "PASS" if summary.passed else "FAIL"
            lines.append(
                f"| {display} | {runs} | {successes} | {rate} | {latency} | {status} |"
            )
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    if all_passed:
        lines.append("**GLM-4-Plus: PASS** — All capabilities validated successfully.")
        lines.append("")
        lines.append("Recommendation: Proceed with GLM as the primary LLM provider.")
    else:
        failed_tests = [
            TEST_NAMES.get(k, k) for k, s in glm_summaries.items() if not s.passed
        ]
        lines.append(
            f"**GLM-4-Plus: FAIL** — {len(failed_tests)} test(s) failed: {', '.join(failed_tests)}"
        )
        lines.append("")
        if deepseek_summaries:
            ds_passed = all(s.passed for s in deepseek_summaries.values())
            if ds_passed:
                lines.append(
                    "Recommendation: GLM failed but DeepSeek passed. "
                    "**Pivot to DeepSeek V4-Flash** as primary provider."
                )
            else:
                lines.append(
                    "Recommendation: Both GLM and DeepSeek had failures. "
                    "Review individual test results and consider alternative models."
                )
        else:
            lines.append(
                "Recommendation: Re-run with `--fallback deepseek` to test "
                "DeepSeek V4-Flash as alternative."
            )
    lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GLM API Day 0 Validation Script",
    )
    parser.add_argument(
        "--test",
        choices=["basic", "tool_call", "json", "web_search", "concurrency", "all"],
        default="all",
        help="Which test to run (default: all)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="run_all",
        help="Run all tests (equivalent to --test all)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help=f"Number of runs per test (default: {DEFAULT_RUNS})",
    )
    parser.add_argument(
        "--fallback",
        choices=["deepseek"],
        help="Also run tests against fallback provider",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    glm_key = os.environ.get("GLM_API_KEY", "")
    if not glm_key:
        print("ERROR: GLM_API_KEY environment variable not set.", file=sys.stderr)
        return 1

    if args.test == "all" or args.run_all:
        test_keys = ["basic", "tool_call", "json", "web_search", "concurrency"]
    else:
        test_keys = [args.test]

    print("=" * 60)
    print("GLM API Day 0 Validation")
    print("=" * 60)
    glm_client = get_client(GLM_BASE_URL, glm_key)
    glm_summaries: dict[str, TestSummary] = {}

    for key in test_keys:
        display = TEST_NAMES.get(key, key)
        print(f"\n>>> Running: {display} ({args.runs} runs)...", flush=True)
        summary = run_test(key, glm_client, GLM_MODEL, args.runs, GLM_BASE_URL, glm_key)
        glm_summaries[key] = summary
        status = "PASS" if summary.passed else "FAIL"
        print(
            f"    Result: {status} ({summary.success_rate:.0%} success, "
            f"avg {summary.avg_latency:.3f}s)"
        )

    deepseek_summaries: dict[str, TestSummary] | None = None
    if args.fallback == "deepseek":
        ds_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not ds_key:
            print(
                "\nWARNING: DEEPSEEK_API_KEY not set, skipping fallback test.",
                file=sys.stderr,
            )
        else:
            print("\n" + "=" * 60)
            print("DeepSeek Fallback Validation")
            print("=" * 60)
            ds_client = get_client(DEEPSEEK_BASE_URL, ds_key)
            deepseek_summaries = {}
            for key in test_keys:
                if key == "web_search":
                    print(
                        f"\n>>> Skipping {TEST_NAMES[key]} for DeepSeek (not supported)",
                        flush=True,
                    )
                    continue
                display = TEST_NAMES.get(key, key)
                print(
                    f"\n>>> Running: {display} ({args.runs} runs)...",
                    flush=True,
                )
                summary = run_test(
                    key,
                    ds_client,
                    DEEPSEEK_MODEL,
                    args.runs,
                    DEEPSEEK_BASE_URL,
                    ds_key,
                )
                deepseek_summaries[key] = summary
                status = "PASS" if summary.passed else "FAIL"
                print(
                    f"    Result: {status} ({summary.success_rate:.0%} success, "
                    f"avg {summary.avg_latency:.3f}s)"
                )

    report = generate_report(glm_summaries, deepseek_summaries)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\nReport saved to: {REPORT_PATH}")

    all_passed = all(s.passed for s in glm_summaries.values())
    print("\n" + "=" * 60)
    if all_passed:
        print("VERDICT: PASS — All GLM API tests passed.")
        return 0
    else:
        failed = [
            TEST_NAMES.get(k, k) for k, s in glm_summaries.items() if not s.passed
        ]
        print(f"VERDICT: FAIL — Failed tests: {', '.join(failed)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
