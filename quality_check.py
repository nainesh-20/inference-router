"""Quality validation for the inference router.

Sends a fixed suite of prompts to /route and verifies that:
  1. The classifier routes each prompt to the expected mode.
  2. The output token count meets a category-appropriate floor.
  3. fast_mode responses don't silently hit the 150-token ceiling,
     which would indicate a misrouted complex prompt being truncated.

Note: we intentionally do NOT force-route thorough prompts through
fast_mode via a backdoor. The 150-token ceiling in fast_mode is the
architectural guarantee — any complex prompt that landed there would
be cut short, which is precisely the signal this test defends against.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import httpx

ROUTER_URL = "http://localhost:8000/route"
FAST_CEILING = 150
THOROUGH_CEILING = 800
TRUNCATION_THRESHOLD = 140  # within 10 tokens of the fast cap
REPORT_PATH = Path("results/quality_report.txt")

TEST_CASES = [
    {
        "prompt": "what is 2+2?",
        "expected_mode": "fast_mode",
        "min_tokens": 3,
        "category": "arithmetic",
    },
    {
        "prompt": "What is the capital of France?",
        "expected_mode": "fast_mode",
        "min_tokens": 3,
        "category": "factual",
    },
    {
        "prompt": "Hello, how are you?",
        "expected_mode": "fast_mode",
        "min_tokens": 5,
        "category": "conversational",
    },
    {
        "prompt": "Explain how transformer attention mechanisms work",
        "expected_mode": "thorough_mode",
        "min_tokens": 100,
        "category": "technical_explanation",
    },
    {
        "prompt": "Compare microservices vs monolithic architecture step by step",
        "expected_mode": "thorough_mode",
        "min_tokens": 100,
        "category": "comparative_analysis",
    },
    {
        "prompt": "Why does gradient vanishing happen and how is it solved?",
        "expected_mode": "thorough_mode",
        "min_tokens": 100,
        "category": "technical_explanation",
    },
    {
        "prompt": "What is 15 multiplied by 7?",
        "expected_mode": "fast_mode",
        "min_tokens": 3,
        "category": "arithmetic",
    },
    {
        "prompt": "Analyze the trade-offs of using Python vs Go for backend services",
        "expected_mode": "thorough_mode",
        "min_tokens": 100,
        "category": "comparative_analysis",
    },
    {
        "prompt": "What year was Python created?",
        "expected_mode": "fast_mode",
        "min_tokens": 3,
        "category": "factual",
    },
    {
        "prompt": "Explain how KV cache improves LLM inference latency",
        "expected_mode": "thorough_mode",
        "min_tokens": 100,
        "category": "technical_explanation",
    },
]


def run_case(client: httpx.Client, case: dict) -> dict:
    r = client.post(ROUTER_URL, json={"prompt": case["prompt"]}, timeout=120.0)
    r.raise_for_status()
    body = r.json()
    md = body["metadata"]
    actual_mode = md["mode"]
    output_tokens = int(md["output_tokens"])
    latency_ms = float(md["latency_ms"])

    return {
        "prompt": case["prompt"],
        "category": case["category"],
        "expected_mode": case["expected_mode"],
        "actual_mode": actual_mode,
        "output_tokens": output_tokens,
        "latency_ms": latency_ms,
        "min_tokens": case["min_tokens"],
        "routing_correct": actual_mode == case["expected_mode"],
        "token_adequate": output_tokens >= case["min_tokens"],
        "truncated": actual_mode == "fast_mode" and output_tokens >= TRUNCATION_THRESHOLD,
        "response": body.get("response", ""),
    }


def render_report(results: list[dict]) -> str:
    total = len(results)
    correct = sum(1 for r in results if r["routing_correct"])
    misrouted = total - correct
    accuracy_pct = (correct / total * 100.0) if total else 0.0

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)

    fast_results = [r for r in results if r["actual_mode"] == "fast_mode"]
    thorough_results = [r for r in results if r["actual_mode"] == "thorough_mode"]

    fast_avg_tokens = (
        sum(r["output_tokens"] for r in fast_results) / len(fast_results)
        if fast_results else 0.0
    )
    thorough_avg_tokens = (
        sum(r["output_tokens"] for r in thorough_results) / len(thorough_results)
        if thorough_results else 0.0
    )
    truncations = sum(1 for r in results if r["truncated"])

    fast_avg_latency = (
        sum(r["latency_ms"] for r in fast_results) / len(fast_results)
        if fast_results else 0.0
    )
    thorough_avg_latency = (
        sum(r["latency_ms"] for r in thorough_results) / len(thorough_results)
        if thorough_results else 0.0
    )
    latency_delta = thorough_avg_latency - fast_avg_latency
    improvement_pct = (
        (latency_delta / thorough_avg_latency * 100.0)
        if thorough_avg_latency else 0.0
    )

    if accuracy_pct >= 90 and truncations == 0:
        quality_signal = "STRONG"
        recommendation = (
            "Classifier is routing reliably; keep heuristics as-is and monitor "
            "truncation warnings in production."
        )
    elif accuracy_pct >= 70:
        quality_signal = "ADEQUATE"
        recommendation = (
            "Routing is usable but some prompts fall on the wrong side — "
            "consider tuning heuristic thresholds or promoting to a learned classifier."
        )
    else:
        quality_signal = "WEAK"
        recommendation = (
            "Routing accuracy is too low to trust in production; replace heuristics "
            "with a learned classifier."
        )

    buf = StringIO()
    w = buf.write
    w("════════════════════════════════════════\n")
    w("INFERENCE ROUTER — QUALITY VALIDATION\n")
    w("════════════════════════════════════════\n\n")

    w("ROUTING ACCURACY\n")
    w("─────────────────\n")
    w(f"Total prompts tested:     {total}\n")
    w(f"Correctly routed:          {correct} / {total}  ({accuracy_pct:.0f}%)\n")
    w(f"Misrouted:                 {misrouted}\n\n")

    w("BY CATEGORY\n")
    w("─────────────────\n")
    for cat, rows in by_cat.items():
        cat_correct = sum(1 for r in rows if r["routing_correct"])
        w(f"{cat:<22} {cat_correct}/{len(rows)} correct\n")
    w("\n")

    w("TOKEN ADEQUACY\n")
    w("─────────────────\n")
    w(f"Fast mode — avg output tokens:     {fast_avg_tokens:.0f}  (ceiling: {FAST_CEILING})\n")
    w(f"Thorough mode — avg output tokens: {thorough_avg_tokens:.0f}  (ceiling: {THOROUGH_CEILING})\n")
    w(f"Truncation warnings (fast_mode near ceiling): {truncations}\n\n")

    w("LATENCY BY MODE\n")
    w("─────────────────\n")
    w(f"Fast mode avg:     {fast_avg_latency:.0f} ms\n")
    w(f"Thorough mode avg: {thorough_avg_latency:.0f} ms\n")
    w(f"Latency delta:     {latency_delta:.0f}ms faster on fast_mode ({improvement_pct:.0f}% improvement)\n\n")

    w("VERDICT\n")
    w("─────────────────\n")
    w(f"Routing accuracy: {accuracy_pct:.0f}%\n")
    w(f"Quality signal:   {quality_signal}\n")
    w(f"Recommendation:   {recommendation}\n\n")

    w("════════════════════════════════════════\n")
    return buf.getvalue()


def main() -> None:
    results: list[dict] = []
    try:
        with httpx.Client() as client:
            for case in TEST_CASES:
                print(f"→ {case['prompt'][:60]}")
                results.append(run_case(client, case))
    except httpx.HTTPError as e:
        print(f"ERROR calling router: {e}", file=sys.stderr)
        print("Is the FastAPI server running on localhost:8000?", file=sys.stderr)
        sys.exit(1)

    report = render_report(results)
    print(report)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    with REPORT_PATH.open("w") as f:
        f.write(f"Generated: {ts}\n\n")
        f.write(report)
    print(f"Full report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
