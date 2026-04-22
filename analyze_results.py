"""Parse Locust CSV output and combine with SQLite routing stats."""
import csv
import sys
from pathlib import Path

from database import get_summary_stats, init_db

STATS_CSV = Path("results/locust_stats.csv")


def _to_float(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _to_int(v: str) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def load_aggregated_row() -> dict:
    if not STATS_CSV.exists():
        print(f"ERROR: {STATS_CSV} not found. Run locust first.", file=sys.stderr)
        sys.exit(1)

    with STATS_CSV.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Locust emits a row per endpoint plus a final "Aggregated" row.
    for row in rows:
        if row.get("Name", "").strip().lower() == "aggregated":
            return row
    # Fallback: last row if Aggregated not present
    return rows[-1] if rows else {}


def main() -> None:
    agg = load_aggregated_row()
    if not agg:
        print("ERROR: no aggregated row in locust_stats.csv", file=sys.stderr)
        sys.exit(1)

    total = _to_int(agg.get("Request Count", 0))
    failures = _to_int(agg.get("Failure Count", 0))
    failure_rate = (failures / total * 100.0) if total else 0.0
    median_ms = _to_float(agg.get("Median Response Time", 0))
    p95_ms = _to_float(agg.get("95%", 0))
    p99_ms = _to_float(agg.get("99%", 0))
    rps = _to_float(agg.get("Requests/s", 0))

    init_db()
    stats = get_summary_stats()

    print("════════════════════════════════════════")
    print("LOCUST LOAD TEST RESULTS")
    print("════════════════════════════════════════")
    print(f"Total requests:        {total}")
    print(f"Failure rate:          {failure_rate:.2f}%")
    print(f"Median response time:  {median_ms:.0f} ms")
    print(f"p95 response time:     {p95_ms:.0f} ms")
    print(f"p99 response time:     {p99_ms:.0f} ms")
    print(f"Requests/sec (RPS):    {rps:.2f}")
    print()
    print("ROUTING BREAKDOWN (from router.db)")
    print("────────────────────────────────────────")
    print(f"Fast mode count:       {stats['fast_mode_count']}")
    print(f"Thorough mode count:   {stats['thorough_mode_count']}")
    print(f"Avg latency (fast):    {stats['avg_latency_fast']:.0f} ms")
    print(f"Avg latency (thorough):{stats['avg_latency_thorough']:.0f} ms")
    print("════════════════════════════════════════")


if __name__ == "__main__":
    main()
