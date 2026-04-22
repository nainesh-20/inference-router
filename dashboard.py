import time

import streamlit as st

from database import get_recent_requests, get_summary_stats

st.set_page_config(page_title="Inference Router", layout="wide")
st.title("Inference Router - Live Metrics")

stats = get_summary_stats()
recent = get_recent_requests(limit=20)

total = stats["total_requests"]
pct_fast = stats["fast_mode_count"] / max(total, 1) * 100
cost_saved = max(
    stats["simulated_cost_if_all_thorough_usd"] - stats["total_cost_usd"], 0.0
)

# --- Row 1: summary metrics ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Requests", total)
c2.metric("% Fast Mode", f"{pct_fast:.1f}%")
c3.metric("Avg Latency (Fast)", f"{stats['avg_latency_fast']:.1f} ms")
c4.metric("Total Cost Saved", f"${cost_saved:.6f}")

st.divider()

# --- Row 2: charts ---
chart_left, chart_right = st.columns(2)

with chart_left:
    st.subheader("Requests by Mode")
    st.bar_chart({
        "fast_mode":     stats["fast_mode_count"],
        "thorough_mode": stats["thorough_mode_count"],
    })

with chart_right:
    st.subheader("Latency — Last 20 Requests (ms)")
    # recent is newest-first; reverse to plot chronologically left→right
    latency_values = [r["latency_ms"] for r in reversed(recent) if r["latency_ms"] is not None]
    if latency_values:
        st.line_chart(latency_values)
    else:
        st.info("No latency data yet.")

st.divider()

# --- Row 3: request table ---
st.subheader("Last 20 Requests")
if recent:
    display_rows = [
        {
            "Time":           r["timestamp"][11:19],  # HH:MM:SS slice from ISO-8601
            "Prompt Preview": r["prompt_preview"],
            "Mode":           r["mode"],
            "Latency ms":     f"{r['latency_ms']:.1f}",
            "Cost $":         f"{r['estimated_cost_usd']:.6f}",
        }
        for r in recent
    ]
    st.dataframe(display_rows, use_container_width=True)
else:
    st.info("No requests yet. Send a prompt to POST /route to get started.")

# Auto-refresh every 3 seconds.
# st.rerun() raises RerunException internally — never catch it.
time.sleep(3)
st.rerun()
