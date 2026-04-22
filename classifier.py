WORD_THRESHOLD = 50

# Multi-word phrases must precede their single-word components so substring
# scanning matches the most specific phrase first.
KEYWORDS = [
    "step by step",
    "how does",
    "explain",
    "compare",
    "analyze",
    "reason",
    "why",
    "summarize",
    "evaluate",
    "critique",
]


def classify_prompt(prompt: str) -> dict:
    lower = prompt.lower().strip()
    word_count = len(prompt.split())

    matched_keyword = None
    for kw in KEYWORDS:
        if kw in lower:
            matched_keyword = kw
            break

    is_long = word_count >= WORD_THRESHOLD
    has_keyword = matched_keyword is not None

    if not is_long and not has_keyword:
        return {
            "complexity": "simple",
            "mode": "fast_mode",
            "reason": f"Short prompt ({word_count} words), no reasoning keywords",
        }

    if has_keyword:
        return {
            "complexity": "complex",
            "mode": "thorough_mode",
            "reason": f'Keyword detected: "{matched_keyword}"',
        }

    # Long prompt, no keyword
    return {
        "complexity": "complex",
        "mode": "thorough_mode",
        "reason": f"Long prompt ({word_count} words >= {WORD_THRESHOLD})",
    }
