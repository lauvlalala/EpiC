"""Reflection-marker lexicon and density metric (Table 4 / Section 3)."""

import re

PATTERNS: dict[str, re.Pattern[str]] = {
    "wait": re.compile(r"\bwait\b", re.IGNORECASE),
    "hmm": re.compile(r"\bhmm+\b", re.IGNORECASE),
    "check": re.compile(r"\b(check|checking|recheck|double[- ]check)\b", re.IGNORECASE),
    "verify": re.compile(r"\b(verify|verifying|verification)\b", re.IGNORECASE),
    "however": re.compile(r"\bhowever\b", re.IGNORECASE),
    "alternatively": re.compile(r"\balternatively\b", re.IGNORECASE),
    "maybe": re.compile(r"\b(maybe|perhaps)\b", re.IGNORECASE),
    "let_me": re.compile(r"\blet me\b", re.IGNORECASE),
}


def count_reflections(text: str, n_tokens: int) -> dict:
    """Count reflective markers and compute density per 1,000 generated tokens."""
    counts = {name: len(pattern.findall(text)) for name, pattern in PATTERNS.items()}
    total = sum(counts.values())
    per_1k = 1000.0 * total / max(int(n_tokens), 1)
    return {
        "counts": counts,
        "total": total,
        "per_1k": per_1k,
    }
