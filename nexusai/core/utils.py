from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from datetime import UTC, datetime


def stable_id(*parts: str) -> str:
    joined = "::".join(parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    chunks = re.split(r"(?<=[.!?])\s+", normalize_space(text))
    return [chunk.strip() for chunk in chunks if len(chunk.strip()) > 20]


def keyword_overlap(left: str, right: str) -> float:
    left_words = _keywords(left)
    right_words = _keywords(right)
    if not left_words or not right_words:
        return 0.0
    return len(left_words & right_words) / len(left_words | right_words)


def freshness_score(published_at: datetime | None) -> float:
    if published_at is None:
        return 0.55
    age_days = max((datetime.now(UTC) - published_at).days, 0)
    if age_days <= 30:
        return 1.0
    if age_days <= 365:
        return 0.85
    if age_days <= 365 * 3:
        return 0.70
    return 0.50


def unique_by_text(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        key = normalize_space(item).lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(normalize_space(item))
    return unique


def _keywords(text: str) -> set[str]:
    stopwords = {
        "about",
        "after",
        "also",
        "and",
        "are",
        "because",
        "between",
        "from",
        "have",
        "into",
        "that",
        "the",
        "their",
        "this",
        "with",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
    }
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", text.lower())
    return {word for word in words if word not in stopwords}
