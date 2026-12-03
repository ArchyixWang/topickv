"""Exact budget matching for external KV-compression baselines."""

from __future__ import annotations

import math


def topic_kv_local_tokens(prompt_tokens: int, offload_ratio: float) -> int:
    """Return prompt tokens that remain on GPU after Topic-KV middle offload."""

    if prompt_tokens <= 0:
        raise ValueError("prompt_tokens must be positive")
    if not 0.0 <= offload_ratio <= 1.0:
        raise ValueError("offload_ratio must be between 0 and 1")
    return prompt_tokens - int(prompt_tokens * offload_ratio)


def matched_retained_tokens(
    prompt_tokens: int,
    offload_ratio: float,
    retrieved_budget: int,
) -> int:
    """Match per-head visible KV positions: local tokens plus retrieved positions."""

    if retrieved_budget < 0:
        raise ValueError("retrieved_budget must be non-negative")
    return min(
        prompt_tokens,
        topic_kv_local_tokens(prompt_tokens, offload_ratio) + retrieved_budget,
    )


def compression_ratio_for_target(prompt_tokens: int, target_tokens: int) -> float:
    """Return a ratio that kvpress floors to exactly ``target_tokens``."""

    if prompt_tokens <= 0:
        raise ValueError("prompt_tokens must be positive")
    if not 1 <= target_tokens <= prompt_tokens:
        raise ValueError("target_tokens must be in [1, prompt_tokens]")

    ratio = 1.0 - target_tokens / prompt_tokens
    kept = int(prompt_tokens * (1.0 - ratio))
    while kept < target_tokens:
        ratio = math.nextafter(ratio, -math.inf)
        kept = int(prompt_tokens * (1.0 - ratio))
    while kept > target_tokens:
        ratio = math.nextafter(ratio, math.inf)
        kept = int(prompt_tokens * (1.0 - ratio))
    if not 0.0 <= ratio < 1.0:
        raise AssertionError(f"invalid compression ratio: {ratio}")
    return ratio

