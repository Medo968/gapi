"""Central pricing (C1). Locked by Medo, 2026-12-09.
Provider: SAIL Research. Prices in USD per token.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Pricing:
    input: float
    output: float
    cache_read: float

SAIL_RESEARCH = Pricing(input=0.02e-6, output=0.20e-6, cache_read=0.001e-6)

def cost_usd(prompt_tokens: int, completion_tokens: int, cached_tokens: int, pricing: Pricing) -> float:
    fresh = max(0, prompt_tokens - cached_tokens)
    return (fresh * pricing.input) + (cached_tokens * pricing.cache_read) + (completion_tokens * pricing.output)