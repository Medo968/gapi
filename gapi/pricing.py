"""Central pricing (C1). Prices in USD per token.

Updated with live OpenRouter/Wafer and DeepSeek Direct rates.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Pricing:
    input: float
    output: float
    cache_read: float


SAIL_RESEARCH = Pricing(input=0.02e-6, output=0.20e-6, cache_read=0.001e-6)

# ModelRun pricing for DeepSeek V4.1 Flash 1214 (OpenRouter provider list, 2026-12-17).
MODELRUN = Pricing(input=0.035e-6, output=0.22e-6, cache_read=0.001e-6)

# Live Wafer OpenRouter rate ($0.066 in / $0.50 out / $0.0065 cache per 1M tokens).
WAFER = Pricing(input=0.066e-6, output=0.50e-6, cache_read=0.0065e-6)

# DeepSeek Direct off-peak rate (deepseek-flash: $0.15 miss / $0.003 hit / $0.60 out per 1M).
DEEPSEEK_DIRECT_OFFPEAK = Pricing(input=0.15e-6, output=0.60e-6, cache_read=0.003e-6)

# Google Gemini 2.5 Flash-Lite Batch API rate ($0.05 in / $0.20 out per 1M tokens).
GOOGLE_GEMINI_BATCH_LITE = Pricing(input=0.05e-6, output=0.20e-6, cache_read=0.005e-6)

_PROVIDER_PRICING = {
    "sail-research": SAIL_RESEARCH,
    "modelrun": MODELRUN,
    "together": MODELRUN,
    "wafer": WAFER,
    "deepseek_direct": DEEPSEEK_DIRECT_OFFPEAK,
    "deepseek": DEEPSEEK_DIRECT_OFFPEAK,
    "google_ai_studio": GOOGLE_GEMINI_BATCH_LITE,
    "google": GOOGLE_GEMINI_BATCH_LITE,
    "gemini": GOOGLE_GEMINI_BATCH_LITE,
}


def pricing_for_provider(provider: str) -> Pricing | None:
    """Look up the pricing table for a provider slug (None if unknown)."""
    return _PROVIDER_PRICING.get(provider)


def cost_usd(prompt_tokens: int, completion_tokens: int, cached_tokens: int, pricing: Pricing) -> float:
    fresh = max(0, prompt_tokens - cached_tokens)
    return (fresh * pricing.input) + (cached_tokens * pricing.cache_read) + (completion_tokens * pricing.output)
