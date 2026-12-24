"""Central pricing (C1). Locked by Medo, 2026-12-09.
Providers: SAIL Research, ModelRun. Prices in USD per token.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Pricing:
    input: float
    output: float
    cache_read: float

SAIL_RESEARCH = Pricing(input=0.02e-6, output=0.20e-6, cache_read=0.001e-6)

# ModelRun pricing for DeepSeek V4.1 Flash 1214, from the OpenRouter provider
# list pasted 2026-12-17. NOT yet confirmed by a live smoke run - treat
# cost_usd as provisional until smoke_t7.py --provider openrouter has run
# against modelrun.
MODELRUN = Pricing(input=0.035e-6, output=0.22e-6, cache_read=0.001e-6)

_PROVIDER_PRICING = {
    "sail-research": SAIL_RESEARCH,
    "modelrun": MODELRUN,
    # Task 7: Together serves the same DeepSeek V4.1 Flash 1214 model; rates
    # aliased to the modelrun entry, provisional until a live smoke confirms.
    "together": MODELRUN,
}


def pricing_for_provider(provider: str) -> Pricing | None:
    """Look up the pricing table for a provider slug (None if unknown)."""
    return _PROVIDER_PRICING.get(provider)

def cost_usd(prompt_tokens: int, completion_tokens: int, cached_tokens: int, pricing: Pricing) -> float:
    fresh = max(0, prompt_tokens - cached_tokens)
    return (fresh * pricing.input) + (cached_tokens * pricing.cache_read) + (completion_tokens * pricing.output)