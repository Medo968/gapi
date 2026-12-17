"""Provider switch: ModelRun + DeepSeek V4.1 Flash 1214.

Pins the new defaults and the ModelRun price table. Prices come from the
OpenRouter provider list pasted 2026-12-17; confirm with a live smoke run
before trusting cost_usd in production.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import pytest

from gapi import llm, pricing

pytestmark = pytest.mark.synthetic


def test_default_provider_slug_is_modelrun():
    assert llm.DEFAULT_PROVIDER_SLUG == "modelrun"


def test_default_openrouter_model_is_1214():
    assert llm.DEFAULT_OPENROUTER_MODEL == "deepseek/deepseek-v4.1-flash-1214"


def test_modelrun_pricing_is_registered():
    p = pricing.pricing_for_provider("modelrun")
    assert p is not None
    assert p.input == pytest.approx(0.035e-6)
    assert p.output == pytest.approx(0.22e-6)
    assert p.cache_read == pytest.approx(0.001e-6)


def test_sail_pricing_still_registered():
    assert pricing.pricing_for_provider("sail-research") is pricing.SAIL_RESEARCH


def test_unknown_provider_has_no_pricing():
    assert pricing.pricing_for_provider("nope") is None
