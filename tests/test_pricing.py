"""C1 — pricing tests. Written before verification."""
import pytest
from gapi.pricing import Pricing, SAIL_RESEARCH, cost_usd

def test_sail_research_prices():
    assert SAIL_RESEARCH.input == pytest.approx(0.02e-6)
    assert SAIL_RESEARCH.output == pytest.approx(0.20e-6)
    assert SAIL_RESEARCH.cache_read == pytest.approx(0.001e-6)

def test_cost_usd_fresh_only():
    assert cost_usd(1_000_000, 0, 0, SAIL_RESEARCH) == pytest.approx(0.02)

def test_cost_usd_output_only():
    assert cost_usd(0, 1_000_000, 0, SAIL_RESEARCH) == pytest.approx(0.20)

def test_cost_usd_cached_only():
    assert cost_usd(1_000_000, 0, 1_000_000, SAIL_RESEARCH) == pytest.approx(0.001)

def test_cost_usd_mixed():
    expected = (500_000 * 0.02e-6) + (500_000 * 0.001e-6) + (100_000 * 0.20e-6)
    assert cost_usd(1_000_000, 100_000, 500_000, SAIL_RESEARCH) == pytest.approx(expected)

def test_cost_usd_zero():
    assert cost_usd(0, 0, 0, SAIL_RESEARCH) == 0.0

def test_cost_usd_cached_greater_than_prompt_does_not_go_negative():
    expected = 200 * SAIL_RESEARCH.cache_read
    assert cost_usd(100, 0, 200, SAIL_RESEARCH) == pytest.approx(expected)