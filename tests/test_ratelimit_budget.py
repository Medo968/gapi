"""Tests for rate limiting and budget tracking."""
import pytest
from gapi.ratelimit import TokenBucket
from gapi.budget import Budget, BudgetExceeded

class TestTokenBucket:
    def test_basic_allow(self):
        tb = TokenBucket(10.0, 5)
        assert tb.check(3) == 0
    
    def test_basic_deny(self):
        tb = TokenBucket(10.0, 5)
        tb.check(5)  # Use all tokens
        result = tb.check(5)
        assert result > 0  # Should return wait time
    
    def test_refill(self):
        tb = TokenBucket(10.0, 5)
        tb.check(5)
        tb._refill() # Just call it to ensure no crash
        assert tb.tokens <= 5.0

    def test_zero_rate(self):
        """Zero rate means no refill, but initial burst still works."""
        tb = TokenBucket(0.0, 5)
        assert tb.check(3) == 0  # Can use initial burst
        tb.check(2)  # Use remaining
        result = tb.check(1)
        assert result == 3600  # Sentinel when rate_per_s == 0


class TestBudget:
    def test_basic_track(self):
        b = Budget(1000)
        assert b.check(100) == 0
        b.record(100)
        assert b.used == 100
    
    def test_basic_deny(self):
        b = Budget(100)
        assert b.check(100) == 0
        b.record(100)
        assert b.check(1) == 1  # Would exceed
    
    def test_zero_limit(self):
        """Zero cap means unlimited."""
        b = Budget(0)
        assert b.check(1000000) == 0
    
    def test_multiple_checks(self):
        b = Budget(1000)
        assert b.check(100) == 0
        b.record(100)
        assert b.check(200) == 0
        b.record(200)
        assert b.check(800) == 1  # Would exceed (300 + 800 > 1000)