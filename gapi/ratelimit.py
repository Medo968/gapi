"""Rate limiting using token bucket algorithm."""
import time
from threading import Lock

class TokenBucket:
    """Token bucket rate limiter.

    Allows `burst` tokens initially, refills at `rate_per_s` tokens per second,
    up to a maximum of `burst` tokens.
    """

    def __init__(self, rate_per_s: float, burst: int, clock=None):
        if rate_per_s < 0:
            raise ValueError("rate_per_s must be >= 0")
        if burst < 1:
            raise ValueError("burst must be >= 1")
        
        self.rate_per_s = rate_per_s
        self.burst = burst
        self.tokens = float(burst)
        self._clock = clock or time.monotonic
        self.last_refill = self._clock()
        self._lock = Lock()
    
    def _refill(self, now: float = None):
        """Refill tokens based on elapsed time."""
        if self.rate_per_s == 0:
            return
        
        if now is None:
            now = self._clock()
            
        elapsed = now - self.last_refill
        if elapsed > 0:
            self.tokens = min(self.burst, self.tokens + elapsed * self.rate_per_s)
            self.last_refill = now
    
    def check(self, n: int = 1) -> int:
        """Check if n tokens are available. Returns 0 if yes, wait time in seconds if no."""
        with self._lock:
            now = time.monotonic()
            self._refill(now)
            
            if self.tokens >= n:
                self.tokens -= n
                return 0
            
            # Calculate wait time
            if self.rate_per_s == 0:
                return -1  # No refill, will never have tokens
            
            deficit = n - self.tokens
            wait_time = deficit / self.rate_per_s
            return int(wait_time) + 1