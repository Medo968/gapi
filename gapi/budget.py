"""Rate limiting and budget tracking for GAPI."""
import threading


class TokenBucket:
    """Token bucket rate limiter."""
    
    def __init__(self, rate_per_s: float, burst: int):
        if rate_per_s < 0:
            raise ValueError("rate_per_s must be >= 0")
        if burst < 1:
            raise ValueError("burst must be >= 1")
        
        self.rate_per_s = rate_per_s
        self.burst = burst
        self.tokens = float(burst)
        self.last_refill = 0.0
        self._lock = threading.Lock()
    
    def _refill(self, now: float):
        """Refill tokens based on elapsed time."""
        if self.rate_per_s == 0:
            return
        
        elapsed = now - self.last_refill
        if elapsed > 0:
            self.tokens = min(self.burst, self.tokens + elapsed * self.rate_per_s)
            self.last_refill = now
    
    def check(self, n: int = 1) -> int:
        """Check if n tokens are available. Returns 0 if yes, wait time in seconds if no."""
        with self._lock:
            now = time.time()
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


class Budget:
    """Track token usage against a cap."""
    
    def __init__(self, cap: int):
        if cap < 0:
            raise ValueError("cap must be >= 0")
        
        self.cap = cap
        self.used = 0
        self._lock = threading.Lock()
    
    def check(self, tokens: int = 0) -> int:
        """Check if adding tokens would exceed cap. Returns 0 if OK, 1 if would exceed."""
        with self._lock:
            if self.cap == 0:
                return 0  # Unlimited
            
            if self.used + tokens > self.cap:
                return 1  # Would exceed
            
            return 0  # OK
    
    def record(self, tokens: int):
        """Record actual token usage."""
        with self._lock:
            self.used += tokens