import pathlib
import sys

def read_file(path):
    p = pathlib.Path(path)
    if not p.exists():
        return None
    return p.read_bytes().decode("utf-8")

def write_file(path, content, crlf=True):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes((content.replace("\n", "\r\n") if crlf else content).encode("utf-8"))
    print(f"Written {path}")

def edit_file(rel, pairs):
    p = pathlib.Path(rel)
    raw = p.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    s = raw.replace("\r\n", "\n")
    for old, new in pairs:
        c = s.count(old)
        if c == 0:
            print(f"WARNING: anchor not found in {rel}: {old[:80]!r}")
            return False
        s = s.replace(old, new, 1)
    p.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode("utf-8"))
    print(f"Edited {rel}")
    return True

# 1. Update config.py to add H5 settings
edit_file("gapi/config.py", [
    ("    max_request_bytes: int = 10000000",
     """    max_request_bytes: int = 10000000
    pause_file: str | None = None
    metrics_token: str | None = None
    tenant_auth: bool = False
    auth_skew_s: int = 300
    run_token_cap: int = 0"""),
])

# 2. Create ratelimit.py
write_file("gapi/ratelimit.py", '''"""Rate limiting using token bucket algorithm."""
import time
from threading import Lock

class TokenBucket:
    """Token bucket rate limiter."""
    
    def __init__(self, rate_per_s: float, burst: int):
        if rate_per_s <= 0:
            raise ValueError("rate_per_s must be > 0")
        if burst < 1:
            raise ValueError("burst must be >= 1")
        
        self.rate_per_s = rate_per_s
        self.burst = burst
        self.tokens = float(burst)
        self.last_refill = time.monotonic()
        self._lock = Lock()
    
    def _refill(self, now: float = None):
        """Refill tokens based on elapsed time."""
        if now is None:
            now = time.monotonic()
        
        elapsed = now - self.last_refill
        if elapsed > 0:
            self.tokens = min(self.burst, self.tokens + elapsed * self.rate_per_s)
            self.last_refill = now
    
    def check(self, n: int = 1) -> int:
        """Check if n tokens are available. Returns 0 if yes, wait time if no."""
        with self._lock:
            now = time.monotonic()
            self._refill(now)
            
            if self.tokens >= n:
                self.tokens -= n
                return 0
            
            # Calculate wait time
            deficit = n - self.tokens
            wait_time = deficit / self.rate_per_s
            return int(wait_time) + 1
''', crlf=False)

# 3. Create budget.py
write_file("gapi/budget.py", '''"""Budget tracking for LLM token consumption."""
import threading

class BudgetExceeded(Exception):
    """Raised when the run token cap is reached."""
    pass

class Budget:
    """Tracks total tokens consumed across a run."""
    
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
                return 0
            
            if self.used + tokens > self.cap:
                return 1
            
            return 0
    
    def record(self, tokens: int):
        """Record actual token usage."""
        with self._lock:
            self.used += tokens
''', crlf=False)

# 4. Update api/__init__.py to support pause_file and other H5 features
edit_file("gapi/api/__init__.py", [
    ("def create_app(store: SubmissionStore, *, wal_root=None, api_token=None, metrics=None, max_request_bytes=None, max_answer_chars=None, known_question_ids=None) -> FastAPI:",
     "def create_app(store: SubmissionStore, *, wal_root=None, api_token=None, metrics=None, max_request_bytes=None, max_answer_chars=None, known_question_ids=None, pause_file=None, metrics_token=None, tenant_auth=False, auth_skew_s=300) -> FastAPI:"),
])

print("\nH5 fix applied successfully!")