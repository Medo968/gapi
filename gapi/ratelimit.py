"""Rate limiting using token bucket algorithm (local in-memory or Redis-backed global)."""
import math
import time
from threading import Lock

_REDIS_TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local rate = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])
local now = tonumber(ARGV[4])

local data = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(data[1])
local last_ts = tonumber(data[2])

if tokens == nil then
  tokens = burst
  last_ts = now
end

if rate > 0 then
  local elapsed = now - last_ts
  if elapsed > 0 then
    tokens = math.min(burst, tokens + elapsed * rate)
    last_ts = now
  end
end

local wait = 0
if tokens >= cost then
  tokens = tokens - cost
else
  if rate == 0 then
    wait = 3600
  else
    wait = math.max(1, math.ceil((cost - tokens) / rate))
  end
end

redis.call('HMSET', key, 'tokens', tokens, 'ts', last_ts)
local ttl = 3600
if rate > 0 then
  ttl = math.max(60, math.ceil(burst / rate) * 2)
end
redis.call('EXPIRE', key, ttl)
return wait
"""


class TokenBucket:
    """In-memory token bucket rate limiter (single process).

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
        self._lock = Lock()
        with self._lock:
            self.last_refill = self._clock()

    def _refill(self, now: float | None = None):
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
            now = self._clock()
            self._refill(now)

            if self.tokens >= n:
                self.tokens -= n
                return 0

            if self.rate_per_s == 0:
                return 3600

            deficit = n - self.tokens
            wait_time = deficit / self.rate_per_s
            return max(1, math.ceil(wait_time))


class RedisTokenBucket:
    """Shared atomic Redis token bucket for multi-worker / multi-replica API deployments.

    Falls back to a local TokenBucket if Redis is temporarily unavailable.
    """

    def __init__(
        self,
        redis_client,
        tenant_id: str,
        rate_per_s: float,
        burst: int,
        *,
        key_prefix: str = "gapi:rl:",
        clock=None,
    ):
        if rate_per_s < 0:
            raise ValueError("rate_per_s must be >= 0")
        if burst < 1:
            raise ValueError("burst must be >= 1")
        self.redis = redis_client
        self.key = f"{key_prefix}{tenant_id}"
        self.rate_per_s = rate_per_s
        self.burst = burst
        self._clock = clock or time.time
        self._fallback = TokenBucket(rate_per_s, burst)

    def check(self, n: int = 1) -> int:
        try:
            now = float(self._clock())
            wait = self.redis.eval(
                _REDIS_TOKEN_BUCKET_LUA,
                1,
                self.key,
                self.rate_per_s,
                self.burst,
                n,
                now,
            )
            return int(wait)
        except Exception:
            return self._fallback.check(n)


def build_redis_client_from_env(env=None):
    """Return a Redis client if GAPI_REDIS_URL is configured and redis-py is installed."""
    import os
    source = os.environ if env is None else env
    url = (source.get("GAPI_REDIS_URL") or "").strip()
    if not url:
        return None
    try:
        import redis
        return redis.from_url(url, decode_responses=True, socket_timeout=1.5, socket_connect_timeout=1.5)
    except Exception:
        return None
