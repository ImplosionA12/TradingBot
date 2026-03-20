"""
Rate limiter and analysis cache.
Prevents API abuse and avoids redundant analysis of the same ticker.
Thread-safe for use with asyncio + thread pool executors.
"""
import threading
import time
from utils.logger import get_logger

log = get_logger(__name__)

# Max cached tickers before evicting oldest entries
_MAX_CACHE_SIZE = 100


class RateLimiter:
    """Token bucket rate limiter for per-user and global throttling."""

    def __init__(self, per_user_cooldown: int = 60, global_max_per_5min: int = 10):
        """
        Args:
            per_user_cooldown: Minimum seconds between analyses for same user
            global_max_per_5min: Max analyses across all users in 5 minutes
        """
        self._lock = threading.Lock()
        self._user_last_request: dict[int, float] = {}
        self._global_requests: list[float] = []
        self._per_user_cooldown = per_user_cooldown
        self._global_max = global_max_per_5min
        self._global_window = 300  # 5 minutes

    def check(self, user_id: int) -> tuple[bool, str]:
        """
        Check if a request is allowed.
        Returns (allowed, message).
        """
        now = time.time()

        with self._lock:
            # Per-user cooldown
            last = self._user_last_request.get(user_id, 0)
            elapsed = now - last
            if elapsed < self._per_user_cooldown:
                remaining = int(self._per_user_cooldown - elapsed)
                return False, f"Please wait {remaining}s before next analysis"

            # Global rate limit
            self._global_requests = [t for t in self._global_requests if now - t < self._global_window]
            if len(self._global_requests) >= self._global_max:
                return False, "Bot is busy — too many analyses in progress. Try again in a few minutes."

        return True, "OK"

    def check_and_record(self, user_id: int) -> tuple[bool, str]:
        """
        Atomically check if a request is allowed and record it.
        Prevents TOCTOU race between check() and record().
        """
        now = time.time()

        with self._lock:
            # Per-user cooldown
            last = self._user_last_request.get(user_id, 0)
            elapsed = now - last
            if elapsed < self._per_user_cooldown:
                remaining = int(self._per_user_cooldown - elapsed)
                return False, f"Please wait {remaining}s before next analysis"

            # Global rate limit
            self._global_requests = [t for t in self._global_requests if now - t < self._global_window]
            if len(self._global_requests) >= self._global_max:
                return False, "Bot is busy — too many analyses in progress. Try again in a few minutes."

            # Record atomically
            self._user_last_request[user_id] = now
            self._global_requests.append(now)

        return True, "OK"

    def record(self, user_id: int):
        """Record that a request was made."""
        now = time.time()
        with self._lock:
            self._user_last_request[user_id] = now
            self._global_requests.append(now)


class AnalysisCache:
    """Cache recent analysis results to avoid redundant Claude API calls."""

    def __init__(self, ttl: int = 900):
        """
        Args:
            ttl: Time-to-live in seconds (default 15 minutes)
        """
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[dict, float]] = {}
        self._ttl = ttl

    def get(self, ticker: str) -> dict | None:
        """Get cached analysis if still valid."""
        with self._lock:
            if ticker in self._cache:
                result, ts = self._cache[ticker]
                if time.time() - ts < self._ttl:
                    log.info(f"Cache hit for {ticker} ({int(time.time() - ts)}s old)")
                    result["from_cache"] = True
                    result["cache_age_seconds"] = int(time.time() - ts)
                    return result
                else:
                    del self._cache[ticker]
        return None

    def set(self, ticker: str, result: dict):
        """Cache an analysis result. Evicts oldest if cache exceeds max size."""
        with self._lock:
            self._cache[ticker] = (result, time.time())
            # Evict oldest entries if over limit
            if len(self._cache) > _MAX_CACHE_SIZE:
                oldest = min(self._cache, key=lambda k: self._cache[k][1])
                del self._cache[oldest]
        log.info(f"Cached analysis for {ticker}")

    def invalidate(self, ticker: str = None):
        """Clear cache for a ticker, or all if ticker is None."""
        with self._lock:
            if ticker:
                self._cache.pop(ticker, None)
            else:
                self._cache.clear()


# Global instances
rate_limiter = RateLimiter()
analysis_cache = AnalysisCache()
