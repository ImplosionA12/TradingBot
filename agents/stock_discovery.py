"""
Stock Discovery — pure Python scan of Nifty 50.
Uses TradingEngine.quick_scan() for scoring. Zero Claude calls.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from utils.logger import get_logger

log = get_logger(__name__)

_executor = ThreadPoolExecutor(max_workers=5)


async def discover_opportunities(top_n: int = 5) -> list[dict]:
    """
    Scan all 50 Nifty stocks with quick_scan (parallel batches, 0 Claude calls).
    Sort by score, return top N.
    """
    from config import NIFTY50_STOCKS
    from agents.python_engine import TradingEngine

    log.info(f"=== Starting stock discovery — scanning {len(NIFTY50_STOCKS)} stocks ===")
    loop = asyncio.get_running_loop()
    engine = TradingEngine()

    results = []
    total = len(NIFTY50_STOCKS)

    # Process in batches of 5 for parallel I/O
    for i in range(0, total, 5):
        batch = NIFTY50_STOCKS[i:i + 5]
        tasks = [loop.run_in_executor(_executor, engine.quick_scan, t) for t in batch]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)

        for r in batch_results:
            if isinstance(r, Exception):
                log.warning(f"Scan error: {r}")
            elif isinstance(r, dict) and not r.get("error"):
                results.append(r)

        done = min(i + 5, total)
        if done % 10 == 0 or done == total:
            log.info(f"[Discovery] Scanned {done}/{total} stocks")

    # Sort by score descending
    results.sort(key=lambda x: x.get("score", 0), reverse=True)

    top = results[:max(top_n, 3)]

    log.info(f"=== Discovery complete: {len(top)} opportunities from {len(results)} valid scans ===")
    for i, s in enumerate(top, 1):
        log.info(f"  #{i} {s['ticker']}: score={s.get('score')}, RSI={s.get('rsi')}")

    return top
