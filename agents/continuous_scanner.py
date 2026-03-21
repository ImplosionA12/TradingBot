"""
Continuous Market Scanner — runs during market hours (9:45 AM - 3:15 PM IST).

Cycles through all ~500 stocks non-stop, alerts on Telegram when:
- A stock triggers BUY or STRONG BUY with all filters passing
- A previously alerted stock upgrades (WATCH -> BUY, BUY -> STRONG BUY)

Cooldown: won't re-alert the same stock within 30 min unless signal strengthens.
Resets all alerts at start of each day.
"""
import asyncio
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta

from utils.logger import get_logger

log = get_logger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))

_executor = ThreadPoolExecutor(max_workers=8)

# Scanner state — protected by _state_lock for thread-safe access
_state_lock = threading.Lock()
_running = False
_task: asyncio.Task | None = None
_alerted: dict[str, dict] = {}  # ticker -> {"signal": str, "time": float, "score": float}
_scan_stats = {"cycle": 0, "last_cycle_time": 0, "stocks_scanned": 0, "alerts_sent": 0, "current_ticker": ""}
_alert_cooldown = 1800  # 30 minutes

# Signal strength for upgrade detection
_SIGNAL_RANK = {"HOLD": 0, "WATCH": 1, "BUY": 2, "STRONG BUY": 3}


def _is_market_hours() -> bool:
    """Check if within scanning hours (9:45 AM - 3:15 PM IST)."""
    now = datetime.now(IST)
    hour, minute = now.hour, now.minute
    t = hour * 60 + minute
    return 9 * 60 + 45 <= t <= 15 * 60 + 15


def _is_market_day() -> bool:
    """Check if today is a trading day."""
    from utils.market_hours import NSE_HOLIDAYS
    now = datetime.now(IST)
    if now.weekday() >= 5:
        return False
    return now.strftime("%Y-%m-%d") not in NSE_HOLIDAYS


def _should_alert(ticker: str, signal: str, score: float) -> bool:
    """Check if we should send an alert for this stock (thread-safe)."""
    if signal not in ("BUY", "STRONG BUY"):
        return False

    with _state_lock:
        prev = _alerted.get(ticker)
        if not prev:
            return True

        # Cooldown not expired — only alert if signal upgraded
        elapsed = time.time() - prev["time"]
        if elapsed < _alert_cooldown:
            prev_rank = _SIGNAL_RANK.get(prev["signal"], 0)
            curr_rank = _SIGNAL_RANK.get(signal, 0)
            return curr_rank > prev_rank  # Upgrade: WATCH->BUY or BUY->STRONG BUY

    # Cooldown expired — alert again
    return True


def _record_alert(ticker: str, signal: str, score: float):
    """Record that we alerted for this stock (thread-safe)."""
    with _state_lock:
        _alerted[ticker] = {"signal": signal, "time": time.time(), "score": score}


def _reset_daily():
    """Reset alerts at start of new day."""
    with _state_lock:
        _alerted.clear()
        _scan_stats["cycle"] = 0
        _scan_stats["alerts_sent"] = 0
    log.info("[Scanner] Daily reset — cleared all alerts")


async def _send_alert(ticker: str, result: dict, regime: dict | None):
    """Send a Telegram alert for a triggered stock."""
    try:
        from utils.scheduler import _send_telegram

        signal = result.get("signal", "BUY")
        score = result.get("total_score", 0)
        tech_score = result.get("technical_score", 0)
        price = result.get("entry_price") or result.get("live_price", {}).get("last_price")
        sl = result.get("stop_loss")
        target = result.get("target_price")
        trend = result.get("trend", "N/A")
        rr = result.get("risk_reward_ratio")
        pos_pct = result.get("position_size_percent")
        entry_window = result.get("entry_window")
        company = result.get("company_name", ticker.replace(".NS", ""))

        emoji = "\U0001f7e2\U0001f7e2" if signal == "STRONG BUY" else "\U0001f7e2"

        msg = f"{emoji} **LIVE ALERT: {signal}**\n"
        msg += f"**{company}** ({ticker})\n\n"
        msg += f"Score: {score}/10 | Tech: {tech_score}/10\n"
        msg += f"Trend: {trend}\n"

        if price:
            msg += f"\nEntry: \u20b9{float(price):,.2f}"
        if sl:
            msg += f" | SL: \u20b9{float(sl):,.2f}"
        if target:
            msg += f" | Target: \u20b9{float(target):,.2f}"
        if rr:
            msg += f"\nR:R = {rr}"
        if pos_pct:
            msg += f" | Position: {pos_pct:.1f}%"
        msg += "\n"

        # Filters status
        filters = result.get("signal_filters", {})
        if filters:
            checks = []
            for k, v in filters.items():
                checks.append(f"\u2705 {k}" if v else f"\u274c {k}")
            msg += f"\nFilters: {' | '.join(checks)}\n"

        # Market regime
        if regime and regime.get("regime") != "NORMAL":
            msg += f"\n\u26a0\ufe0f Market: {regime.get('regime', 'N/A')} (VIX: {regime.get('vix', 'N/A')})\n"

        if entry_window:
            msg += f"\n{entry_window}\n"

        # Top reasons
        reasons = result.get("technical_reasons", [])[:3]
        if reasons:
            msg += f"\n{', '.join(reasons)}"

        await _send_telegram(msg)
        with _state_lock:
            _scan_stats["alerts_sent"] += 1
        log.info(f"[Scanner] ALERT sent: {ticker} = {signal} (score {score})")

    except Exception as e:
        log.error(f"[Scanner] Failed to send alert for {ticker}: {e}")


async def _run_scan_cycle(universe: list[str]):
    """Run one full scan cycle through all stocks."""
    from agents.python_engine import TradingEngine

    loop = asyncio.get_running_loop()
    engine = TradingEngine()

    # Fetch market regime once per cycle
    regime = await loop.run_in_executor(_executor, engine._fetch_market_regime)

    cycle_start = time.time()
    _scan_stats["cycle"] += 1
    scanned = 0

    # Process in batches
    batch_size = 10
    for i in range(0, len(universe), batch_size):
        if not _running or not _is_market_hours():
            break

        batch = universe[i:i + batch_size]

        def _scan_one(ticker):
            try:
                return engine.quick_scan(ticker)
            except Exception as e:
                log.debug(f"[Scanner] Error scanning {ticker}: {e}")
                return None

        tasks = [loop.run_in_executor(_executor, _scan_one, t) for t in batch]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for ticker, r in zip(batch, results):
            if isinstance(r, Exception) or r is None:
                continue
            if not isinstance(r, dict):
                continue

            scanned += 1
            _scan_stats["current_ticker"] = ticker
            signal = r.get("signal", "HOLD")
            score = r.get("score", 0)

            if _should_alert(ticker, signal, score):
                # Run full analysis for the alert
                try:
                    full_result = await loop.run_in_executor(_executor, engine.analyze, ticker)
                    full_signal = full_result.get("signal", "HOLD")

                    # Verify full analysis still confirms signal
                    if full_signal in ("BUY", "STRONG BUY"):
                        await _send_alert(ticker, full_result, regime)
                        _record_alert(ticker, full_signal, full_result.get("total_score", 0))
                except Exception as e:
                    log.warning(f"[Scanner] Full analysis failed for {ticker}: {e}")

        # Small delay between batches to avoid hammering yfinance
        await asyncio.sleep(0.5)

    elapsed = time.time() - cycle_start
    _scan_stats["stocks_scanned"] = scanned
    _scan_stats["last_cycle_time"] = round(elapsed, 1)
    log.info(f"[Scanner] Cycle #{_scan_stats['cycle']} complete: {scanned} stocks in {elapsed:.1f}s, {_scan_stats['alerts_sent']} alerts total")


async def _scanner_loop():
    """Main scanner loop — runs continuously during market hours."""
    from data.stock_lists import get_nifty500
    from config import NIFTY50_STOCKS

    log.info("[Scanner] Continuous scanner started")
    last_date = None

    while _running:
        now = datetime.now(IST)

        # Daily reset
        if last_date != now.date():
            _reset_daily()
            last_date = now.date()

        if not _is_market_day():
            log.debug("[Scanner] Not a market day, sleeping 60s")
            await asyncio.sleep(60)
            continue

        if not _is_market_hours():
            log.debug("[Scanner] Outside market hours, sleeping 30s")
            await asyncio.sleep(30)
            continue

        try:
            # Alternate: Nifty 50 every cycle, full 500 every 3rd cycle
            # cycle counter is incremented inside _run_scan_cycle, so check +1
            if _scan_stats["cycle"] > 0 and (_scan_stats["cycle"] + 1) % 3 == 0:
                universe = get_nifty500()
                log.info(f"[Scanner] Full scan: {len(universe)} stocks")
            else:
                universe = list(NIFTY50_STOCKS)
                log.info(f"[Scanner] Quick scan: {len(universe)} stocks")

            await _run_scan_cycle(universe)

        except Exception as e:
            log.error(f"[Scanner] Cycle error: {e}")
            await asyncio.sleep(10)

        # Brief pause between cycles
        await asyncio.sleep(5)

    log.info("[Scanner] Continuous scanner stopped")


def start_continuous_scanner():
    """Start the continuous scanner (call from async context)."""
    global _running, _task
    if _running:
        log.warning("[Scanner] Already running")
        return

    _running = True
    _task = asyncio.ensure_future(_scanner_loop())
    log.info("[Scanner] Continuous scanner launched")


def stop_continuous_scanner():
    """Stop the continuous scanner."""
    global _running, _task
    _running = False
    if _task and not _task.done():
        _task.cancel()
    _task = None
    log.info("[Scanner] Continuous scanner stopped")


def get_scanner_status() -> dict:
    """Get current scanner status for /status command."""
    return {
        "running": _running,
        "cycle": _scan_stats["cycle"],
        "stocks_scanned": _scan_stats["stocks_scanned"],
        "last_cycle_time": _scan_stats["last_cycle_time"],
        "alerts_sent": _scan_stats["alerts_sent"],
        "alerted_stocks": len(_alerted),
        "current_ticker": _scan_stats["current_ticker"],
        "market_hours": _is_market_hours(),
        "market_day": _is_market_day(),
    }
