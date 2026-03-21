"""
Telegram bot handlers using Pyrogram.
Async-native with rate limiting, auto-trade monitoring, and full command set.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pyrogram import Client, filters
from pyrogram.types import Message
from config import (
    TELEGRAM_API_ID, TELEGRAM_API_HASH, TELEGRAM_BOT_TOKEN,
    ALLOWED_USER_ID, NIFTY50_STOCKS,
)
from utils.logger import get_logger
from utils.rate_limiter import rate_limiter, analysis_cache

log = get_logger(__name__)

_executor = ThreadPoolExecutor(max_workers=3)

# Per-trade locks to prevent race conditions between monitor and user commands
_trade_locks: dict[int, asyncio.Lock] = {}


def _get_trade_lock(trade_id: int) -> asyncio.Lock:
    """Get or create an asyncio.Lock for a specific trade ID."""
    if trade_id not in _trade_locks:
        _trade_locks[trade_id] = asyncio.Lock()
    return _trade_locks[trade_id]


def _cleanup_trade_lock(trade_id: int):
    """Remove lock for a closed trade to prevent memory leak."""
    _trade_locks.pop(trade_id, None)


# Initialize Pyrogram client
app = Client(
    "trading_bot",
    api_id=int(TELEGRAM_API_ID),
    api_hash=TELEGRAM_API_HASH,
    bot_token=TELEGRAM_BOT_TOKEN,
)

# Background monitor task reference
_monitor_task = None


async def _send_critical_message(text: str, retries: int = 3):
    """Send a critical notification with retry. Used for stop-loss/target alerts."""
    for attempt in range(retries):
        try:
            await app.send_message(ALLOWED_USER_ID, text)
            return
        except Exception as e:
            log.error(f"Critical message send failed (attempt {attempt + 1}/{retries}): {e}")
            if attempt < retries - 1:
                await asyncio.sleep(2 ** attempt)  # 1s, 2s backoff
    log.error(f"CRITICAL: Failed to deliver alert after {retries} attempts: {text[:100]}")


def is_authorized(message: Message) -> bool:
    if not message.from_user:
        return False
    return message.from_user.id == ALLOWED_USER_ID


async def _send_safe(message: Message, text: str):
    try:
        if len(text) > 4096:
            text = text[:4090] + "\n..."
        await message.reply_text(text)
    except Exception as e:
        log.error(f"Failed to send message: {e}")


# === BACKGROUND POSITION MONITOR ===

async def _monitor_positions():
    """Background task: check open positions, update trailing SL, auto-close on SL/TP hits."""
    await asyncio.sleep(10)  # Startup delay to let Angel One authenticate
    while True:
        try:
            from config import POSITION_MONITOR_INTERVAL
            from utils.market_hours import is_market_open

            if not is_market_open():
                await asyncio.sleep(60)  # Check less frequently outside market hours
                continue

            await asyncio.sleep(POSITION_MONITOR_INTERVAL)

            from trading.paper_trade import get_portfolio_summary, close_position
            from memory.db import update_trailing_sl

            loop = asyncio.get_running_loop()
            portfolio = await loop.run_in_executor(_executor, get_portfolio_summary)

            for pos in portfolio.get("open_positions", []):
                current = pos.get("current_price")
                if not current:
                    continue

                trade_id = pos["id"]
                lock = _get_trade_lock(trade_id)

                async with lock:
                    # Update trailing stop loss
                    trailing = pos.get("trailing_sl") or pos.get("stop_loss")
                    new_trailing = await loop.run_in_executor(
                        _executor, update_trailing_sl, trade_id, current)
                    if new_trailing and trailing and new_trailing != trailing:
                        log.info(f"Trailing SL for {pos['ticker']}: {trailing} → {new_trailing}")

                    # Check trailing SL hit (use the stricter of original SL or trailing SL)
                    effective_sl = max(pos.get("stop_loss") or 0, new_trailing or 0) if pos["direction"] == "BUY" else min(pos.get("stop_loss") or float("inf"), new_trailing or float("inf"))

                    sl_hit = False
                    if pos["direction"] == "BUY" and effective_sl and current <= effective_sl:
                        sl_hit = True
                    elif pos["direction"] == "SELL" and effective_sl and current >= effective_sl:
                        sl_hit = True

                    if sl_hit:
                        reason = "trailing_sl_hit" if new_trailing and new_trailing != pos.get("stop_loss") else "stop_loss_hit"
                        result = await loop.run_in_executor(
                            _executor, close_position, trade_id, current, reason)
                        if result.get("success"):
                            _cleanup_trade_lock(trade_id)
                            log.info(f"Auto-closed {pos['ticker']} — {reason}")
                            emoji = "\U0001f6a8" if "stop" in reason else "\U0001f4c9"
                            costs_line = f"\nCosts: \u20b9{result.get('trading_costs', 0):,.2f}" if result.get('trading_costs') else ""
                            await _send_critical_message(
                                f"{emoji} **{'TRAILING ' if 'trailing' in reason else ''}STOP LOSS HIT** — {pos['ticker']}\n"
                                f"Closed at \u20b9{current:,.2f}\n"
                                f"Gross P&L: \u20b9{result.get('pnl', 0):,.2f} ({result.get('pnl_percent', 0):+.1f}%)\n"
                                f"Net P&L: \u20b9{result.get('net_pnl', 0):,.2f} ({result.get('net_pnl_percent', 0):+.1f}%)"
                                f"{costs_line}"
                            )

                    elif pos.get("target_hit"):
                        result = await loop.run_in_executor(
                            _executor, close_position, trade_id, current, "target_hit")
                        if result.get("success"):
                            _cleanup_trade_lock(trade_id)
                            log.info(f"Auto-closed {pos['ticker']} at target")
                            costs_line = f"\nCosts: \u20b9{result.get('trading_costs', 0):,.2f}" if result.get('trading_costs') else ""
                            await _send_critical_message(
                                f"\U0001f389 **TARGET HIT** — {pos['ticker']}\n"
                                f"Closed at \u20b9{current:,.2f}\n"
                                f"Gross P&L: \u20b9{result.get('pnl', 0):,.2f} ({result.get('pnl_percent', 0):+.1f}%)\n"
                                f"Net P&L: \u20b9{result.get('net_pnl', 0):,.2f} ({result.get('net_pnl_percent', 0):+.1f}%)"
                                f"{costs_line}"
                            )

        except asyncio.CancelledError:
            log.info("Position monitor stopped")
            break
        except Exception as e:
            log.error(f"Position monitor error: {e}")
            await asyncio.sleep(30)


# === COMMAND HANDLERS ===

@app.on_message(filters.command("start") & filters.private)
async def start_handler(client: Client, message: Message):
    if not is_authorized(message):
        await message.reply_text("\u26d4 Unauthorized access.")
        return

    # Start background position monitor
    global _monitor_task
    if _monitor_task is None or _monitor_task.done():
        _monitor_task = asyncio.create_task(_monitor_positions())
        log.info("Position monitor started")

    # Start scheduler for morning/closing briefings
    try:
        from utils.scheduler import start_scheduler
        start_scheduler(telegram_app=app)
    except Exception as e:
        log.warning(f"Scheduler start failed (non-fatal): {e}")

    # Start continuous market scanner
    try:
        from agents.continuous_scanner import start_continuous_scanner
        start_continuous_scanner()
    except Exception as e:
        log.warning(f"Continuous scanner start failed (non-fatal): {e}")

    await message.reply_text(
        "\U0001f916 **AI Trading Bot**\n\n"
        "I analyze Indian stocks using:\n"
        "\U0001f4ca Python scoring engine (tech + fundamentals + sentiment)\n"
        "\U0001f9e0 AI explanation (1 Claude call per analysis)\n"
        "\U0001f50d Continuous scanner (500 stocks, live alerts)\n\n"
        "\U0001f4c5 Scheduled briefings: 9:00 AM & 3:15 PM IST (weekdays)\n\n"
        "Use /help to see all commands."
    )


@app.on_message(filters.command("help") & filters.private)
async def help_handler(client: Client, message: Message):
    if not is_authorized(message):
        return
    await message.reply_text(
        "\U0001f4d6 **COMMANDS**\n\n"
        "**/analyze TICKER** - Full multi-agent analysis\n"
        "  _Example: /analyze RELIANCE.NS_\n"
        "  Auto-opens paper trade on BUY/SELL signals\n\n"
        "**/screen** - Scan Nifty 50 stocks (~1 min)\n"
        "**/screen100** - Scan Nifty 100 (~2-3 min)\n"
        "**/screen200** - Scan Nifty 200 (~5-6 min)\n"
        "**/screen500** - Scan Nifty 500 (~12-15 min)\n\n"
        "**/portfolio** - View paper trading portfolio\n\n"
        "**/close TRADE_ID** - Close a paper trade\n"
        "  _Example: /close 5_\n\n"
        "**/performance** - Trading performance stats\n"
        "**/stats** - Detailed analytics (win/loss, streaks, drawdown)\n"
        "**/sectors** - Sector momentum + sector P&L\n\n"
        "**/watch TICKER** - Add to watchlist (optional: above:price below:price notes)\n"
        "**/unwatch TICKER** - Remove from watchlist\n"
        "**/watchlist** - View watchlist with prices & alerts\n\n"
        "**/macro** - Macro-economic data\n\n"
        "**/indicators** - India VIX, FII/DII flows\n\n"
        "**/backtest TICKER [1y|2y]** - Backtest strategy on historical data\n\n"
        "**/export** - Download trade history as CSV\n\n"
        "**/status** - System status (Angel One, market, scheduler)\n\n"
        "**/testbrief** - Trigger morning briefing now (testing)\n\n"
        "**/testevening** - Trigger evening analysis now (testing)\n\n"
        "**/help** - Show this message\n\n"
        "\U0001f4a1 **Tips:**\n"
        "\u2022 NSE tickers: add .NS (e.g., TCS.NS)\n"
        "\u2022 BSE tickers: add .BO (e.g., TCS.BO)\n"
        "\u2022 Analysis takes ~10s (Python engine + AI)\n"
        "\u2022 Stop loss / targets auto-close positions\n"
        "\u2022 Same ticker within 15 min uses cached result\n\n"
        "\U0001f4c5 **Scheduled Briefings:**\n"
        "\u2022 \U0001f305 Morning briefing: 9:00 AM IST (weekdays)\n"
        "\u2022 \U0001f4ca Closing briefing: 3:15 PM IST (weekdays)\n"
        "\u2022 \U0001f319 Evening analysis: 8:00 PM IST (weekdays)\n"
        "\u2022 Skips weekends & market holidays automatically"
    )


@app.on_message(filters.command("status") & filters.private)
async def status_handler(client: Client, message: Message):
    """Show bot system status: Angel One connection, market hours, scheduler."""
    if not is_authorized(message):
        return

    from trading.angel_one import is_connected as angel_connected
    from utils.market_hours import is_market_open, market_status
    from config import ANGEL_ONE_ENABLED

    angel_status = "Disabled" if not ANGEL_ONE_ENABLED else ("Connected" if angel_connected() else "Disconnected (using yfinance)")
    angel_emoji = "\u2705" if angel_connected() else ("\u26a0\ufe0f" if ANGEL_ONE_ENABLED else "\u274c")

    mkt = market_status()

    from trading.trade_bridge import get_execution_mode
    trade_mode = get_execution_mode()
    mode_emoji = "\U0001f4b5" if trade_mode == "LIVE" else "\U0001f4dd"

    lines = [
        "\U0001f4ca **System Status**\n",
        f"**Trading Mode:** {mode_emoji} {trade_mode}",
        f"**Market:** {mkt}",
        f"**Angel One:** {angel_emoji} {angel_status}",
        f"**Price source:** {'Angel One (real-time)' if angel_connected() else 'yfinance (delayed)'}",
    ]

    # Show scheduler status
    try:
        from utils.scheduler import _scheduler
        if _scheduler and _scheduler.running:
            lines.append("**Scheduler:** \u2705 Running")
        else:
            lines.append("**Scheduler:** \u274c Not running")
    except Exception:
        lines.append("**Scheduler:** Unknown")

    # Show open positions count
    try:
        from memory.db import get_open_trades
        open_count = len(get_open_trades())
        lines.append(f"**Open positions:** {open_count}")
    except Exception:
        pass

    # Show continuous scanner status
    try:
        from agents.continuous_scanner import get_scanner_status
        ss = get_scanner_status()
        scanner_emoji = "\u2705" if ss["running"] else "\u274c"
        lines.append(f"\n\U0001f50d **Continuous Scanner:** {scanner_emoji} {'Running' if ss['running'] else 'Stopped'}")
        if ss["running"]:
            lines.append(f"  Cycle: #{ss['cycle']} | Last: {ss['last_cycle_time']}s")
            lines.append(f"  Alerts sent today: {ss['alerts_sent']}")
            lines.append(f"  Stocks tracked: {ss['alerted_stocks']}")
            if ss["current_ticker"]:
                lines.append(f"  Scanning: {ss['current_ticker']}")
            lines.append(f"  Market hours: {'Yes' if ss['market_hours'] else 'No'}")
    except Exception:
        pass

    await message.reply_text("\n".join(lines))


@app.on_message(filters.command("testbrief") & filters.private)
async def testbrief_handler(client: Client, message: Message):
    """Manually trigger the full morning briefing pipeline (for testing)."""
    if not is_authorized(message):
        return

    status_msg = await message.reply_text(
        "\U0001f9ea **Running morning briefing (test mode)...**\n"
        "This may take up to 5 minutes."
    )

    try:
        from utils.scheduler import _run_morning_briefing_inner, _telegram_app

        # Ensure scheduler has the telegram app reference for _send_telegram
        if not _telegram_app:
            import utils.scheduler as sched_mod
            sched_mod._telegram_app = app

        await asyncio.wait_for(_run_morning_briefing_inner(), timeout=300)

        try:
            await status_msg.delete()
        except Exception:
            pass

    except asyncio.TimeoutError:
        try:
            await status_msg.delete()
        except Exception:
            pass
        await message.reply_text("\u274c Morning briefing timed out (5 min limit).")
    except Exception as e:
        log.error(f"Test briefing failed: {e}")
        try:
            await status_msg.delete()
        except Exception:
            pass
        await message.reply_text(f"\u274c Test briefing failed: {str(e)[:200]}")


@app.on_message(filters.command("testevening") & filters.private)
async def testevening_handler(client: Client, message: Message):
    """Manually trigger the evening analysis pipeline (for testing)."""
    if not is_authorized(message):
        return

    status_msg = await message.reply_text(
        "🌙 **Running evening analysis (test mode)...**\n"
        "Scanning ~200 stocks across 4 setups.\n"
        "This may take up to 10 minutes."
    )

    try:
        from utils.scheduler import _run_evening_analysis_inner, _telegram_app

        # Ensure scheduler has the telegram app reference
        if not _telegram_app:
            import utils.scheduler as sched_mod
            sched_mod._telegram_app = app

        await asyncio.wait_for(_run_evening_analysis_inner(), timeout=600)

        try:
            await status_msg.delete()
        except Exception:
            pass

    except asyncio.TimeoutError:
        try:
            await status_msg.delete()
        except Exception:
            pass
        await message.reply_text("❌ Evening analysis timed out (10 min limit).")
    except Exception as e:
        log.error(f"Test evening analysis failed: {e}")
        try:
            await status_msg.delete()
        except Exception:
            pass
        await message.reply_text(f"❌ Test evening analysis failed: {str(e)[:200]}")


@app.on_message(filters.command("analyze") & filters.private)
async def analyze_handler(client: Client, message: Message):
    if not is_authorized(message):
        await message.reply_text("\u26d4 Unauthorized.")
        return

    parts = message.text.split()
    if len(parts) < 2:
        await message.reply_text("\u26a0\ufe0f Usage: `/analyze RELIANCE.NS`")
        return

    ticker = parts[1].upper().strip()
    if "." not in ticker:
        ticker += ".NS"
    stripped = ticker.replace(".", "").replace("-", "").replace("&", "")
    if len(ticker) > 30 or not stripped or not stripped.isalnum():
        await message.reply_text(f"\u26a0\ufe0f Invalid ticker: {ticker}")
        return

    # Check cache first (no rate limit penalty for cached results)
    cached = analysis_cache.get(ticker)
    if cached:
        from bot.formatter import format_full_analysis
        messages = format_full_analysis(ticker, cached)
        await message.reply_text(f"\U0001f4be _Cached result ({cached.get('cache_age_seconds', '?')}s old):_")
        for msg_text in messages:
            await _send_safe(message, msg_text)
        return

    # Atomic rate limit check + record (prevents TOCTOU race)
    allowed, msg = rate_limiter.check_and_record(message.from_user.id)
    if not allowed:
        await message.reply_text(f"\u23f3 {msg}")
        return

    status_msg = await message.reply_text(
        f"\U0001f50d Analyzing **{ticker}**...\n\n"
        "\u23f3 Running Python engine + AI explanation (~10s)"
    )

    try:
        from agents.orchestrator import run_full_analysis
        from bot.formatter import format_full_analysis

        analysis = await run_full_analysis(ticker)

        # Cache the result (strip ephemeral auto_trade key)
        cache_copy = {k: v for k, v in analysis.items() if k != "auto_trade"}
        analysis_cache.set(ticker, cache_copy)

        messages = format_full_analysis(ticker, analysis)

        try:
            await status_msg.delete()
        except Exception:
            pass

        for msg_text in messages:
            await _send_safe(message, msg_text)

        # Report auto-trade if executed
        auto_trade = analysis.get("auto_trade")
        if auto_trade and auto_trade.get("opened"):
            await message.reply_text(
                f"\U0001f4b9 **Auto paper trade opened!**\n"
                f"Trade ID: #{auto_trade['trade_id']}\n"
                f"{analysis['final_signal']} {auto_trade['quantity']}x {ticker}\n"
                f"SL/TP monitoring active \u2705"
            )

    except Exception as e:
        log.error(f"Analysis failed for {ticker}: {e}")
        try:
            await status_msg.delete()
        except Exception:
            pass
        await message.reply_text(
            f"\u274c Analysis failed for **{ticker}**\n\n"
            f"Error: {str(e)[:200]}\n\nPlease try again."
        )


@app.on_message(filters.command("screen") & filters.private)
async def screen_handler(client: Client, message: Message):
    if not is_authorized(message):
        return

    status_msg = await message.reply_text(
        "\U0001f50d **Scanning Nifty 50 stocks...**"
    )

    try:
        from agents.stock_discovery import discover_opportunities
        from bot.formatter import format_screening_results

        results = await discover_opportunities(top_n=10)

        try:
            await status_msg.delete()
        except Exception:
            pass

        if results:
            msg = format_screening_results(results)
            await _send_safe(message, msg)
        else:
            await message.reply_text("\u26a0\ufe0f No results. Try /screen again.")

    except Exception as e:
        log.error(f"Screening failed: {e}")
        try:
            await status_msg.delete()
        except Exception:
            pass
        await message.reply_text(f"\u274c Screening failed: {str(e)[:200]}")


async def _run_extended_screen(message: Message, universe_fn, label: str, count: str):
    """Run screening on an extended stock universe."""
    if not is_authorized(message):
        return

    status_msg = await message.reply_text(
        f"\U0001f50d **Scanning {label} ({count} stocks)...**\n"
        f"This may take a few minutes."
    )

    try:
        from data.stock_lists import get_nifty100, get_nifty200, get_nifty500
        from agents.python_engine import TradingEngine
        from bot.formatter import format_screening_results

        universe = universe_fn()
        engine = TradingEngine()
        loop = asyncio.get_running_loop()

        results = []
        total = len(universe)

        for i in range(0, total, 10):
            batch = universe[i:i + 10]
            tasks = [loop.run_in_executor(_executor, engine.quick_scan, t) for t in batch]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            for r in batch_results:
                if isinstance(r, dict) and not r.get("error"):
                    results.append(r)

            done = min(i + 10, total)
            if done % 50 == 0 or done == total:
                try:
                    await status_msg.edit_text(
                        f"\U0001f50d **Scanning {label}...**\n"
                        f"Progress: {done}/{total} stocks"
                    )
                except Exception:
                    pass

        results.sort(key=lambda x: x.get("score", 0), reverse=True)
        top = results[:15]

        try:
            await status_msg.delete()
        except Exception:
            pass

        if top:
            msg = f"\U0001f4ca **{label} Scan Results** ({len(results)} stocks scanned)\n\n"
            msg += format_screening_results(top)
            await _send_safe(message, msg)
        else:
            await message.reply_text(f"\u26a0\ufe0f No results from {label} scan.")

    except Exception as e:
        log.error(f"{label} screening failed: {e}")
        try:
            await status_msg.delete()
        except Exception:
            pass
        await message.reply_text(f"\u274c {label} screening failed: {str(e)[:200]}")


@app.on_message(filters.command("screen100") & filters.private)
async def screen100_handler(client: Client, message: Message):
    from data.stock_lists import get_nifty100
    await _run_extended_screen(message, get_nifty100, "Nifty 100", "~100")


@app.on_message(filters.command("screen200") & filters.private)
async def screen200_handler(client: Client, message: Message):
    from data.stock_lists import get_nifty200
    await _run_extended_screen(message, get_nifty200, "Nifty 200", "~200")


@app.on_message(filters.command("screen500") & filters.private)
async def screen500_handler(client: Client, message: Message):
    from data.stock_lists import get_nifty500
    await _run_extended_screen(message, get_nifty500, "Nifty 500", "~500")


@app.on_message(filters.command("close") & filters.private)
async def close_handler(client: Client, message: Message):
    """Close a paper trade by ID: /close 5"""
    if not is_authorized(message):
        return

    parts = message.text.split()
    if len(parts) < 2:
        await message.reply_text(
            "\u26a0\ufe0f Usage: `/close TRADE_ID`\n"
            "Get trade IDs from /portfolio"
        )
        return

    try:
        trade_id = int(parts[1])
    except ValueError:
        await message.reply_text(f"\u26a0\ufe0f Invalid trade ID: {parts[1]}")
        return

    try:
        from trading.paper_trade import close_position
        loop = asyncio.get_running_loop()

        lock = _get_trade_lock(trade_id)
        async with lock:
            result = await loop.run_in_executor(_executor, close_position, trade_id, None, "manual")

            _cleanup_trade_lock(trade_id)
            if result.get("success"):
                net_pnl = result.get("net_pnl", 0)
                emoji = "\U0001f7e2" if net_pnl > 0 else "\U0001f534"
                costs_line = f"\nCosts: \u20b9{result.get('trading_costs', 0):,.2f}" if result.get('trading_costs') else ""
                await message.reply_text(
                    f"{emoji} **Trade #{trade_id} closed**\n"
                    f"{result['ticker']} ({result['direction']})\n"
                    f"Entry: \u20b9{result['entry_price']:,.2f} \u2192 Exit: \u20b9{result['exit_price']:,.2f}\n"
                    f"Gross P&L: \u20b9{result.get('pnl', 0):,.2f} ({result.get('pnl_percent', 0):+.1f}%)\n"
                    f"Net P&L: \u20b9{net_pnl:,.2f} ({result.get('net_pnl_percent', 0):+.1f}%)"
                    f"{costs_line}"
                )
            else:
                await message.reply_text(f"\u274c {result.get('error', 'Failed to close trade')}")

    except Exception as e:
        await message.reply_text(f"\u274c Error closing trade: {str(e)[:200]}")


@app.on_message(filters.command("portfolio") & filters.private)
async def portfolio_handler(client: Client, message: Message):
    if not is_authorized(message):
        return
    try:
        from trading.paper_trade import get_portfolio_summary
        from bot.formatter import format_portfolio

        loop = asyncio.get_running_loop()
        portfolio = await loop.run_in_executor(_executor, get_portfolio_summary)
        msg = format_portfolio(portfolio)
        await _send_safe(message, msg)
    except Exception as e:
        await message.reply_text(f"\u274c Portfolio error: {str(e)[:200]}")


@app.on_message(filters.command("performance") & filters.private)
async def performance_handler(client: Client, message: Message):
    if not is_authorized(message):
        return
    try:
        from memory.db import get_performance_summary
        from bot.formatter import format_performance

        loop = asyncio.get_running_loop()
        perf = await loop.run_in_executor(_executor, get_performance_summary)
        msg = format_performance(perf)
        await _send_safe(message, msg)
    except Exception as e:
        await message.reply_text(f"\u274c Performance error: {str(e)[:200]}")


@app.on_message(filters.command("stats") & filters.private)
async def stats_handler(client: Client, message: Message):
    if not is_authorized(message):
        return
    try:
        from memory.db import get_trade_stats, get_daily_performance_history

        loop = asyncio.get_running_loop()
        stats = await loop.run_in_executor(_executor, get_trade_stats)
        history = await loop.run_in_executor(_executor, get_daily_performance_history, 14)

        if stats.get("total", 0) == 0:
            await message.reply_text("📊 No closed trades yet — stats will appear after your first trade closes.")
            return

        msg = "📊 **Detailed Trading Stats**\n\n"

        # Core metrics
        msg += f"**Trades:** {stats['total']} ({stats['wins']}W / {stats['losses']}L)\n"
        msg += f"**Win Rate:** {stats['win_rate']}%\n"
        pnl_emoji = "🟢" if stats['total_pnl'] >= 0 else "🔴"
        msg += f"**Total P&L:** {pnl_emoji} ₹{stats['total_pnl']:,.2f}\n"
        msg += f"**Avg P&L/Trade:** ₹{stats['avg_pnl']:,.2f} ({stats['avg_pnl_pct']:+.2f}%)\n\n"

        # Win/loss analysis
        msg += "**Win/Loss Analysis:**\n"
        msg += f"  Avg Win: ₹{stats['avg_win']:,.2f}\n"
        msg += f"  Avg Loss: ₹{stats['avg_loss']:,.2f}\n"
        pf = stats.get('profit_factor', 0)
        pf_str = f"{pf:.2f}" if pf != float("inf") else "∞"
        msg += f"  Profit Factor: {pf_str}\n\n"

        # Risk metrics
        msg += "**Risk Metrics:**\n"
        msg += f"  Max Drawdown: ₹{stats['max_drawdown']:,.2f}\n"
        msg += f"  Best Trade: ₹{stats['best_pnl']:,.2f} ({stats['best_pnl_pct']:+.2f}%)\n"
        msg += f"  Worst Trade: ₹{stats['worst_pnl']:,.2f} ({stats['worst_pnl_pct']:+.2f}%)\n\n"

        # Streaks
        msg += "**Streaks:**\n"
        msg += f"  🔥 Best Win Streak: {stats['max_win_streak']}\n"
        msg += f"  ❄️ Worst Loss Streak: {stats['max_loss_streak']}\n"

        # Daily P&L history (last 7 days with data)
        if history:
            msg += "\n**Recent Daily P&L:**\n"
            for day in history[:7]:
                d = day["date"]
                pnl = day.get("daily_pnl", 0)
                emoji = "🟢" if pnl >= 0 else "🔴"
                msg += f"  {d}: {emoji} ₹{pnl:,.2f}\n"

        await _send_safe(message, msg)
    except Exception as e:
        await message.reply_text(f"❌ Stats error: {str(e)[:200]}")


@app.on_message(filters.command("sectors") & filters.private)
async def sectors_handler(client: Client, message: Message):
    if not is_authorized(message):
        return
    try:
        status_msg = await message.reply_text("📊 Scanning sector momentum (sampling 5 stocks per sector)...")

        loop = asyncio.get_running_loop()

        # Fetch sector momentum and sector P&L in parallel
        from agents.evening_scanner import _get_sector_momentum
        from memory.db import get_sector_pnl

        momentum_task = loop.run_in_executor(_executor, _get_sector_momentum)
        pnl_task = loop.run_in_executor(_executor, get_sector_pnl)
        momentum, sector_pnl = await asyncio.gather(momentum_task, pnl_task)

        try:
            await status_msg.delete()
        except Exception:
            pass

        msg = "📊 **Sector Analysis**\n\n"

        # Sector momentum
        if momentum:
            msg += "**5-Day Momentum (strongest → weakest):**\n"
            for sector, data in momentum.items():
                change = data["avg_change_5d"]
                emoji = "🟢" if change > 0 else "🔴" if change < 0 else "⚪"
                msg += f"  {emoji} **{sector}**: {change:+.2f}%"
                msg += f" (range: {data['weakest']:+.1f}% to {data['strongest']:+.1f}%)\n"
        else:
            msg += "Sector momentum data unavailable.\n"

        # Sector P&L from trades
        if sector_pnl:
            msg += "\n**Your Sector P&L (from closed trades):**\n"
            for sector, data in sector_pnl.items():
                pnl = data["pnl"]
                emoji = "🟢" if pnl > 0 else "🔴"
                msg += f"  {emoji} **{sector}**: ₹{pnl:,.2f}"
                msg += f" ({data['trades']} trades, {data['win_rate']}% WR)\n"
        else:
            msg += "\nNo closed trades yet for sector P&L.\n"

        await _send_safe(message, msg)
    except Exception as e:
        await message.reply_text(f"❌ Sector analysis error: {str(e)[:200]}")


@app.on_message(filters.command("macro") & filters.private)
async def macro_handler(client: Client, message: Message):
    if not is_authorized(message):
        return
    try:
        from data.macro import fetch_india_macro
        from bot.formatter import format_macro

        status_msg = await message.reply_text("\U0001f30d Fetching macro data...")
        loop = asyncio.get_running_loop()
        macro = await loop.run_in_executor(_executor, fetch_india_macro)
        try:
            await status_msg.delete()
        except Exception:
            pass
        msg = format_macro(macro)
        await _send_safe(message, msg)
    except Exception as e:
        await message.reply_text(f"\u274c Macro error: {str(e)[:200]}")


@app.on_message(filters.command("indicators") & filters.private)
async def indicators_handler(client: Client, message: Message):
    """Show India-specific market indicators (VIX, FII/DII, breadth)."""
    if not is_authorized(message):
        return
    try:
        from data.india_indicators import fetch_all_india_indicators

        status_msg = await message.reply_text("\U0001f1ee\U0001f1f3 Fetching India indicators...")
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(_executor, fetch_all_india_indicators)

        try:
            await status_msg.delete()
        except Exception:
            pass

        if not data:
            await message.reply_text("\u26a0\ufe0f Could not fetch India indicators (NSE may be down)")
            return

        msg = "\U0001f1ee\U0001f1f3 **INDIA MARKET INDICATORS**\n" + "=" * 35 + "\n\n"

        vix = data.get("india_vix")
        if vix:
            msg += f"**India VIX:** {vix.get('india_vix', 'N/A')} ({vix.get('vix_change', '')}%)\n"
            msg += f"  {vix.get('interpretation', '')}\n\n"

        fii = data.get("fii_dii")
        if fii:
            fii_stance = fii.get("fii_stance", "")
            fii_deriv = fii.get("fii_derivative_net_cr")
            if fii_deriv is not None:
                fii_emoji = "\U0001f7e2" if fii_deriv > 0 else "\U0001f534"
                msg += f"**FII:** {fii_emoji} \u20b9{fii_deriv:,.0f} Cr (derivatives) — {fii_stance}\n"
            else:
                msg += f"**FII:** {fii.get('fii_net_value', 'N/A')}\n"
            msg += f"**DII:** {fii.get('dii_net_value', 'N/A')}\n\n"

        breadth = data.get("market_breadth")
        if breadth:
            msg += f"**Market Breadth:** {breadth.get('breadth', 'N/A')}\n"
            msg += f"  A/D Ratio: {breadth.get('advance_decline_ratio', 'N/A')}\n"
            msg += f"  Advances: {breadth.get('advances', 0)} | Declines: {breadth.get('declines', 0)}\n"

        await _send_safe(message, msg)

    except Exception as e:
        await message.reply_text(f"\u274c Indicators error: {str(e)[:200]}")


@app.on_message(filters.command("export") & filters.private)
async def export_handler(client: Client, message: Message):
    """Export trade history as CSV file."""
    if not is_authorized(message):
        return
    try:
        import csv
        import io
        import tempfile
        import os
        from memory.db import get_closed_trades, get_open_trades

        loop = asyncio.get_running_loop()
        closed = await loop.run_in_executor(_executor, get_closed_trades, 500)
        open_trades = await loop.run_in_executor(_executor, get_open_trades)

        all_trades = []
        for t in open_trades:
            t["status"] = "OPEN"
            t["exit_price"] = None
            t["exit_date"] = None
            t["exit_reason"] = None
            t["pnl"] = None
            t["pnl_percent"] = None
            all_trades.append(t)
        for t in closed:
            t["status"] = "CLOSED"
            all_trades.append(t)

        if not all_trades:
            await message.reply_text("\u26a0\ufe0f No trades to export.")
            return

        headers = ["id", "ticker", "direction", "status", "entry_price", "exit_price",
                    "stop_loss", "target_price", "quantity", "entry_date", "exit_date",
                    "exit_reason", "pnl", "pnl_percent"]

        # Write CSV to unique temp file
        tmp_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", prefix="trade_history_",
            newline="", encoding="utf-8", delete=False)
        try:
            writer = csv.DictWriter(tmp_file, fieldnames=headers, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_trades)
            tmp_file.close()

            await message.reply_document(
                tmp_file.name,
                caption=f"\U0001f4c4 Trade history ({len(all_trades)} trades)\nOpen: {len(open_trades)} | Closed: {len(closed)}"
            )
        finally:
            try:
                os.remove(tmp_file.name)
            except Exception:
                pass

    except Exception as e:
        log.error(f"Export failed: {e}")
        await message.reply_text(f"\u274c Export failed: {str(e)[:200]}")


@app.on_message(filters.command("backtest") & filters.private)
async def backtest_handler(client: Client, message: Message):
    """Run backtest on a stock. Usage: /backtest RELIANCE [1y|2y]"""
    if not is_authorized(message):
        return
    parts = message.text.strip().split()
    if len(parts) < 2:
        await message.reply_text("Usage: `/backtest RELIANCE [1y|2y]`")
        return

    ticker = parts[1].upper()
    if "." not in ticker:
        ticker += ".NS"
    period = parts[2] if len(parts) > 2 else "1y"

    await message.reply_text(f"\u23f3 Running backtest on **{ticker}** ({period})...")

    try:
        from trading.backtest import run_backtest
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(_executor, lambda: run_backtest(ticker, period))

        if result.get("error"):
            await message.reply_text(f"\u274c {result['error']}")
            return

        if result["total_trades"] == 0:
            await message.reply_text(f"\u26a0\ufe0f No trades generated for {ticker} in {period}")
            return

        ret_emoji = "\U0001f7e2" if result["total_return_pct"] > 0 else "\U0001f534"
        msg = (
            f"\U0001f4ca **Backtest: {ticker}** ({period})\n\n"
            f"{ret_emoji} Return: {result['total_return_pct']:+.1f}%\n"
            f"Capital: \u20b9{result['initial_capital']:,.0f} \u2192 \u20b9{result['final_capital']:,.0f}\n\n"
            f"**Trades:** {result['total_trades']} (W:{result['wins']} / L:{result['losses']})\n"
            f"**Win Rate:** {result['win_rate']}%\n"
            f"**Profit Factor:** {result['profit_factor']}\n"
            f"**Max Drawdown:** {result['max_drawdown_pct']:.1f}%\n\n"
            f"**Avg Win:** \u20b9{result['avg_win']:,.2f}\n"
            f"**Avg Loss:** \u20b9{result['avg_loss']:,.2f}\n"
            f"**Total Costs:** \u20b9{result['total_costs']:,.2f}\n"
        )

        # Show last 5 trades
        recent = result.get("trades", [])[-5:]
        if recent:
            msg += "\n**Recent Trades:**\n"
            for t in recent:
                pnl_e = "\U0001f7e2" if t["net_pnl"] > 0 else "\U0001f534"
                msg += f"  {pnl_e} {t['entry_date']}: \u20b9{t['entry']} \u2192 \u20b9{t['exit']} ({t['reason']}) Net: \u20b9{t['net_pnl']:+,.2f}\n"

        await message.reply_text(msg)
    except Exception as e:
        log.error(f"Backtest failed: {e}")
        await message.reply_text(f"\u274c Backtest failed: {str(e)[:200]}")


@app.on_message(filters.command("watch") & filters.private)
async def watch_handler(client: Client, message: Message):
    """Add a stock to watchlist. Usage: /watch RELIANCE [notes] [above:2800] [below:2400]"""
    if not is_authorized(message):
        return
    parts = message.text.strip().split(None, 1)
    if len(parts) < 2:
        await message.reply_text("Usage: `/watch RELIANCE [notes] [above:2800] [below:2400]`")
        return

    args = parts[1].strip()
    tokens = args.split()
    ticker = tokens[0].upper()
    if "." not in ticker:
        ticker += ".NS"

    notes = None
    alert_above = None
    alert_below = None
    note_parts = []
    for t in tokens[1:]:
        if t.lower().startswith("above:"):
            try:
                alert_above = float(t.split(":")[1])
            except ValueError:
                pass
        elif t.lower().startswith("below:"):
            try:
                alert_below = float(t.split(":")[1])
            except ValueError:
                pass
        else:
            note_parts.append(t)
    if note_parts:
        notes = " ".join(note_parts)

    from memory.db import add_to_watchlist
    loop = asyncio.get_running_loop()
    wid = await loop.run_in_executor(
        _executor, lambda: add_to_watchlist(ticker, notes, alert_above, alert_below)
    )
    if wid:
        alert_info = ""
        if alert_above:
            alert_info += f"\nAlert above: \u20b9{alert_above:,.2f}"
        if alert_below:
            alert_info += f"\nAlert below: \u20b9{alert_below:,.2f}"
        await message.reply_text(f"\u2705 **{ticker}** added to watchlist{alert_info}")
    else:
        await message.reply_text(f"\u274c Failed to add {ticker} to watchlist")


@app.on_message(filters.command("unwatch") & filters.private)
async def unwatch_handler(client: Client, message: Message):
    """Remove a stock from watchlist."""
    if not is_authorized(message):
        return
    parts = message.text.strip().split()
    if len(parts) < 2:
        await message.reply_text("Usage: `/unwatch RELIANCE`")
        return

    ticker = parts[1].upper()
    if "." not in ticker:
        ticker += ".NS"

    from memory.db import remove_from_watchlist
    loop = asyncio.get_running_loop()
    removed = await loop.run_in_executor(_executor, remove_from_watchlist, ticker)
    if removed:
        await message.reply_text(f"\u2705 **{ticker}** removed from watchlist")
    else:
        await message.reply_text(f"\u26a0\ufe0f {ticker} not found in watchlist")


@app.on_message(filters.command("watchlist") & filters.private)
async def watchlist_handler(client: Client, message: Message):
    """Show all watched stocks with current prices."""
    if not is_authorized(message):
        return

    from memory.db import get_watchlist
    loop = asyncio.get_running_loop()
    items = await loop.run_in_executor(_executor, get_watchlist)

    if not items:
        await message.reply_text("Watchlist is empty. Use `/watch RELIANCE` to add stocks.")
        return

    await message.reply_text(f"\u23f3 Fetching prices for {len(items)} watchlist stocks...")

    # Fetch prices in parallel
    import concurrent.futures
    price_map = {}
    tickers = [w["ticker"] for w in items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(tickers))) as pool:
        futures = {pool.submit(_get_current_price, t): t for t in tickers}
        for future in concurrent.futures.as_completed(futures):
            t = futures[future]
            try:
                price_map[t] = future.result(timeout=20)
            except Exception:
                price_map[t] = (None, "")

    msg = "\U0001f4cb **Watchlist**\n\n"
    for w in items:
        price, src = price_map.get(w["ticker"], (None, ""))
        src_tag = " \u26a1" if src == "angel_one" else ""
        price_str = f"\u20b9{price:,.2f}{src_tag}" if price else "N/A"
        msg += f"**{w['ticker']}** — {price_str}\n"
        if w.get("notes"):
            msg += f"  Note: {w['notes']}\n"
        if w.get("alert_above"):
            hit = " \u2757" if price and price >= w["alert_above"] else ""
            msg += f"  Alert above: \u20b9{w['alert_above']:,.2f}{hit}\n"
        if w.get("alert_below"):
            hit = " \u2757" if price and price <= w["alert_below"] else ""
            msg += f"  Alert below: \u20b9{w['alert_below']:,.2f}{hit}\n"
        msg += "\n"

    await message.reply_text(msg)


@app.on_message(filters.private & filters.text)
async def fallback_handler(client: Client, message: Message):
    if not is_authorized(message):
        return

    text = message.text.strip().upper()
    if text and len(text) <= 20 and text.replace(".", "").replace("-", "").replace("&", "").isalnum():
        ticker = text if "." in text else text + ".NS"
        await message.reply_text(f"Did you mean `/analyze {ticker}`?")
    else:
        await message.reply_text("Use /help to see available commands.")


def start_bot():
    """Start the Telegram bot with scheduled briefings."""
    log.info("Starting Telegram bot...")
    try:
        app.run()
    finally:
        # Clean up on bot shutdown
        try:
            from agents.continuous_scanner import stop_continuous_scanner
            stop_continuous_scanner()
        except Exception:
            pass
        try:
            from utils.scheduler import stop_scheduler
            stop_scheduler()
        except Exception:
            pass
