"""
Scheduled briefings for the trading bot.
Uses APScheduler to run morning and closing briefings on weekdays.
Skips weekends and Indian market holidays automatically.
"""
import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta, date
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from utils.logger import get_logger
from utils.market_hours import IST, NSE_HOLIDAYS

log = get_logger(__name__)

_executor = ThreadPoolExecutor(max_workers=5)

# Holidays derived from market_hours.NSE_HOLIDAYS (single source of truth)
_FALLBACK_HOLIDAYS_2026 = {date.fromisoformat(d) for d in NSE_HOLIDAYS}


def load_holidays_from_json(year: int | None = None) -> set[date]:
    """
    Load holidays from data/holidays.json for the given year.
    Falls back to hardcoded INDIAN_MARKET_HOLIDAYS_2026 if file missing or parse error.
    """
    if year is None:
        year = datetime.now(IST).year

    holidays_path = os.path.join(os.path.dirname(__file__), "..", "data", "holidays.json")
    try:
        with open(holidays_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        year_holidays = data.get(str(year), [])
        result = set()
        for entry in year_holidays:
            try:
                result.add(date.fromisoformat(entry["date"]))
            except (KeyError, ValueError):
                continue
        if result:
            log.info(f"Loaded {len(result)} holidays for {year} from holidays.json")
            return result
    except FileNotFoundError:
        log.warning("data/holidays.json not found, using hardcoded holidays")
    except Exception as e:
        log.warning(f"Failed to load holidays.json: {e}, using hardcoded holidays")

    return set(_FALLBACK_HOLIDAYS_2026)


# Merge all holiday sources into unified set
_ALL_HOLIDAYS = load_holidays_from_json()
for h_str in NSE_HOLIDAYS:
    try:
        _ALL_HOLIDAYS.add(date.fromisoformat(h_str))
    except ValueError:
        pass

# Scheduler instance (initialized on start)
_scheduler: AsyncIOScheduler | None = None

# Reference to the Pyrogram app (set during init)
_telegram_app = None


def is_market_holiday(check_date: date | None = None) -> bool:
    """Check if a date is an Indian market holiday."""
    if check_date is None:
        check_date = datetime.now(IST).date()
    return check_date in _ALL_HOLIDAYS


def is_market_day(check_date: date | None = None) -> bool:
    """Check if a date is a trading day (weekday + not holiday)."""
    if check_date is None:
        check_date = datetime.now(IST).date()
    if check_date.weekday() >= 5:  # Saturday=5, Sunday=6
        return False
    return not is_market_holiday(check_date)


async def _send_telegram(text: str):
    """Send a message to the authorized user via Telegram. Splits if too long."""
    try:
        from config import ALLOWED_USER_ID
        if _telegram_app and _telegram_app.is_connected:
            # Split into chunks if message exceeds Telegram's 4096 char limit
            chunks = _split_message(text)
            for chunk in chunks:
                await _telegram_app.send_message(ALLOWED_USER_ID, chunk)
            log.info(f"Scheduled briefing sent to Telegram ({len(chunks)} message(s))")
        else:
            log.warning("Telegram app not connected, cannot send briefing")
    except Exception as e:
        log.error(f"Failed to send scheduled briefing: {e}")


def _split_message(text: str, max_len: int = 4096) -> list[str]:
    """Split text into chunks that fit within Telegram's message limit."""
    if len(text) <= max_len:
        return [text]
    chunks = []
    while text:
        if len(text) <= max_len:
            chunks.append(text)
            break
        # Find a good split point (newline near the limit)
        split_at = text.rfind("\n", 0, max_len)
        if split_at == -1 or split_at < max_len // 2:
            split_at = text.rfind(" ", 0, max_len)
        if split_at == -1:
            split_at = max_len
        chunks.append(text[:split_at])
        text = text[split_at:].lstrip("\n")
    return chunks


async def run_morning_briefing():
    """
    Morning briefing — runs at 9:00 AM IST on trading days.
    1. Fetch market news & extract stock mentions
    2. Check volume spikes
    3. Check FII/DII + VIX
    4. Run full analysis on top stocks (parallel)
    5. Send formatted briefing
    """
    from config import MORNING_BRIEFING_ENABLED
    if not MORNING_BRIEFING_ENABLED:
        log.info("Morning briefing is disabled")
        return

    today = datetime.now(IST).date()
    if not is_market_day(today):
        log.info(f"Skipping morning briefing — not a trading day ({today})")
        return

    log.info("=== MORNING BRIEFING STARTED ===")
    try:
        # Wrap entire briefing in 5-minute timeout per spec
        await asyncio.wait_for(_run_morning_briefing_inner(), timeout=300)
    except asyncio.TimeoutError:
        log.error("Morning briefing exceeded 5-minute timeout")
        try:
            await _send_telegram("⚠️ Morning briefing timed out (5 min limit). Run /screen manually.")
        except Exception:
            pass
    except Exception as e:
        log.error(f"Morning briefing failed: {e}")
        try:
            await _send_telegram(f"⚠️ Morning briefing failed: {str(e)[:200]}\nPlease run /screen manually.")
        except Exception:
            pass


async def _run_morning_briefing_inner():
    """
    Inner morning briefing logic — 5-agent pipeline.
    1. discover_opportunities() — scans 50 stocks, pure Python
    2. Full 5-agent analysis on top 5 stocks (engine + 4 agents + verifier)
    3. Format and send
    """
    from agents.stock_discovery import discover_opportunities
    from agents.orchestrator import run_full_analysis
    from data.india_indicators import fetch_all_india_indicators
    from trading.risk_manager import check_kill_switch
    from config import DEFAULT_CAPITAL

    loop = asyncio.get_running_loop()

    # Step 1: Discover opportunities (pure Python quick scan of 50 stocks)
    opportunities = await discover_opportunities(top_n=5)

    # Step 2: Fetch market indicators and daily P&L
    india_indicators = await loop.run_in_executor(_executor, fetch_all_india_indicators)

    from trading.paper_trade import track_daily_pnl
    daily_pnl_data = await loop.run_in_executor(_executor, track_daily_pnl)
    daily_pnl_value = 0.0
    if daily_pnl_data and "error" not in daily_pnl_data:
        daily_pnl_value = daily_pnl_data.get("total_pnl", 0.0)

    # Step 3: Full 5-agent analysis on top stocks (parallel)
    analyzed = []
    if opportunities:
        async def _analyze_safe(stock):
            try:
                result = await asyncio.wait_for(
                    run_full_analysis(stock["ticker"], auto_trade=True),
                    timeout=120
                )
                return result
            except asyncio.TimeoutError:
                log.warning(f"Analysis timed out for {stock['ticker']}")
                return None
            except Exception as e:
                log.error(f"Analysis failed for {stock['ticker']}: {e}")
                return None

        results = await asyncio.gather(
            *[_analyze_safe(s) for s in opportunities],
            return_exceptions=True
        )
        for r in results:
            if r and not isinstance(r, Exception) and r.get("status") != "failed":
                analyzed.append(r)

    # Step 4: Check kill switch
    kill_switch = await loop.run_in_executor(
        None, check_kill_switch, daily_pnl_value, DEFAULT_CAPITAL)

    # Step 5: Format and send morning briefing
    msg = _format_morning_briefing(analyzed, opportunities, india_indicators, kill_switch, DEFAULT_CAPITAL)
    await _send_telegram(msg)

    log.info(f"=== MORNING BRIEFING COMPLETE — {len(analyzed)} stocks analyzed ===")


def _format_morning_briefing(
    analyzed: list[dict],
    opportunities: list[dict],
    india_indicators: dict | None,
    kill_switch: dict,
    capital: float,
) -> str:
    """Format the morning briefing message (5-agent architecture)."""

    from config import USER_DISPLAY_NAME
    msg = f"🌅 **Good Morning {USER_DISPLAY_NAME}! Market opens in 15 mins.**\n\n"

    if analyzed:
        msg += "📊 **Today's Top Opportunities:**\n\n"

        for i, analysis in enumerate(analyzed, 1):
            ticker = analysis.get("ticker", "?")
            signal = analysis.get("final_signal", "HOLD")
            total = analysis.get("total_score", 5.0)
            tech = analysis.get("technical") or {}
            fund = analysis.get("fundamental") or {}
            sent = analysis.get("sentiment") or {}
            tech_s = tech.get("score", 5)
            fund_s = fund.get("score", 5)
            sent_s = sent.get("score", 5)
            entry = analysis.get("entry_price")
            sl = analysis.get("stop_loss")
            target = analysis.get("target_price")
            rr = analysis.get("risk_reward_ratio", "N/A")
            pos_pct = analysis.get("position_size_percent")
            confidence = analysis.get("final_confidence", 0)

            if signal == "BUY":
                emoji = "🟢"
                label = "STRONG BUY" if confidence >= 8 else "BUY"
            elif signal == "SELL":
                emoji = "🔴"
                label = "AVOID"
            else:
                emoji = "🟡"
                label = "WATCH"

            msg += f"{i}. {emoji} **{ticker}** — {label} ({confidence}/10)\n"
            msg += f"   Tech: {tech_s}/10 | Fund: {fund_s}/10 | Sent: {sent_s}/10 | Total: {total}\n"

            # Verifier reasoning
            reasoning = analysis.get("verdict_reasoning", "")
            if reasoning:
                msg += f"   _{reasoning[:150]}_\n"

            tech_reasons = tech.get("reasons", [])[:2]
            fund_reasons = fund.get("reasons", [])[:1]
            reasons = tech_reasons + fund_reasons
            if reasons:
                msg += f"   {', '.join(reasons)}\n"

            if signal == "BUY" and entry and sl and target:
                msg += f"   Entry: ₹{float(entry):,.0f} | SL: ₹{float(sl):,.0f} | Target: ₹{float(target):,.0f}\n"
                msg += f"   Risk/Reward: {rr}"
                if pos_pct:
                    position_amt = capital * float(pos_pct) / 100
                    msg += f" | Position: ₹{position_amt:,.0f}"
                msg += "\n"

            msg += "\n"
    else:
        msg += "📰 No strong opportunities found today.\n"
        msg += "Use /screen for Nifty 50 technical screening.\n\n"

    # Market conditions
    msg += "📊 **Market Conditions:**\n"
    if india_indicators:
        vix = india_indicators.get("india_vix", {})
        fii = india_indicators.get("fii_dii", {})

        vix_val = vix.get("india_vix", "N/A")
        vix_interp = ""
        if vix_val != "N/A":
            try:
                v = float(vix_val)
                if v < 15:
                    vix_interp = "Low — good for buying"
                elif v < 20:
                    vix_interp = "Moderate"
                elif v < 25:
                    vix_interp = "Elevated — caution"
                else:
                    vix_interp = "High — fear in market"
            except (ValueError, TypeError):
                pass
        msg += f"India VIX: {vix_val}"
        if vix_interp:
            msg += f" ({vix_interp})"
        msg += "\n"

        fii_stance = fii.get("fii_stance", "")
        fii_net = fii.get("fii_net_value", "Data unavailable")
        dii_net = fii.get("dii_net_value", "Data unavailable")
        fii_deriv_net = fii.get("fii_derivative_net_cr")

        # FII line: show stance + derivative net if available
        if fii_deriv_net is not None:
            fii_emoji = "🟢" if fii_deriv_net > 0 else "🔴"
            msg += f"FII: {fii_emoji} ₹{fii_deriv_net:,.0f} Cr (derivatives) — {fii_stance}\n"
        elif fii_stance and fii_stance != "UNKNOWN":
            msg += f"FII: {fii_net} — {fii_stance}\n"
        else:
            msg += f"FII: {fii_net}\n"

        # DII line
        dii_long = fii.get("dii_total_long", 0)
        dii_short = fii.get("dii_total_short", 0)
        if dii_long or dii_short:
            dii_emoji = "🟢" if dii_long > dii_short else "🔴"
            msg += f"DII: {dii_emoji} {dii_net}\n"
        else:
            msg += f"DII: {dii_net}\n"
    else:
        msg += "Indicators unavailable (NSE may be down)\n"

    # Kill switch status
    ks_status = "Active" if not kill_switch.get("triggered") else "⚠️ TRIGGERED — trading paused"
    msg += f"\n⚠️ Kill switch: {ks_status} | Capital: ₹{capital:,.0f}"

    return msg


async def run_closing_briefing():
    """
    Closing briefing — runs at 3:15 PM IST on trading days.
    1. Check all open paper trades
    2. Fetch current prices
    3. Recommend: hold overnight, exit now, or trail stop
    4. Send formatted closing briefing
    """
    from config import CLOSING_BRIEFING_ENABLED
    if not CLOSING_BRIEFING_ENABLED:
        log.info("Closing briefing is disabled")
        return

    today = datetime.now(IST).date()
    if not is_market_day(today):
        log.info(f"Skipping closing briefing — not a trading day ({today})")
        return

    log.info("=== CLOSING BRIEFING STARTED ===")
    try:
        from trading.paper_trade import get_portfolio_summary, track_daily_pnl
        from memory.db import get_closed_trades, get_performance_summary
        from data.fetcher import fetch_technical_indicators

        loop = asyncio.get_running_loop()
        portfolio = await loop.run_in_executor(_executor, get_portfolio_summary)
        daily_pnl = await loop.run_in_executor(_executor, track_daily_pnl)
        perf = await loop.run_in_executor(_executor, get_performance_summary)

        if portfolio.get("error"):
            log.warning(f"Portfolio fetch error in closing briefing: {portfolio['error']}")
        if daily_pnl and daily_pnl.get("error"):
            log.warning(f"Daily P&L fetch error in closing briefing: {daily_pnl['error']}")

        open_positions = portfolio.get("open_positions", [])

        # Pre-fetch technicals for all positions in parallel
        tech_map = {}
        if open_positions:
            async def _fetch_tech(ticker):
                try:
                    return ticker, await loop.run_in_executor(_executor, fetch_technical_indicators, ticker)
                except Exception:
                    return ticker, None

            tech_results = await asyncio.gather(
                *[_fetch_tech(p["ticker"]) for p in open_positions if p.get("ticker")],
                return_exceptions=True
            )
            for r in tech_results:
                if isinstance(r, tuple):
                    tech_map[r[0]] = r[1]

        # Analyze each open position using pre-fetched technicals
        position_recommendations = []
        for pos in open_positions:
            try:
                ticker = pos["ticker"]
                entry = pos.get("entry_price", 0)
                current = pos.get("current_price", 0)
                sl = pos.get("stop_loss", 0)
                trailing = pos.get("trailing_sl")
                direction = pos.get("direction", "BUY")
                is_long = direction == "BUY"

                if not current or not entry:
                    position_recommendations.append({
                        **pos, "recommendation": "HOLD", "reason": "Price data unavailable"
                    })
                    continue

                # Direction-aware P&L: BUY profits when price rises, SELL when it falls
                if entry and entry > 0:
                    if is_long:
                        pnl_pct = ((current - entry) / entry) * 100
                    else:
                        pnl_pct = ((entry - current) / entry) * 100
                else:
                    pnl_pct = 0

                tech = tech_map.get(ticker)

                recommendation = "HOLD"
                reason = "within normal range"
                new_trailing = trailing or sl

                if tech:
                    rsi = tech.get("rsi")
                    macd_hist = tech.get("macd_histogram")

                    # Strong momentum in our direction — hold overnight
                    if pnl_pct > 2 and rsi and ((is_long and rsi < 70) or (not is_long and rsi > 30)):
                        if is_long:
                            bullish = macd_hist and macd_hist > 0
                        else:
                            bullish = macd_hist and macd_hist < 0  # bearish = good for shorts
                        if bullish:
                            recommendation = "HOLD"
                            reason = "momentum strong"
                            if is_long:
                                new_trailing = max(current * 0.97, trailing or 0, sl or 0)
                            else:
                                new_trailing = min(current * 1.03, trailing or float("inf"), sl or float("inf"))

                    # Overbought (exit longs) / Oversold (exit shorts)
                    elif (is_long and rsi and rsi > 75) or (not is_long and rsi and rsi < 25):
                        recommendation = "EXIT"
                        reason = "RSI extreme — take profits"

                    # Significant loss — check SL
                    elif pnl_pct < -3:
                        recommendation = "EXIT"
                        reason = "exceeding risk tolerance"

                    # Flat or mild loss — hold
                    elif -2 <= pnl_pct <= 2:
                        recommendation = "HOLD"
                        reason = "within normal range"

                    # Good gain — trail stop
                    elif pnl_pct > 1:
                        recommendation = "HOLD"
                        reason = "trail stop to lock gains"
                        if is_long:
                            new_trailing = max(current * 0.97, trailing or 0, sl or 0)
                        else:
                            new_trailing = min(current * 1.03, trailing or float("inf"), sl or float("inf"))

                position_recommendations.append({
                    **pos,
                    "pnl_pct": round(pnl_pct, 1),
                    "recommendation": recommendation,
                    "reason": reason,
                    "new_trailing_sl": round(new_trailing, 2) if new_trailing and new_trailing != float("inf") else None,
                })
            except Exception as e:
                log.warning(f"Closing analysis failed for {pos.get('ticker')}: {e}")
                position_recommendations.append({
                    **pos, "recommendation": "HOLD", "reason": "analysis error"
                })

        # Calculate today's stats
        today_pnl = 0
        if daily_pnl and "error" not in daily_pnl:
            today_pnl = daily_pnl.get("total_pnl", 0)
        starting_cap = portfolio.get("starting_capital", 100000)
        today_pnl_pct = (today_pnl / starting_cap * 100) if starting_cap else 0

        # Weekly win rate
        closed = await loop.run_in_executor(_executor, get_closed_trades, 20)
        week_wins = 0
        week_total = 0
        now = datetime.now(IST)
        for t in closed:
            exit_date = t.get("exit_date")
            if exit_date:
                try:
                    if isinstance(exit_date, str):
                        ed = datetime.fromisoformat(exit_date)
                    else:
                        ed = exit_date
                    monday = now.date() - timedelta(days=now.weekday())
                    ed_date = ed.date() if hasattr(ed, 'date') and callable(ed.date) else ed
                    if ed_date >= monday:
                        week_total += 1
                        if t.get("pnl", 0) > 0:
                            week_wins += 1
                except Exception:
                    pass

        msg = _format_closing_briefing(position_recommendations, today_pnl, today_pnl_pct, week_wins, week_total)
        await _send_telegram(msg)

        # Auto-save daily performance snapshot
        try:
            from memory.db import save_daily_performance
            starting = portfolio.get("starting_capital", 0)
            ending = portfolio.get("total_equity", starting)
            today_closed = len([p for p in portfolio.get("open_positions", []) if p.get("target_hit") or p.get("stop_hit")])
            save_daily_performance(
                starting_capital=starting,
                ending_capital=ending,
                trades_opened=0,
                trades_closed=today_closed,
                win_count=week_wins,
                loss_count=max(0, week_total - week_wins),
            )
            log.info("Daily performance snapshot saved at market close")
        except Exception as e:
            log.warning(f"Failed to save daily performance: {e}")

        # Check if the next weekday is a holiday — send alert
        # (e.g., Friday closing: check Monday; Thursday closing: check Friday)
        next_day = today + timedelta(days=1)
        # Skip weekends to find next weekday
        while next_day.weekday() >= 5:
            next_day += timedelta(days=1)
        if is_market_holiday(next_day):
            await _send_telegram(f"⚠️ Market holiday on {next_day.strftime('%A, %B %d')} — no briefing scheduled.")

        log.info("=== CLOSING BRIEFING COMPLETE ===")

    except Exception as e:
        log.error(f"Closing briefing failed: {e}")
        try:
            await _send_telegram(f"⚠️ Closing briefing failed: {str(e)[:200]}")
        except Exception:
            pass


def _format_closing_briefing(
    positions: list[dict],
    today_pnl: float,
    today_pnl_pct: float,
    week_wins: int,
    week_total: int,
) -> str:
    """Format the closing briefing message."""

    msg = "📊 **Closing Briefing — 15 mins to close.**\n\n"

    if positions:
        msg += "**Open Positions:**\n"
        for i, pos in enumerate(positions, 1):
            ticker = pos.get("ticker", "?")
            entry = pos.get("entry_price", 0)
            current = pos.get("current_price", 0)
            pnl_pct = pos.get("pnl_pct", 0)
            rec = pos.get("recommendation", "HOLD")
            reason = pos.get("reason", "")
            new_trailing = pos.get("new_trailing_sl")
            original_sl = pos.get("stop_loss")

            direction = pos.get("direction", "BUY")
            action = "Bought" if direction == "BUY" else "Sold"
            pnl_sign = "+" if pnl_pct >= 0 else ""
            msg += f"\n{i}. **{ticker}** — {action} ₹{float(entry):,.0f} → Now ₹{float(current):,.0f} ({pnl_sign}{pnl_pct:.1f}%)\n"

            if rec == "HOLD":
                emoji = "🟢" if pnl_pct > 0 else "🟡"
                msg += f"   {emoji} Recommendation: Hold"
                if "overnight" in reason or "momentum" in reason:
                    msg += " overnight"
                msg += f" — {reason}\n"
                # Trailing SL: for BUY it moves up, for SELL it moves down
                sl_improved = False
                if new_trailing and original_sl:
                    if direction == "BUY" and new_trailing > float(original_sl):
                        sl_improved = True
                    elif direction == "SELL" and new_trailing < float(original_sl):
                        sl_improved = True
                if sl_improved:
                    msg += f"   New trailing SL: ₹{new_trailing:,.0f}\n"
                elif original_sl:
                    msg += f"   Original SL: ₹{float(original_sl):,.0f} still valid\n"
            elif rec == "EXIT":
                msg += f"   🔴 Recommendation: Exit now — {reason}\n"
            else:
                msg += f"   🟡 Recommendation: {rec} — {reason}\n"
    else:
        msg += "_No open positions._\n"

    msg += f"\n**Today's P&L:** ₹{today_pnl:+,.0f} ({today_pnl_pct:+.1f}%)\n"
    if week_total > 0:
        msg += f"**Win rate this week:** {week_wins}/{week_total} ({week_wins/week_total*100:.0f}%)"
    else:
        msg += "**Win rate this week:** No closed trades yet"

    return msg


async def run_evening_analysis():
    """
    Evening analysis — runs at 8:00 PM IST on trading days.
    Scans ~200 stocks for setups, picks top 5, runs full analysis, sends report.
    """
    from config import EVENING_ANALYSIS_ENABLED
    if not EVENING_ANALYSIS_ENABLED:
        log.info("Evening analysis is disabled")
        return

    today = datetime.now(IST).date()
    if not is_market_day(today):
        log.info(f"Skipping evening analysis — not a trading day ({today})")
        return

    log.info("=== EVENING ANALYSIS STARTED ===")
    try:
        await asyncio.wait_for(_run_evening_analysis_inner(), timeout=600)
    except asyncio.TimeoutError:
        log.error("Evening analysis exceeded 10-minute timeout")
        try:
            await _send_telegram("⚠️ Evening analysis timed out (10 min limit).")
        except Exception:
            pass
    except Exception as e:
        log.error(f"Evening analysis failed: {e}")
        try:
            await _send_telegram(f"⚠️ Evening analysis failed: {str(e)[:200]}")
        except Exception:
            pass


async def _run_evening_analysis_inner():
    """Inner evening analysis logic — scan, rank, analyze, format, send."""
    from agents.evening_scanner import run_evening_scan
    from data.india_indicators import fetch_all_india_indicators
    from config import EVENING_TOP_PICKS

    loop = asyncio.get_running_loop()

    # Run scan and fetch indicators in parallel
    scan_task = run_evening_scan(top_n=EVENING_TOP_PICKS)
    indicator_task = loop.run_in_executor(_executor, fetch_all_india_indicators)

    scan_result, india_indicators = await asyncio.gather(scan_task, indicator_task)

    msg = _format_evening_report(scan_result, india_indicators)
    await _send_telegram(msg)

    log.info(f"=== EVENING ANALYSIS COMPLETE — {len(scan_result.get('picks', []))} picks sent ===")


def _format_evening_report(scan_result: dict, india_indicators: dict | None) -> str:
    """Format the evening analysis report for Telegram."""
    today = datetime.now(IST)
    tomorrow = today + timedelta(days=1)
    # Skip weekends for "tomorrow"
    while tomorrow.weekday() >= 5:
        tomorrow += timedelta(days=1)

    msg = f"🌙 **Evening Market Analysis — {today.strftime('%d %b %Y')}**\n"
    msg += "=" * 40 + "\n\n"

    # Market summary
    msg += "📈 **Today's Market Summary**\n"
    if india_indicators:
        vix = india_indicators.get("india_vix", {})
        fii = india_indicators.get("fii_dii", {})

        vix_val = vix.get("india_vix", "N/A")
        msg += f"India VIX: {vix_val}"
        if vix_val != "N/A":
            try:
                v = float(vix_val)
                if v < 15:
                    msg += " (Low — favorable)"
                elif v < 20:
                    msg += " (Moderate)"
                elif v < 25:
                    msg += " (Elevated)"
                else:
                    msg += " (High — caution)"
            except (ValueError, TypeError):
                pass
        msg += "\n"

        fii_stance = fii.get("fii_stance", "")
        fii_deriv = fii.get("fii_derivative_net_cr")
        if fii_deriv is not None:
            fii_emoji = "🟢" if fii_deriv > 0 else "🔴"
            msg += f"FII: {fii_emoji} ₹{fii_deriv:,.0f} Cr (derivatives) — {fii_stance}\n"
        elif fii_stance:
            msg += f"FII: {fii.get('fii_net_value', 'N/A')} — {fii_stance}\n"

        dii_net = fii.get("dii_net_value", "N/A")
        msg += f"DII: {dii_net}\n"
    else:
        msg += "Market indicators unavailable\n"

    # Sector momentum
    sector_momentum = scan_result.get("sector_momentum", {})
    if sector_momentum:
        msg += "\n📊 **Sector Momentum (5-day)**\n"
        for i, (sector, data) in enumerate(list(sector_momentum.items())[:5]):
            change = data.get("avg_change_5d", 0)
            emoji = "🟢" if change > 0 else "🔴" if change < 0 else "⚪"
            msg += f"  {emoji} {sector}: {change:+.1f}%\n"

    # Top picks
    picks = scan_result.get("picks", [])
    msg += f"\n🎯 **Tomorrow's Best Picks ({tomorrow.strftime('%d %b')})**\n\n"

    if picks:
        for i, pick in enumerate(picks, 1):
            ticker = pick.get("ticker", "?")
            signal = pick.get("final_signal", "HOLD")
            confidence = pick.get("final_confidence", 0)
            total_score = pick.get("total_score", 5.0)
            entry = pick.get("entry_price")
            sl = pick.get("stop_loss")
            target = pick.get("target_price")
            rr = pick.get("risk_reward_ratio", "N/A")

            # Setup info from evening scan
            setups = pick.get("evening_setups", [])
            setup_labels = [s.get("label", "") for s in setups if s.get("label")]
            scan_data = pick.get("evening_scan_data", {})

            if signal == "BUY":
                emoji = "🟢"
                label = "STRONG BUY" if confidence >= 8 else "BUY"
            elif signal == "SELL":
                emoji = "🔴"
                label = "AVOID"
            else:
                emoji = "🟡"
                label = "WATCH"

            msg += f"{i}. {emoji} **{ticker}** — {label} ({confidence}/10)\n"

            if setup_labels:
                msg += f"   Setup: {', '.join(setup_labels)}\n"

            # Key metrics from scan
            rsi = scan_data.get("rsi")
            vol_ratio = scan_data.get("volume_ratio")
            if rsi is not None:
                msg += f"   RSI: {rsi:.0f}"
                if vol_ratio:
                    msg += f" | Volume: {vol_ratio:.1f}x avg"
                msg += "\n"

            # Setup reasons (top 2)
            for setup in setups[:1]:
                reasons = setup.get("reasons", [])[:2]
                if reasons:
                    msg += f"   {', '.join(reasons)}\n"

            # Verifier reasoning
            reasoning = pick.get("verdict_reasoning", "")
            if reasoning:
                msg += f"   _{reasoning[:120]}_\n"

            if signal == "BUY" and entry and sl and target:
                msg += f"   Entry: ₹{float(entry):,.0f} | SL: ₹{float(sl):,.0f} | Target: ₹{float(target):,.0f}\n"
                msg += f"   Risk/Reward: {rr}\n"
                msg += f"   Best entry: First 15 mins after open\n"

            msg += "\n"
    else:
        msg += "_No strong setups found today. Markets may be range-bound._\n\n"

    # Scan stats
    msg += f"📋 Scanned {scan_result.get('stocks_scanned', 0)} stocks"
    msg += f" | {scan_result.get('candidates_found', 0)} candidates"
    msg += f" | {scan_result.get('scan_time_seconds', 0)}s\n"

    return msg


def start_scheduler(telegram_app=None):
    """
    Initialize and start the APScheduler with morning, closing, and evening jobs.
    Must be called from within an async context (after event loop is running).
    """
    global _scheduler, _telegram_app
    _telegram_app = telegram_app

    if _scheduler and _scheduler.running:
        log.warning("Scheduler already running")
        return _scheduler

    _scheduler = AsyncIOScheduler(timezone="Asia/Kolkata")

    from config import (
        MORNING_BRIEFING_HOUR, MORNING_BRIEFING_MINUTE,
        CLOSING_BRIEFING_HOUR, CLOSING_BRIEFING_MINUTE,
        EVENING_ANALYSIS_HOUR, EVENING_ANALYSIS_MINUTE,
    )

    # Morning briefing: configurable time, Monday-Friday
    _scheduler.add_job(
        run_morning_briefing,
        CronTrigger(hour=MORNING_BRIEFING_HOUR, minute=MORNING_BRIEFING_MINUTE,
                    day_of_week="mon-fri", timezone="Asia/Kolkata"),
        id="morning_briefing",
        name="Morning Briefing",
        misfire_grace_time=300,  # 5 min grace
        coalesce=True,
    )

    # Closing briefing: configurable time, Monday-Friday
    _scheduler.add_job(
        run_closing_briefing,
        CronTrigger(hour=CLOSING_BRIEFING_HOUR, minute=CLOSING_BRIEFING_MINUTE,
                    day_of_week="mon-fri", timezone="Asia/Kolkata"),
        id="closing_briefing",
        name="Closing Briefing",
        misfire_grace_time=300,
        coalesce=True,
    )

    # Evening analysis: configurable time, Monday-Friday
    _scheduler.add_job(
        run_evening_analysis,
        CronTrigger(hour=EVENING_ANALYSIS_HOUR, minute=EVENING_ANALYSIS_MINUTE,
                    day_of_week="mon-fri", timezone="Asia/Kolkata"),
        id="evening_analysis",
        name="Evening Analysis",
        misfire_grace_time=600,  # 10 min grace
        coalesce=True,
    )

    _scheduler.start()
    log.info(f"Scheduler started — Morning: {MORNING_BRIEFING_HOUR}:{MORNING_BRIEFING_MINUTE:02d}, "
             f"Closing: {CLOSING_BRIEFING_HOUR}:{CLOSING_BRIEFING_MINUTE:02d}, "
             f"Evening: {EVENING_ANALYSIS_HOUR}:{EVENING_ANALYSIS_MINUTE:02d} IST (weekdays)")
    return _scheduler


def stop_scheduler():
    """Stop the scheduler gracefully."""
    global _scheduler
    if _scheduler and _scheduler.running:
        _scheduler.shutdown(wait=False)
        log.info("Scheduler stopped")
    _scheduler = None
