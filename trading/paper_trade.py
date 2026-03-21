"""
Paper trading simulator.
Tracks virtual trades, portfolio, and performance using SQLite.
Uses Angel One real-time LTP as primary price source, yfinance as fallback.
"""
from data.fetcher import fetch_live_price
from memory.db import save_trade, update_trade, get_open_trades, get_closed_trades, get_performance_summary
from config import (
    DEFAULT_CAPITAL, SLIPPAGE_PCT, BROKERAGE_PCT, STT_PCT, OTHER_CHARGES_PCT,
)
from utils.logger import get_logger

log = get_logger(__name__)


def calculate_trade_costs(entry_price: float, exit_price: float, quantity: int,
                          direction: str = "BUY") -> dict:
    """
    Calculate realistic trading costs for Indian markets (delivery trades).

    Costs per side:
    - Slippage: ~0.1% (market impact, bid-ask spread)
    - Brokerage: ~0.03% (discount broker like Zerodha/Angel One)
    - STT: 0.1% on sell side only (delivery)
    - Other: ~0.02% (exchange txn + SEBI + stamp duty)

    Returns dict with cost breakdown and net P&L after costs.
    """
    if quantity <= 0 or entry_price <= 0 or exit_price <= 0:
        return {"total_costs": 0.0, "net_pnl": 0.0, "cost_breakdown": {}}

    entry_value = entry_price * quantity
    exit_value = exit_price * quantity

    # Slippage on both sides
    slippage_entry = entry_value * SLIPPAGE_PCT
    slippage_exit = exit_value * SLIPPAGE_PCT

    # Brokerage on both sides
    brokerage_entry = entry_value * BROKERAGE_PCT
    brokerage_exit = exit_value * BROKERAGE_PCT

    # STT on sell side only (for delivery)
    if direction == "BUY":
        stt = exit_value * STT_PCT  # Sell at exit
    else:
        stt = entry_value * STT_PCT  # Sell at entry (short)

    # Other charges on both sides
    other_entry = entry_value * OTHER_CHARGES_PCT
    other_exit = exit_value * OTHER_CHARGES_PCT

    total_costs = round(
        slippage_entry + slippage_exit +
        brokerage_entry + brokerage_exit +
        stt + other_entry + other_exit, 2
    )

    # Gross P&L
    if direction == "BUY":
        gross_pnl = (exit_price - entry_price) * quantity
    else:
        gross_pnl = (entry_price - exit_price) * quantity

    net_pnl = round(gross_pnl - total_costs, 2)

    return {
        "gross_pnl": round(gross_pnl, 2),
        "total_costs": total_costs,
        "net_pnl": net_pnl,
        "cost_pct": round((total_costs / entry_value) * 100, 3),
        "cost_breakdown": {
            "slippage": round(slippage_entry + slippage_exit, 2),
            "brokerage": round(brokerage_entry + brokerage_exit, 2),
            "stt": round(stt, 2),
            "other_charges": round(other_entry + other_exit, 2),
        },
    }


def _get_current_price(ticker: str, timeout: int = 15) -> tuple[float | None, str]:
    """
    Get current price for a ticker with timeout protection.
    PRIMARY: Angel One real-time LTP.
    FALLBACK: yfinance via fetch_live_price.
    Returns (price, source) tuple.
    """
    import concurrent.futures

    def _fetch():
        # Try Angel One first for real-time price
        try:
            from trading.angel_one import is_connected, get_ltp_by_ticker
            if is_connected():
                price = get_ltp_by_ticker(ticker)
                if price is not None and price > 0:
                    return price, "angel_one"
        except Exception:
            pass

        # Fallback to yfinance (which also tries Angel One internally)
        live = fetch_live_price(ticker)
        if live and live.get("last_price"):
            return live["last_price"], live.get("source", "yfinance")
        return None, ""

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_fetch)
            return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        log.warning(f"Price fetch timed out for {ticker} after {timeout}s")
        return None, ""


def open_position(ticker: str, direction: str, entry_price: float,
                  stop_loss: float, target_price: float, quantity: int) -> dict:
    """Open a new paper trade position."""
    try:
        if not ticker or not direction:
            return {"success": False, "error": "Ticker and direction are required"}
        if quantity is None or quantity <= 0:
            return {"success": False, "error": "Quantity must be a positive integer"}
        if entry_price is None or entry_price <= 0:
            return {"success": False, "error": "Entry price must be positive"}
        if stop_loss is None or stop_loss <= 0:
            return {"success": False, "error": "Stop loss must be positive"}

        direction = direction.upper()
        if direction not in ("BUY", "SELL"):
            return {"success": False, "error": f"Invalid direction: {direction}"}

        trade_id = save_trade(ticker, direction, entry_price, stop_loss, target_price, quantity)
        if trade_id:
            investment = round(entry_price * quantity, 2)
            log.info(f"Paper trade opened: {direction} {quantity}x {ticker} @ {entry_price} (ID: {trade_id})")
            return {
                "success": True,
                "trade_id": trade_id,
                "ticker": ticker,
                "direction": direction,
                "entry_price": entry_price,
                "stop_loss": stop_loss,
                "target_price": target_price,
                "quantity": quantity,
                "investment": investment,
            }
        return {"success": False, "error": "Failed to save trade to database"}
    except Exception as e:
        log.error(f"Failed to open position for {ticker}: {e}")
        return {"success": False, "error": str(e)}


def close_position(trade_id: int, exit_price: float = None, reason: str = "manual") -> dict:
    """
    Close an open paper trade.
    If no exit_price provided, fetches current market price.
    """
    try:
        # Get the trade details first
        open_trades = get_open_trades()
        trade = next((t for t in open_trades if t["id"] == trade_id), None)

        if not trade:
            return {"success": False, "error": f"No open trade found with ID {trade_id}"}

        # Fetch current price if not provided
        if exit_price is None:
            exit_price, _ = _get_current_price(trade["ticker"])
            if exit_price is None:
                return {"success": False, "error": f"Could not fetch current price for {trade['ticker']}"}

        if exit_price <= 0:
            return {"success": False, "error": f"Invalid exit price: {exit_price}"}

        success = update_trade(trade_id, exit_price, reason)
        if success:
            quantity = trade.get("quantity", 0)
            entry = trade.get("entry_price", 0)

            # Calculate costs and net P&L
            costs = calculate_trade_costs(entry, exit_price, quantity, trade["direction"])
            gross_pnl = costs.get("gross_pnl", 0.0)
            net_pnl = costs.get("net_pnl", 0.0)
            total_costs = costs.get("total_costs", 0.0)
            investment = entry * quantity if entry and quantity else 1
            net_pnl_pct = round((net_pnl / investment) * 100, 2) if investment > 0 else 0.0

            log.info(f"Paper trade #{trade_id} closed: Gross={gross_pnl:.2f}, Costs={total_costs:.2f}, Net={net_pnl:.2f} ({net_pnl_pct:.2f}%)")
            return {
                "success": True,
                "trade_id": trade_id,
                "ticker": trade["ticker"],
                "direction": trade["direction"],
                "entry_price": entry,
                "exit_price": exit_price,
                "quantity": quantity,
                "pnl": gross_pnl,
                "net_pnl": net_pnl,
                "pnl_percent": round((gross_pnl / investment) * 100, 2) if investment > 0 else 0.0,
                "net_pnl_percent": net_pnl_pct,
                "trading_costs": total_costs,
                "cost_breakdown": costs.get("cost_breakdown", {}),
                "reason": reason,
            }
        return {"success": False, "error": "Failed to update trade in database"}
    except Exception as e:
        log.error(f"Failed to close position #{trade_id}: {e}")
        return {"success": False, "error": str(e)}


def get_portfolio_summary() -> dict:
    """Get current paper trading portfolio summary with unrealized P&L."""
    try:
        open_trades = get_open_trades()
        perf = get_performance_summary()

        portfolio = {
            "starting_capital": DEFAULT_CAPITAL,
            "open_positions": [],
            "total_invested": 0.0,
            "total_unrealized_pnl": 0.0,
            "total_realized_pnl": perf.get("total_pnl", 0.0),
            "performance": perf,
        }

        # Fetch all prices in parallel instead of sequentially
        import concurrent.futures
        price_map = {}
        if open_trades:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(open_trades))) as pool:
                futures = {pool.submit(_get_current_price, t["ticker"]): t["ticker"] for t in open_trades}
                for future in concurrent.futures.as_completed(futures):
                    ticker = futures[future]
                    try:
                        price_map[ticker] = future.result(timeout=20)
                    except Exception:
                        price_map[ticker] = (None, "")

        for trade in open_trades:
            current_price, price_source = price_map.get(trade["ticker"], (None, ""))

            entry = trade.get("entry_price", 0)
            quantity = trade.get("quantity", 0)
            invested = round(entry * quantity, 2) if entry and quantity else 0.0

            position = {
                "id": trade["id"],
                "ticker": trade["ticker"],
                "direction": trade["direction"],
                "entry_price": entry,
                "current_price": current_price,
                "price_source": price_source,
                "stop_loss": trade.get("stop_loss"),
                "target_price": trade.get("target_price"),
                "quantity": quantity,
                "invested": invested,
                "trailing_sl": trade.get("trailing_sl"),
                "highest_price": trade.get("highest_price"),
                "unrealized_pnl": None,
                "unrealized_pnl_percent": None,
                "stop_hit": False,
                "target_hit": False,
            }

            if current_price is not None and current_price > 0 and quantity > 0 and entry > 0:
                costs = calculate_trade_costs(entry, current_price, quantity, trade["direction"])
                unrealized_gross = costs["gross_pnl"]
                unrealized_net = costs["net_pnl"]
                position["unrealized_pnl"] = round(unrealized_gross, 2)
                position["unrealized_net_pnl"] = round(unrealized_net, 2)
                position["estimated_costs"] = costs["total_costs"]
                position["unrealized_pnl_percent"] = round(
                    (unrealized_gross / invested) * 100, 2
                ) if invested > 0 else 0.0
                position["unrealized_net_pnl_percent"] = round(
                    (unrealized_net / invested) * 100, 2
                ) if invested > 0 else 0.0
                portfolio["total_unrealized_pnl"] += unrealized_net

                # Check if stop loss or target hit
                sl = trade.get("stop_loss")
                tp = trade.get("target_price")
                if trade["direction"] == "BUY":
                    position["stop_hit"] = sl is not None and current_price <= sl
                    position["target_hit"] = tp is not None and current_price >= tp
                else:
                    position["stop_hit"] = sl is not None and current_price >= sl
                    position["target_hit"] = tp is not None and current_price <= tp

            portfolio["total_invested"] += invested
            portfolio["open_positions"].append(position)

        portfolio["total_unrealized_pnl"] = round(portfolio["total_unrealized_pnl"], 2)
        realized = portfolio["total_realized_pnl"]
        invested = portfolio["total_invested"]
        available = round(DEFAULT_CAPITAL + realized - invested, 2)

        portfolio["available_capital"] = available
        portfolio["total_equity"] = round(
            DEFAULT_CAPITAL + realized + portfolio["total_unrealized_pnl"], 2
        )

        # Warn if capital is critically low
        if available < 0:
            portfolio["capital_warning"] = "Available capital is negative — no new positions recommended"
        elif available < DEFAULT_CAPITAL * 0.1:
            portfolio["capital_warning"] = "Available capital below 10% — consider closing positions"

        return portfolio
    except Exception as e:
        log.error(f"Failed to get portfolio summary: {e}")
        return {"error": str(e), "starting_capital": DEFAULT_CAPITAL}


def track_daily_pnl() -> dict:
    """Calculate today's P&L from open and closed trades."""
    try:
        from memory.db import get_closed_trades
        from datetime import date

        portfolio = get_portfolio_summary()
        unrealized = portfolio.get("total_unrealized_pnl", 0.0)

        # Sum only today's realized P&L from closed trades
        today = date.today()
        closed = get_closed_trades(limit=100)
        today_realized = 0.0
        today_trades = 0
        today_wins = 0
        for t in closed:
            exit_date = t.get("exit_date")
            if exit_date:
                try:
                    if isinstance(exit_date, str):
                        ed = date.fromisoformat(exit_date[:10])
                    elif hasattr(exit_date, "date"):
                        ed = exit_date.date()
                    else:
                        ed = exit_date
                    if ed == today:
                        today_realized += t.get("pnl", 0.0)
                        today_trades += 1
                        if t.get("pnl", 0) > 0:
                            today_wins += 1
                except Exception:
                    pass

        return {
            "realized_pnl": round(today_realized, 2),
            "unrealized_pnl": round(unrealized, 2),
            "total_pnl": round(today_realized + unrealized, 2),
            "win_rate": round(today_wins / today_trades * 100, 1) if today_trades else 0.0,
            "total_trades": today_trades,
            "open_positions": len(portfolio.get("open_positions", [])),
        }
    except Exception as e:
        log.error(f"Failed to track daily PnL: {e}")
        return {"error": str(e)}
