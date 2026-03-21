"""
Trade execution bridge — routes orders to paper trading or Angel One live trading.

When PAPER_TRADING_MODE=True (default): all trades go to paper_trade module.
When PAPER_TRADING_MODE=False: trades go to Angel One with paper trade as fallback.

Safety: Live trading requires explicit confirmation via AUTO_EXECUTE_TRADES=True.
"""
from config import PAPER_TRADING_MODE, AUTO_EXECUTE_TRADES
from utils.logger import get_logger

log = get_logger(__name__)


def execute_trade(ticker: str, direction: str, entry_price: float,
                  stop_loss: float, target_price: float, quantity: int,
                  auto_confirmed: bool = False) -> dict:
    """
    Execute a trade through the appropriate channel.

    Args:
        ticker: Stock ticker (e.g., "RELIANCE.NS")
        direction: "BUY" or "SELL"
        entry_price: Entry price
        stop_loss: Stop loss price
        target_price: Target price
        quantity: Number of shares
        auto_confirmed: True if this was auto-triggered (scanner/briefing)

    Returns dict with success status, trade details, and execution mode.
    """
    if PAPER_TRADING_MODE:
        return _execute_paper(ticker, direction, entry_price, stop_loss, target_price, quantity)

    # Live trading mode
    if not AUTO_EXECUTE_TRADES and auto_confirmed:
        # Auto-trades blocked in live mode unless explicitly enabled
        log.warning(f"[Bridge] Auto-trade blocked in live mode: {direction} {ticker}")
        return {
            "success": False,
            "mode": "LIVE",
            "error": "Auto-execution disabled in live mode. Set AUTO_EXECUTE_TRADES=True to enable.",
        }

    return _execute_live(ticker, direction, entry_price, stop_loss, target_price, quantity)


def _execute_paper(ticker: str, direction: str, entry_price: float,
                   stop_loss: float, target_price: float, quantity: int) -> dict:
    """Route to paper trading module."""
    from trading.paper_trade import open_position
    result = open_position(ticker, direction, entry_price, stop_loss, target_price, quantity)
    result["mode"] = "PAPER"
    return result


def _execute_live(ticker: str, direction: str, entry_price: float,
                  stop_loss: float, target_price: float, quantity: int) -> dict:
    """
    Execute via Angel One live trading.
    Also records a parallel paper trade for tracking.
    """
    from trading.angel_one import is_connected, search_symbol, place_order
    from trading.paper_trade import open_position

    if not is_connected():
        log.warning("[Bridge] Angel One not connected — falling back to paper trade")
        result = open_position(ticker, direction, entry_price, stop_loss, target_price, quantity)
        result["mode"] = "PAPER"
        result["fallback"] = True
        result["fallback_reason"] = "Angel One not connected"
        return result

    # Resolve symbol
    symbol_info = search_symbol(ticker)
    if not symbol_info:
        log.warning(f"[Bridge] Symbol not found for {ticker} — falling back to paper trade")
        result = open_position(ticker, direction, entry_price, stop_loss, target_price, quantity)
        result["mode"] = "PAPER"
        result["fallback"] = True
        result["fallback_reason"] = f"Symbol not found: {ticker}"
        return result

    # Place live order
    order_result = place_order(
        symbol_token=symbol_info["symboltoken"],
        symbol=symbol_info["tradingsymbol"],
        qty=quantity,
        side=direction,
        price=0,  # Market order
        order_type="MARKET",
        exchange=symbol_info.get("exchange", "NSE"),
    )

    if not order_result or not order_result.get("success"):
        error = order_result.get("error", "Unknown error") if order_result else "No response"
        log.error(f"[Bridge] Live order failed for {ticker}: {error}")
        # Fall back to paper trade
        result = open_position(ticker, direction, entry_price, stop_loss, target_price, quantity)
        result["mode"] = "PAPER"
        result["fallback"] = True
        result["fallback_reason"] = f"Live order failed: {error}"
        return result

    # Record parallel paper trade for tracking
    paper_result = open_position(ticker, direction, entry_price, stop_loss, target_price, quantity)

    log.info(f"[Bridge] LIVE order placed: {direction} {quantity}x {ticker} — Order ID: {order_result.get('order_id')}")

    return {
        "success": True,
        "mode": "LIVE",
        "order_id": order_result.get("order_id"),
        "trade_id": paper_result.get("trade_id"),
        "ticker": ticker,
        "direction": direction,
        "entry_price": entry_price,
        "stop_loss": stop_loss,
        "target_price": target_price,
        "quantity": quantity,
        "investment": round(entry_price * quantity, 2),
    }


def get_execution_mode() -> str:
    """Return current execution mode string."""
    if PAPER_TRADING_MODE:
        return "PAPER"
    return "LIVE"
