"""
Angel One (SmartAPI) broker integration.
Provides real-time data and order execution for Indian markets.
Falls back gracefully to yfinance if Angel One is unavailable.
"""
import pyotp
from SmartApi import SmartConnect
from config import (
    ANGEL_ONE_ENABLED, ANGEL_ONE_API_KEY, ANGEL_ONE_CLIENT_ID,
    ANGEL_ONE_PASSWORD, ANGEL_ONE_TOTP_SECRET,
)
from utils.logger import get_logger

log = get_logger(__name__)

_session = None
_auth_token = None
_feed_token = None

# Cache: Yahoo ticker → Angel One symbol token (e.g., "RELIANCE.NS" → "2885")
# Bounded to prevent unbounded memory growth during continuous scanning
_SYMBOL_CACHE_MAX = 600
_symbol_cache: dict[str, dict] = {}


def _is_configured() -> bool:
    """Check if Angel One credentials are configured and enabled."""
    if not ANGEL_ONE_ENABLED:
        return False
    return (
        ANGEL_ONE_API_KEY != "YOUR_ANGEL_ONE_API_KEY"
        and ANGEL_ONE_CLIENT_ID != "YOUR_CLIENT_ID"
        and ANGEL_ONE_PASSWORD != "YOUR_PASSWORD"
        and ANGEL_ONE_TOTP_SECRET != "YOUR_TOTP_SECRET"
    )


def is_connected() -> bool:
    """Check if Angel One session is active."""
    return _session is not None


def connect() -> SmartConnect | None:
    """
    Authenticate with Angel One SmartAPI.
    Caches session to avoid repeated logins.
    Returns SmartConnect object or None if unconfigured/failed.
    """
    global _session, _auth_token, _feed_token

    if not _is_configured():
        return None

    if _session is not None:
        return _session

    try:
        log.info("Connecting to Angel One SmartAPI...")
        obj = SmartConnect(api_key=ANGEL_ONE_API_KEY)
        totp = pyotp.TOTP(ANGEL_ONE_TOTP_SECRET).now()

        data = obj.generateSession(ANGEL_ONE_CLIENT_ID, ANGEL_ONE_PASSWORD, totp)

        if data.get("status"):
            _auth_token = data["data"]["jwtToken"]
            _feed_token = obj.getfeedToken()
            _session = obj
            log.info("Angel One connected successfully")
            return obj
        else:
            log.error(f"Angel One login failed: {data.get('message', 'Unknown error')}")
            return None

    except Exception as e:
        log.error(f"Angel One connection error: {e}")
        return None


def disconnect():
    """Logout from Angel One."""
    global _session, _auth_token, _feed_token
    if _session:
        try:
            _session.terminateSession(ANGEL_ONE_CLIENT_ID)
            log.info("Angel One session terminated")
        except Exception as e:
            log.warning(f"Error terminating Angel One session: {e}")
    _session = None
    _auth_token = None
    _feed_token = None


def _ticker_to_symbol(ticker: str) -> str:
    """Convert Yahoo ticker to Angel One trading symbol.
    'RELIANCE.NS' → 'RELIANCE', 'M&M.NS' → 'M&M'
    """
    return ticker.replace(".NS", "").replace(".BO", "")


def search_symbol(ticker: str) -> dict | None:
    """
    Look up Angel One symbol token for a Yahoo-format ticker.
    Uses searchScrip API and caches the result.
    Returns dict with 'symboltoken', 'tradingsymbol', 'exchange' or None.
    """
    if ticker in _symbol_cache:
        return _symbol_cache[ticker]

    session = connect()
    if not session:
        return None

    # Evict oldest entries if cache is full
    if len(_symbol_cache) >= _SYMBOL_CACHE_MAX:
        # Remove first 100 entries (oldest inserted, dict is insertion-ordered)
        for key in list(_symbol_cache)[:100]:
            del _symbol_cache[key]

    symbol = _ticker_to_symbol(ticker)
    try:
        results = session.searchScrip("NSE", symbol)
        if results and results.get("status") and results.get("data"):
            # Find the best EQ match
            for item in results["data"]:
                tsym = item.get("tradingsymbol", "")
                # Prefer exact EQ match (e.g., "RELIANCE-EQ" or exact symbol)
                if tsym == f"{symbol}-EQ" or tsym == symbol:
                    entry = {
                        "symboltoken": item["symboltoken"],
                        "tradingsymbol": tsym,
                        "exchange": "NSE",
                    }
                    _symbol_cache[ticker] = entry
                    return entry
            # Fallback: first result
            item = results["data"][0]
            entry = {
                "symboltoken": item["symboltoken"],
                "tradingsymbol": item.get("tradingsymbol", symbol),
                "exchange": "NSE",
            }
            _symbol_cache[ticker] = entry
            return entry
        return None
    except Exception as e:
        log.warning(f"Angel One symbol search failed for {ticker}: {e}")
        return None


def get_ltp_by_ticker(ticker: str) -> float | None:
    """
    Get Last Traded Price using a Yahoo-format ticker (e.g., 'RELIANCE.NS').
    Resolves the symbol token automatically.
    Returns price as float or None if unavailable.
    """
    sym = search_symbol(ticker)
    if not sym:
        return None
    return get_ltp(sym["symboltoken"], sym["exchange"], sym["tradingsymbol"])


def _reconnect() -> SmartConnect | None:
    """Force a fresh session (e.g., after token expiry).
    Retries once after waiting for a fresh TOTP window if the first attempt fails."""
    import time as _time
    global _session
    _session = None  # Clear cached session so connect() re-authenticates
    result = connect()
    if result is not None:
        return result
    # TOTP may have rotated — wait for next 30s window and retry
    log.info("Angel One reconnect failed, waiting for fresh TOTP window...")
    _session = None
    _time.sleep(min(30 - (_time.time() % 30) + 1, 31))
    return connect()


def get_ltp(symbol_token: str, exchange: str = "NSE", trading_symbol: str = "") -> float | None:
    """
    Get Last Traded Price from Angel One.
    Auto-reconnects once if the session has expired.

    Args:
        symbol_token: Angel One symbol token (e.g., "2885" for RELIANCE)
        exchange: "NSE" or "BSE"
        trading_symbol: Angel One trading symbol (e.g., "RELIANCE-EQ")
    """
    session = connect()
    if not session:
        return None

    tsym = trading_symbol or symbol_token

    try:
        data = session.ltpData(exchange, tsym, symbol_token)
        if data.get("status") and data.get("data"):
            return float(data["data"]["ltp"])
        # Session may have expired — try reconnect once
        if data.get("message") and "Invalid" in str(data.get("message", "")):
            log.warning("Angel One session expired, reconnecting...")
            session = _reconnect()
            if session:
                data = session.ltpData(exchange, tsym, symbol_token)
                if data.get("status") and data.get("data"):
                    return float(data["data"]["ltp"])
        return None
    except Exception as e:
        log.error(f"Angel One LTP fetch failed for {symbol_token}: {e}")
        # Try reconnect on exception (e.g., connection reset)
        try:
            session = _reconnect()
            if session:
                data = session.ltpData(exchange, tsym, symbol_token)
                if data.get("status") and data.get("data"):
                    return float(data["data"]["ltp"])
        except Exception:
            pass
        return None


def get_candle_data(symbol_token: str, interval: str = "ONE_DAY",
                    from_date: str = None, to_date: str = None,
                    exchange: str = "NSE") -> list | None:
    """
    Get historical candle data from Angel One.

    Args:
        symbol_token: Angel One symbol token
        interval: ONE_MINUTE, FIVE_MINUTE, FIFTEEN_MINUTE, ONE_HOUR, ONE_DAY
        from_date: "YYYY-MM-DD HH:MM" format
        to_date: "YYYY-MM-DD HH:MM" format
        exchange: "NSE" or "BSE"
    """
    session = connect()
    if not session:
        return None

    params = {
        "exchange": exchange,
        "symboltoken": symbol_token,
        "interval": interval,
        "fromdate": from_date,
        "todate": to_date,
    }

    try:
        data = session.getCandleData(params)
        if data.get("status") and data.get("data"):
            return data["data"]
        return None
    except Exception as e:
        log.error(f"Angel One candle data failed for {symbol_token}: {e}")
        # Try reconnect once
        try:
            session = _reconnect()
            if session:
                data = session.getCandleData(params)
                if data.get("status") and data.get("data"):
                    return data["data"]
        except Exception:
            pass
        return None


def get_candle_data_by_ticker(ticker: str, interval: str = "ONE_DAY",
                              from_date: str = None, to_date: str = None) -> list | None:
    """Get candle data using a Yahoo-format ticker."""
    sym = search_symbol(ticker)
    if not sym:
        return None
    return get_candle_data(sym["symboltoken"], interval, from_date, to_date, sym["exchange"])


def place_order(symbol_token: str, symbol: str, qty: int, side: str,
                price: float = 0, order_type: str = "MARKET",
                exchange: str = "NSE") -> dict | None:
    """
    Place an order via Angel One. For future live trading.

    Args:
        symbol_token: Angel One symbol token
        symbol: Trading symbol (e.g., "RELIANCE-EQ")
        qty: Number of shares
        side: "BUY" or "SELL"
        price: Limit price (0 for market orders)
        order_type: "MARKET" or "LIMIT"
        exchange: "NSE" or "BSE"
    """
    session = connect()
    if not session:
        return {"success": False, "error": "Angel One not connected"}

    try:
        order_params = {
            "variety": "NORMAL",
            "tradingsymbol": symbol,
            "symboltoken": symbol_token,
            "transactiontype": side,
            "exchange": exchange,
            "ordertype": order_type,
            "producttype": "DELIVERY",
            "duration": "DAY",
            "price": str(price),
            "squareoff": "0",
            "stoploss": "0",
            "quantity": str(qty),
        }

        order_id = session.placeOrder(order_params)
        log.info(f"Angel One order placed: {side} {qty}x {symbol} — Order ID: {order_id}")
        return {"success": True, "order_id": order_id}

    except Exception as e:
        log.error(f"Angel One order failed: {e}")
        return {"success": False, "error": str(e)}


def get_positions() -> list | None:
    """Get current open positions from Angel One."""
    session = connect()
    if not session:
        return None

    try:
        data = session.position()
        if data.get("status") and data.get("data"):
            return data["data"]
        return []
    except Exception as e:
        log.error(f"Angel One positions fetch failed: {e}")
        return None


def get_holdings() -> list | None:
    """Get current portfolio holdings from Angel One."""
    session = connect()
    if not session:
        return None

    try:
        data = session.holding()
        if data.get("status") and data.get("data"):
            return data["data"]
        return []
    except Exception as e:
        log.error(f"Angel One holdings fetch failed: {e}")
        return None
