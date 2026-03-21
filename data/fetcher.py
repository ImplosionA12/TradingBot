"""
Data fetcher module.
Uses Angel One as PRIMARY source for live prices (real-time LTP).
Falls back to yfinance if Angel One is unavailable or returns None.
Fundamentals and technical history still use yfinance.
"""
import time
import concurrent.futures
import yfinance as yf
import pandas as pd
import numpy as np
from utils.logger import get_logger

log = get_logger(__name__)


def _angel_one_ltp(ticker: str) -> float | None:
    """Try to get real-time LTP from Angel One. Returns None if unavailable."""
    try:
        from trading.angel_one import is_connected, get_ltp_by_ticker
        if not is_connected():
            return None
        price = get_ltp_by_ticker(ticker)
        if price is not None and price > 0:
            log.debug(f"Angel One LTP for {ticker}: {price}")
            return price
        return None
    except Exception as e:
        log.debug(f"Angel One LTP unavailable for {ticker}: {e}")
        return None


def _retry(func, *args, retries=2, delay=2, **kwargs):
    """Retry a function on failure with exponential backoff."""
    for attempt in range(retries + 1):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if attempt == retries:
                raise
            log.warning(f"{func.__name__} failed (attempt {attempt + 1}/{retries + 1}): {e}, retrying in {delay}s")
            time.sleep(delay * (attempt + 1))


def _safe_float(value) -> float | None:
    """Safely convert a value to float, returning None on failure."""
    if value is None:
        return None
    try:
        result = float(value)
        if pd.isna(result) or np.isinf(result):
            return None
        return result
    except (ValueError, TypeError):
        return None


def fetch_price_history(ticker: str, period: str = "6mo", timeout: int = 30) -> pd.DataFrame | None:
    """Fetch historical OHLCV data for a ticker using yfinance."""
    try:
        log.info(f"Fetching price history for {ticker}, period={period}")
        stock = yf.Ticker(ticker)

        def _get_history():
            return _retry(stock.history, period=period)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            hist = pool.submit(_get_history).result(timeout=timeout)
        if hist is None or hist.empty:
            log.warning(f"No price history returned for {ticker}")
            return None
        # Normalize column names to title case for consistency
        hist.columns = [c.title() if isinstance(c, str) else c for c in hist.columns]
        # Validate required columns exist
        required = {"Close", "High", "Low", "Volume"}
        if not required.issubset(set(hist.columns)):
            log.warning(f"Missing columns for {ticker}. Got: {list(hist.columns)}")
            return None
        # Drop rows where Close is NaN
        hist = hist.dropna(subset=["Close"])
        if hist.empty:
            log.warning(f"All Close prices are NaN for {ticker}")
            return None
        log.info(f"Got {len(hist)} days of price history for {ticker}")
        return hist
    except concurrent.futures.TimeoutError:
        log.warning(f"Price history fetch timed out for {ticker} after {timeout}s")
        return None
    except Exception as e:
        log.error(f"Failed to fetch price history for {ticker}: {e}")
        return None


def fetch_live_price(ticker: str) -> dict | None:
    """
    Fetch the current/latest price data for a ticker.
    PRIMARY: Angel One real-time LTP.
    FALLBACK: yfinance fast_info → yfinance history.
    """
    try:
        log.info(f"Fetching live price for {ticker}")

        last_price = None
        previous_close = None
        open_price = None
        day_high = None
        day_low = None
        market_cap = None
        source = "yfinance"

        # PRIMARY: Angel One real-time LTP
        angel_price = _angel_one_ltp(ticker)
        if angel_price is not None:
            last_price = angel_price
            source = "angel_one"
            log.info(f"Using Angel One real-time price for {ticker}: {last_price}")

        # FALLBACK: yfinance for price (if Angel One missed) + supplementary fields
        stock = yf.Ticker(ticker)
        try:
            fi = stock.fast_info
            if last_price is None:
                last_price = _safe_float(getattr(fi, "last_price", None))
            previous_close = _safe_float(getattr(fi, "previous_close", None))
            open_price = _safe_float(getattr(fi, "open", None))
            day_high = _safe_float(getattr(fi, "day_high", None))
            day_low = _safe_float(getattr(fi, "day_low", None))
            market_cap = _safe_float(getattr(fi, "market_cap", None))
        except Exception as e:
            log.warning(f"fast_info failed for {ticker}: {e}")

        # Fallback: use recent history if we still don't have a price
        if last_price is None:
            try:
                hist = stock.history(period="5d")
                if hist is not None and not hist.empty:
                    hist.columns = [c.title() if isinstance(c, str) else c for c in hist.columns]
                    if "Close" not in hist.columns:
                        raise KeyError(f"Missing 'Close' column, got: {list(hist.columns)}")
                    last_price = _safe_float(hist["Close"].iloc[-1])
                    if len(hist) >= 2:
                        previous_close = _safe_float(hist["Close"].iloc[-2])
                    open_price = _safe_float(hist["Open"].iloc[-1])
                    day_high = _safe_float(hist["High"].iloc[-1])
                    day_low = _safe_float(hist["Low"].iloc[-1])
            except Exception as e:
                log.warning(f"History fallback failed for {ticker}: {e}")

        if last_price is None:
            log.warning(f"Could not get any price data for {ticker}")
            return None

        result = {
            "last_price": last_price,
            "previous_close": previous_close,
            "open": open_price,
            "day_high": day_high,
            "day_low": day_low,
            "market_cap": market_cap,
            "currency": "INR",
            "source": source,
        }

        # Calculate change safely
        if last_price is not None and previous_close is not None and previous_close > 0:
            result["change"] = round(last_price - previous_close, 2)
            result["change_percent"] = round((result["change"] / previous_close) * 100, 2)
        else:
            result["change"] = None
            result["change_percent"] = None

        return result
    except Exception as e:
        log.error(f"Failed to fetch live price for {ticker}: {e}")
        return None


def fetch_fundamentals(ticker: str, timeout: int = 30) -> dict | None:
    """Fetch fundamental data: P/E, revenue, debt/equity, EPS, etc."""
    try:
        log.info(f"Fetching fundamentals for {ticker}")
        stock = yf.Ticker(ticker)

        def _get_info():
            return stock.info

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            info = pool.submit(_get_info).result(timeout=timeout)
        if not info or not isinstance(info, dict):
            log.warning(f"No fundamental info returned for {ticker}")
            return None

        fundamentals = {
            "pe_ratio": _safe_float(info.get("trailingPE")),
            "forward_pe": _safe_float(info.get("forwardPE")),
            "pb_ratio": _safe_float(info.get("priceToBook")),
            "eps": _safe_float(info.get("trailingEps")),
            "forward_eps": _safe_float(info.get("forwardEps")),
            "revenue": _safe_float(info.get("totalRevenue")),
            "revenue_growth": _safe_float(info.get("revenueGrowth")),
            "profit_margins": _safe_float(info.get("profitMargins")),
            "operating_margins": _safe_float(info.get("operatingMargins")),
            "debt_to_equity": _safe_float(info.get("debtToEquity")),
            "current_ratio": _safe_float(info.get("currentRatio")),
            "roe": _safe_float(info.get("returnOnEquity")),
            "roa": _safe_float(info.get("returnOnAssets")),
            "free_cashflow": _safe_float(info.get("freeCashflow")),
            "market_cap": _safe_float(info.get("marketCap")),
            "dividend_yield": _safe_float(info.get("dividendYield")),
            "book_value": _safe_float(info.get("bookValue")),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "company_name": info.get("longName") or info.get("shortName") or ticker,
            "fifty_two_week_high": _safe_float(info.get("fiftyTwoWeekHigh")),
            "fifty_two_week_low": _safe_float(info.get("fiftyTwoWeekLow")),
            "beta": _safe_float(info.get("beta")),
        }

        # Check if we got any meaningful data
        numeric_fields = [v for k, v in fundamentals.items()
                          if k not in ("sector", "industry", "company_name") and v is not None]
        if not numeric_fields:
            log.warning(f"No numeric fundamental data for {ticker}")

        return fundamentals
    except concurrent.futures.TimeoutError:
        log.warning(f"Fundamentals fetch timed out for {ticker} after {timeout}s")
        return None
    except Exception as e:
        log.error(f"Failed to fetch fundamentals for {ticker}: {e}")
        return None


def _calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """
    Calculate Relative Strength Index using Wilder's smoothing method.
    Handles division by zero when avg_loss is 0 (RSI = 100).
    """
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    # Use Wilder's smoothing (EMA with alpha=1/period) instead of SMA
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    # Handle division by zero: when avg_loss is 0, RSI = 100
    rs = pd.Series(np.where(avg_loss == 0, 0, avg_gain / avg_loss), index=prices.index)
    rsi = pd.Series(np.where(avg_loss == 0, 100.0, 100 - (100 / (1 + rs))), index=prices.index)
    return rsi


def _calculate_macd(prices: pd.Series) -> dict:
    """Calculate MACD, signal line, and histogram."""
    clean_prices = prices.dropna()
    if len(clean_prices) < 26:
        return {"macd_line": pd.Series(dtype=float), "signal_line": pd.Series(dtype=float), "histogram": pd.Series(dtype=float)}
    ema12 = clean_prices.ewm(span=12, adjust=False).mean()
    ema26 = clean_prices.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    histogram = macd_line - signal_line
    return {
        "macd_line": macd_line,
        "signal_line": signal_line,
        "histogram": histogram,
    }


def _calculate_bollinger_bands(prices: pd.Series, period: int = 20) -> dict:
    """Calculate Bollinger Bands (20-day, 2 std dev)."""
    clean_prices = prices.dropna()
    if len(clean_prices) < period:
        return {"upper": pd.Series(dtype=float), "middle": pd.Series(dtype=float), "lower": pd.Series(dtype=float)}
    sma = clean_prices.rolling(window=period).mean()
    std = clean_prices.rolling(window=period).std()
    return {
        "upper": sma + (std * 2),
        "middle": sma,
        "lower": sma - (std * 2),
    }


def _calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Calculate Average True Range using Wilder's smoothing (EMA)."""
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    # Use Wilder's smoothing (EMA with alpha=1/period) for proper ATR
    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr


def _safe_series_last(series: pd.Series) -> float | None:
    """Safely get the last non-NaN value of a series as float."""
    if series is None or series.empty:
        return None
    val = series.iloc[-1]
    if pd.isna(val) or np.isinf(val):
        return None
    return round(float(val), 4)


def fetch_technical_indicators(ticker: str) -> dict | None:
    """Calculate technical indicators from price history."""
    try:
        log.info(f"Calculating technical indicators for {ticker}")
        hist = fetch_price_history(ticker, period="1y")
        if hist is None or len(hist) < 50:
            log.warning(f"Insufficient data for technical indicators: {ticker}")
            return None

        close = hist["Close"]
        high = hist["High"]
        low = hist["Low"]
        volume = hist["Volume"]
        num_days = len(hist)

        # Moving averages (SMA)
        ma20 = close.rolling(window=20).mean()
        ma50 = close.rolling(window=50).mean()
        ma100 = close.rolling(window=100).mean() if num_days >= 100 else pd.Series(dtype=float)
        ma200 = close.rolling(window=200).mean() if num_days >= 200 else pd.Series(dtype=float)

        # Exponential Moving Averages (for trend filter)
        ema50 = close.ewm(span=50, adjust=False).mean()
        ema200 = close.ewm(span=200, adjust=False).mean() if num_days >= 200 else pd.Series(dtype=float)

        # RSI (with division-by-zero protection)
        rsi = _calculate_rsi(close)

        # MACD (with NaN protection)
        macd = _calculate_macd(close)

        # Bollinger Bands (with NaN protection)
        bb = _calculate_bollinger_bands(close)

        # ATR (with Wilder's smoothing)
        atr = _calculate_atr(high, low, close)

        # Volume analysis
        avg_volume_20 = volume.rolling(window=20).mean()

        current_price = float(close.iloc[-1])
        ma50_val = _safe_series_last(ma50)
        ma200_val = _safe_series_last(ma200)
        ema50_val = _safe_series_last(ema50)
        ema200_val = _safe_series_last(ema200)
        avg_vol_val = _safe_series_last(avg_volume_20)

        # Price vs MA — return "N/A" when MA is unavailable instead of false comparison
        if ma50_val is not None:
            price_vs_ma50 = "above" if current_price > ma50_val else "below"
        else:
            price_vs_ma50 = "N/A"

        if ma200_val is not None:
            price_vs_ma200 = "above" if current_price > ma200_val else "below"
        else:
            price_vs_ma200 = "N/A"

        # Price vs EMA200 (for trend filter)
        if ema200_val is not None:
            price_vs_ema200 = "above" if current_price > ema200_val else "below"
        else:
            price_vs_ema200 = "N/A"

        # MA crossover — only report when both MAs are available
        if ma50_val is not None and ma200_val is not None:
            ma_crossover = "golden_cross" if ma50_val > ma200_val else "death_cross"
        else:
            ma_crossover = "N/A"

        # Volume ratio — protect against zero/NaN
        if avg_vol_val is not None and avg_vol_val > 0:
            volume_ratio = round(float(volume.iloc[-1]) / avg_vol_val, 2)
        else:
            volume_ratio = None

        # Price changes with correct indexing
        # 5-day change: compare today to 5 trading days ago
        price_change_5d = None
        if len(close) > 5:
            prev_5d = _safe_float(close.iloc[-6])
            if prev_5d and prev_5d > 0:
                price_change_5d = round(((current_price / prev_5d) - 1) * 100, 2)

        price_change_20d = None
        if len(close) > 20:
            prev_20d = _safe_float(close.iloc[-21])
            if prev_20d and prev_20d > 0:
                price_change_20d = round(((current_price / prev_20d) - 1) * 100, 2)

        # 52-week high/low — label correctly based on actual data available
        high_max = float(high.max())
        low_min = float(low.min())
        data_days = num_days

        # --- Weekly timeframe (resample daily to weekly) ---
        weekly_trend = "N/A"
        weekly_rsi = None
        weekly_macd_bullish = None
        try:
            if num_days >= 60:
                weekly_close = close.resample("W").last().dropna()
                if len(weekly_close) >= 14:
                    w_rsi = _calculate_rsi(weekly_close)
                    weekly_rsi = _safe_series_last(w_rsi)
                if len(weekly_close) >= 26:
                    w_ema20 = weekly_close.ewm(span=20, adjust=False).mean()
                    w_ema20_val = _safe_series_last(w_ema20)
                    w_price = float(weekly_close.iloc[-1])
                    if w_ema20_val is not None:
                        weekly_trend = "BULLISH" if w_price > w_ema20_val else "BEARISH"
                    w_macd = _calculate_macd(weekly_close)
                    w_hist = _safe_series_last(w_macd["histogram"])
                    weekly_macd_bullish = w_hist is not None and w_hist > 0
        except Exception:
            pass

        result = {
            "current_price": round(current_price, 2),
            "ma20": _safe_series_last(ma20),
            "ma50": ma50_val,
            "ma100": _safe_series_last(ma100),
            "ma200": ma200_val,
            "ema50": ema50_val,
            "ema200": ema200_val,
            "rsi": _safe_series_last(rsi),
            "macd_line": _safe_series_last(macd["macd_line"]),
            "macd_signal": _safe_series_last(macd["signal_line"]),
            "macd_histogram": _safe_series_last(macd["histogram"]),
            "bb_upper": _safe_series_last(bb["upper"]),
            "bb_middle": _safe_series_last(bb["middle"]),
            "bb_lower": _safe_series_last(bb["lower"]),
            "atr": _safe_series_last(atr),
            "current_volume": int(volume.iloc[-1]) if not pd.isna(volume.iloc[-1]) else 0,
            "avg_volume_20": int(avg_vol_val) if avg_vol_val is not None else None,
            "volume_ratio": volume_ratio,
            "price_vs_ma50": price_vs_ma50,
            "price_vs_ma200": price_vs_ma200,
            "price_vs_ema200": price_vs_ema200,
            "ma50_vs_ma200": ma_crossover,
            "price_change_5d": price_change_5d,
            "price_change_20d": price_change_20d,
            # Label as period high/low, not 52-week if data is less than 252 trading days
            "high_period": round(high_max, 2),
            "low_period": round(low_min, 2),
            "period_days": data_days,
            "pct_from_period_high": round(((current_price / high_max) - 1) * 100, 2) if high_max > 0 else None,
            # Weekly timeframe
            "weekly_trend": weekly_trend,
            "weekly_rsi": weekly_rsi,
            "weekly_macd_bullish": weekly_macd_bullish,
        }
        return result
    except Exception as e:
        log.error(f"Failed to calculate technical indicators for {ticker}: {e}")
        return None


def fetch_all_data(ticker: str) -> dict:
    """Fetch all data for a ticker: live price, fundamentals, and technicals."""
    log.info(f"Fetching all data for {ticker}")
    data = {
        "ticker": ticker,
        "live_price": fetch_live_price(ticker),
        "fundamentals": fetch_fundamentals(ticker),
        "technicals": fetch_technical_indicators(ticker),
    }
    # Extract company name for news fetching — prefer yfinance name
    if data["fundamentals"] and data["fundamentals"].get("company_name"):
        data["company_name"] = data["fundamentals"]["company_name"]
    else:
        data["company_name"] = ticker.replace(".NS", "").replace(".BO", "")
    return data
