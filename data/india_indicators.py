"""
India-specific market indicators.
Fetches FII/DII data, India VIX, and market breadth.

Data sources (in priority order):
1. NSE Archives — F&O participant-wise volume CSV (reliable, no bot protection)
2. NSDL — FPI daily equity investment report (when published)
3. yfinance — India VIX fallback
"""
import csv
import io
import re
import time
from datetime import datetime, timezone, timedelta

import requests
from utils.logger import get_logger

log = get_logger(__name__)

# Cache to avoid hitting sources too frequently
import threading
_cache = {}
_cache_ttl = 300  # 5 minutes
_cache_lock = threading.Lock()

IST = timezone(timedelta(hours=5, minutes=30))


def _get_cached(key: str):
    """Return cached value if still valid (thread-safe)."""
    with _cache_lock:
        if key in _cache:
            data, ts = _cache[key]
            if time.time() - ts < _cache_ttl:
                return data
    return None


def _set_cache(key: str, data):
    """Store data in cache (thread-safe)."""
    with _cache_lock:
        _cache[key] = (data, time.time())


def _get_scraper():
    """Create a cloudscraper session for NSE archive access."""
    try:
        import cloudscraper
        return cloudscraper.create_scraper(
            browser={'browser': 'chrome', 'platform': 'windows', 'desktop': True})
    except ImportError:
        log.warning("cloudscraper not installed, using plain requests")
        session = requests.Session()
        session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        })
        return session


def _is_holiday(d: datetime) -> bool:
    """Check if a date is a known NSE holiday."""
    from utils.market_hours import NSE_HOLIDAYS
    return d.strftime("%Y-%m-%d") in NSE_HOLIDAYS


def _get_last_trading_day() -> datetime:
    """Get the most recent trading day (skips weekends and holidays)."""
    now = datetime.now(IST)
    # If before 6 PM, use previous trading day (data isn't published yet)
    if now.hour < 18:
        now -= timedelta(days=1)
    # Skip weekends and holidays
    while now.weekday() >= 5 or _is_holiday(now):
        now -= timedelta(days=1)
    return now


def _get_trading_date_str() -> str:
    """Get the most recent trading date in DDMMYYYY format for NSE archive URLs."""
    return _get_last_trading_day().strftime("%d%m%Y")


def _get_trading_date_display() -> str:
    """Get the trading date in DD-Mon-YYYY format for XLS URLs."""
    return _get_last_trading_day().strftime("%d-%b-%Y")


def _fetch_fii_dii_nse_fo() -> dict | None:
    """
    Fetch FII/DII data from NSE F&O participant-wise volume CSV.
    This is the most reliable source — no bot protection on archive files.
    Returns net long/short positions for FII and DII.
    """
    date_str = _get_trading_date_str()
    url = f"https://nsearchives.nseindia.com/content/nsccl/fao_participant_vol_{date_str}.csv"

    try:
        log.info(f"[FII/DII] Fetching NSE F&O participant data: {url}")
        scraper = _get_scraper()
        resp = scraper.get(url, timeout=15)

        if resp.status_code != 200:
            log.warning(f"[FII/DII] NSE F&O participant data returned {resp.status_code}")
            return None

        # Parse CSV
        reader = csv.reader(io.StringIO(resp.text))
        rows = list(reader)

        # Find header row and data rows
        fii_data = None
        dii_data = None

        for row in rows:
            if not row or len(row) < 14:
                continue
            client_type = row[0].strip()
            if client_type == "FII":
                fii_data = row
            elif client_type == "DII":
                dii_data = row

        if not fii_data:
            log.warning("[FII/DII] No FII row found in participant data")
            return None

        def _safe_int(val):
            try:
                return int(val.strip().replace(",", ""))
            except (ValueError, AttributeError):
                return 0

        # FII positions: Index Futures Long/Short, Stock Futures Long/Short
        fii_idx_long = _safe_int(fii_data[1])
        fii_idx_short = _safe_int(fii_data[2])
        fii_stk_long = _safe_int(fii_data[3])
        fii_stk_short = _safe_int(fii_data[4])
        fii_total_long = _safe_int(fii_data[13])
        fii_total_short = _safe_int(fii_data[14]) if len(fii_data) > 14 else 0

        fii_fut_net = (fii_idx_long + fii_stk_long) - (fii_idx_short + fii_stk_short)

        # DII positions
        dii_total_long = 0
        dii_total_short = 0
        if dii_data:
            dii_total_long = _safe_int(dii_data[13])
            dii_total_short = _safe_int(dii_data[14]) if len(dii_data) > 14 else 0

        # Determine FII stance
        if fii_fut_net > 10000:
            fii_stance = "BULLISH (net long futures)"
        elif fii_fut_net < -10000:
            fii_stance = "BEARISH (net short futures)"
        else:
            fii_stance = "NEUTRAL"

        result = {
            "fii_index_futures_long": fii_idx_long,
            "fii_index_futures_short": fii_idx_short,
            "fii_stock_futures_long": fii_stk_long,
            "fii_stock_futures_short": fii_stk_short,
            "fii_futures_net_contracts": fii_fut_net,
            "fii_total_long": fii_total_long,
            "fii_total_short": fii_total_short,
            "fii_net_value": f"Net {'Long' if fii_fut_net > 0 else 'Short'} {abs(fii_fut_net):,} contracts",
            "fii_stance": fii_stance,
            "dii_total_long": dii_total_long,
            "dii_total_short": dii_total_short,
            "dii_net_value": f"Net {'Long' if dii_total_long > dii_total_short else 'Short'} {abs(dii_total_long - dii_total_short):,} contracts",
            "source": "NSE F&O Participant Data",
            "data_date": _get_trading_date_display(),
        }

        log.info(f"[FII/DII] FII stance: {fii_stance}, futures net: {fii_fut_net:,}")
        return result

    except Exception as e:
        log.warning(f"[FII/DII] NSE F&O participant data failed: {e}")
        return None


def _fetch_fii_dii_nse_stats() -> dict | None:
    """
    Fetch FII derivative stats from NSE's fii_stats XLS file.
    Provides buy/sell values in crores for FII derivative activity.
    """
    date_display = _get_trading_date_display()
    url = f"https://nsearchives.nseindia.com/content/fo/fii_stats_{date_display}.xls"

    try:
        log.info(f"[FII/DII] Fetching NSE FII stats: {url}")
        scraper = _get_scraper()
        resp = scraper.get(url, timeout=15)

        if resp.status_code != 200:
            log.warning(f"[FII/DII] NSE FII stats returned {resp.status_code}")
            return None

        # Parse XLS with xlrd
        try:
            import xlrd
        except ImportError:
            log.warning("[FII/DII] xlrd not installed, skipping FII stats")
            return None

        # Save to temp and read
        import tempfile, os
        tmp = tempfile.NamedTemporaryFile(suffix=".xls", delete=False)
        tmp.write(resp.content)
        tmp.close()

        try:
            wb = xlrd.open_workbook(tmp.name)
            ws = wb.sheet_by_index(0)

            # Sum buy and sell values across all categories
            total_buy_cr = 0.0
            total_sell_cr = 0.0

            for row in range(3, ws.nrows):  # Skip header rows
                vals = [ws.cell(row, col).value for col in range(ws.ncols)]
                category = str(vals[0]).strip() if vals[0] else ""
                if not category or category.startswith("Note") or category.startswith("Both"):
                    continue
                try:
                    buy_cr = float(vals[2]) if vals[2] else 0
                    sell_cr = float(vals[4]) if vals[4] else 0
                    total_buy_cr += buy_cr
                    total_sell_cr += sell_cr
                except (ValueError, IndexError):
                    continue

            net_cr = round(total_buy_cr - total_sell_cr, 2)

            return {
                "fii_derivative_buy_cr": round(total_buy_cr, 2),
                "fii_derivative_sell_cr": round(total_sell_cr, 2),
                "fii_derivative_net_cr": net_cr,
            }
        finally:
            os.remove(tmp.name)

    except Exception as e:
        log.warning(f"[FII/DII] NSE FII stats failed: {e}")
        return None


def fetch_fii_dii_data() -> dict:
    """
    Fetch FII/DII activity data from multiple sources.
    Returns a dict with FII/DII positions and sentiment — never None.
    """
    cached = _get_cached("fii_dii")
    if cached:
        return cached

    # Primary: NSE F&O participant data (most reliable)
    result = _fetch_fii_dii_nse_fo()

    if result:
        # Enrich with FII stats if available
        stats = _fetch_fii_dii_nse_stats()
        if stats:
            result.update(stats)

        _set_cache("fii_dii", result)
        return result

    # All sources failed — return informative placeholder
    log.warning("[FII/DII] All sources failed — returning placeholder")
    return {
        "fii_net_value": "Data unavailable (market closed or NSE archives delayed)",
        "dii_net_value": "Data unavailable",
        "fii_stance": "UNKNOWN",
        "source": "none",
    }


def fetch_india_vix() -> dict | None:
    """
    Fetch India VIX (volatility index).
    High VIX (>20) indicates fear/uncertainty, low VIX (<15) indicates complacency.
    """
    cached = _get_cached("india_vix")
    if cached:
        return cached

    # Primary: yfinance (reliable, no bot issues)
    try:
        log.info("[VIX] Fetching India VIX via yfinance")
        import yfinance as yf
        vix_ticker = yf.Ticker("^INDIAVIX")
        hist = vix_ticker.history(period="5d")
        if not hist.empty:
            last_close = hist["Close"].iloc[-1]
            prev_close = hist["Close"].iloc[-2] if len(hist) >= 2 else last_close
            pct_change = round(((last_close - prev_close) / prev_close) * 100, 2) if prev_close else 0
            result = {
                "india_vix": round(last_close, 2),
                "vix_change": pct_change,
                "vix_high": round(hist["High"].iloc[-1], 2) if "High" in hist.columns else None,
                "vix_low": round(hist["Low"].iloc[-1], 2) if "Low" in hist.columns else None,
                "interpretation": _interpret_vix(last_close),
                "source": "yfinance",
            }
            _set_cache("india_vix", result)
            log.info(f"[VIX] India VIX: {result['india_vix']} ({result['interpretation']})")
            return result
    except Exception as e:
        log.warning(f"[VIX] yfinance failed: {e}")

    return None


def _interpret_vix(vix_value) -> str:
    """Interpret VIX level for trading context."""
    if vix_value is None:
        return "N/A"
    try:
        vix = float(vix_value)
        if vix < 12:
            return "VERY LOW — complacency, potential for sudden spike"
        elif vix < 15:
            return "LOW — calm market, favorable for longs"
        elif vix < 20:
            return "MODERATE — normal market conditions"
        elif vix < 25:
            return "ELEVATED — increased uncertainty, reduce position sizes"
        elif vix < 35:
            return "HIGH — fear in market, contrarian buy opportunities possible"
        else:
            return "EXTREME — panic selling, wait for stabilization"
    except (ValueError, TypeError):
        return "N/A"


def fetch_market_breadth() -> dict | None:
    """
    Fetch market breadth data — advances vs declines.
    Uses NSE pre-open data which doesn't require cookies.
    """
    cached = _get_cached("breadth")
    if cached:
        return cached

    try:
        log.info("[Breadth] Fetching market breadth")
        scraper = _get_scraper()
        url = "https://www.nseindia.com/api/market-data-pre-open?key=NIFTY"
        response = scraper.get(url, timeout=15)

        if response.status_code != 200:
            log.warning(f"[Breadth] NSE pre-open returned {response.status_code}")
            return None

        data = response.json()
        advances = 0
        declines = 0
        unchanged = 0

        for stock in data.get("data", []):
            metadata = stock.get("metadata", {})
            change = metadata.get("pChange", 0)
            try:
                change = float(change)
                if change > 0:
                    advances += 1
                elif change < 0:
                    declines += 1
                else:
                    unchanged += 1
            except (ValueError, TypeError):
                unchanged += 1

        total = advances + declines + unchanged
        ad_ratio = round(advances / declines, 2) if declines > 0 else float("inf")

        result = {
            "advances": advances,
            "declines": declines,
            "unchanged": unchanged,
            "total": total,
            "advance_decline_ratio": ad_ratio,
            "breadth": "STRONG" if ad_ratio > 2 else "POSITIVE" if ad_ratio > 1.2 else "NEUTRAL" if ad_ratio > 0.8 else "NEGATIVE" if ad_ratio > 0.5 else "WEAK",
        }
        _set_cache("breadth", result)
        log.info(f"[Breadth] A/D ratio={ad_ratio}, {result['breadth']}")
        return result

    except Exception as e:
        log.warning(f"[Breadth] Failed: {e}")
        return None


def fetch_all_india_indicators() -> dict:
    """Fetch all India-specific indicators. Always returns a dict, never None."""
    indicators = {}

    fii_dii = fetch_fii_dii_data()
    indicators["fii_dii"] = fii_dii

    vix = fetch_india_vix()
    if vix:
        indicators["india_vix"] = vix
    else:
        indicators["india_vix"] = {"india_vix": "N/A", "vix_change": "", "interpretation": "Data unavailable"}

    breadth = fetch_market_breadth()
    if breadth:
        indicators["market_breadth"] = breadth

    return indicators
