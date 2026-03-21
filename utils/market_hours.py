"""
Indian market hours utility.
NSE/BSE trading hours: 9:15 AM to 3:30 PM IST, Monday to Friday.
"""
from datetime import datetime, timezone, timedelta
from config import MARKET_OPEN_HOUR, MARKET_OPEN_MINUTE, MARKET_CLOSE_HOUR, MARKET_CLOSE_MINUTE

IST = timezone(timedelta(hours=5, minutes=30))

# NSE holidays 2026 — weekday-only (weekends already non-trading)
# Source: nseindia.com. holidays.json has full list including weekends.
NSE_HOLIDAYS = {
    "2026-01-26",  # Republic Day (Monday)
    "2026-03-10",  # Maha Shivaratri (Tuesday)
    "2026-03-17",  # Holi (Tuesday)
    "2026-03-31",  # Id-ul-Fitr (Tuesday)
    "2026-04-02",  # Ram Navami (Thursday)
    "2026-04-03",  # Mahavir Jayanti (Friday)
    "2026-04-14",  # Dr. Ambedkar Jayanti (Tuesday)
    "2026-05-01",  # Maharashtra Day / May Day (Friday)
    "2026-07-07",  # Muharram (Tuesday)
    "2026-09-04",  # Ganesh Chaturthi (Friday)
    "2026-10-02",  # Mahatma Gandhi Jayanti (Friday)
    "2026-10-20",  # Dussehra (Tuesday)
    "2026-11-09",  # Diwali Laxmi Pujan (Monday)
    "2026-11-10",  # Diwali Balipratipada (Tuesday)
    "2026-11-30",  # Guru Nanak Jayanti (Monday)
    "2026-12-25",  # Christmas (Friday)
}


def now_ist() -> datetime:
    """Return current datetime in IST."""
    return datetime.now(IST)


def is_market_open() -> bool:
    """Check if Indian stock market is currently open."""
    now = now_ist()

    # Weekend check (Monday=0, Sunday=6)
    if now.weekday() >= 5:
        return False

    # Holiday check
    if now.strftime("%Y-%m-%d") in NSE_HOLIDAYS:
        return False

    # Time check
    market_open = now.replace(hour=MARKET_OPEN_HOUR, minute=MARKET_OPEN_MINUTE, second=0, microsecond=0)
    market_close = now.replace(hour=MARKET_CLOSE_HOUR, minute=MARKET_CLOSE_MINUTE, second=0, microsecond=0)

    return market_open <= now <= market_close


def is_trading_day() -> bool:
    """Check if today is a trading day (weekday and not a holiday)."""
    now = now_ist()
    if now.weekday() >= 5:
        return False
    return now.strftime("%Y-%m-%d") not in NSE_HOLIDAYS


def market_status() -> str:
    """Return human-readable market status."""
    now = now_ist()

    if now.weekday() >= 5:
        return "CLOSED (Weekend)"
    if now.strftime("%Y-%m-%d") in NSE_HOLIDAYS:
        return "CLOSED (Holiday)"

    market_open = now.replace(hour=MARKET_OPEN_HOUR, minute=MARKET_OPEN_MINUTE, second=0, microsecond=0)
    market_close = now.replace(hour=MARKET_CLOSE_HOUR, minute=MARKET_CLOSE_MINUTE, second=0, microsecond=0)

    if now < market_open:
        diff = market_open - now
        mins = int(diff.total_seconds() / 60)
        return f"PRE-MARKET (opens in {mins} min)"
    elif now > market_close:
        return "CLOSED (After hours)"
    else:
        diff = market_close - now
        mins = int(diff.total_seconds() / 60)
        return f"OPEN ({mins} min remaining)"
