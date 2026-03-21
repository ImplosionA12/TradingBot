"""
Configuration for the Multi-Agent AI Trading Bot.
Loads secrets from .env file, falls back to environment variables.
Copy .env.example to .env and fill in your keys.
"""
import os
from dotenv import load_dotenv

load_dotenv()


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


def _env_int(key: str, default: int = 0) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default


def _env_float(key: str, default: float = 0.0) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


def _env_bool(key: str, default: bool = True) -> bool:
    val = os.getenv(key, str(default)).lower()
    return val in ("true", "1", "yes")


# --- Claude AI ---
CLAUDE_API_KEY = _env("CLAUDE_API_KEY", "YOUR_CLAUDE_API_KEY_HERE")
CLAUDE_MODEL = _env("CLAUDE_MODEL", "claude-sonnet-4-20250514")
CLAUDE_MAX_TOKENS = _env_int("CLAUDE_MAX_TOKENS", 1500)
EXPLAINER_MAX_TOKENS = _env_int("EXPLAINER_MAX_TOKENS", 600)

# --- Engine Scoring Weights ---
ENGINE_WEIGHT_TECHNICAL = _env_float("ENGINE_WEIGHT_TECHNICAL", 0.5)
ENGINE_WEIGHT_FUNDAMENTAL = _env_float("ENGINE_WEIGHT_FUNDAMENTAL", 0.3)
ENGINE_WEIGHT_SENTIMENT = _env_float("ENGINE_WEIGHT_SENTIMENT", 0.2)

# --- Telegram ---
TELEGRAM_API_ID = _env("TELEGRAM_API_ID", "YOUR_TELEGRAM_API_ID")
TELEGRAM_API_HASH = _env("TELEGRAM_API_HASH", "YOUR_TELEGRAM_API_HASH")
TELEGRAM_BOT_TOKEN = _env("TELEGRAM_BOT_TOKEN", "YOUR_BOT_TOKEN")
ALLOWED_USER_ID = _env_int("ALLOWED_USER_ID", 123456789)
USER_DISPLAY_NAME = _env("USER_DISPLAY_NAME", "Trader")

# --- Angel One (SmartAPI) ---
ANGEL_ONE_ENABLED = _env_bool("ANGEL_ONE_ENABLED", True)
ANGEL_ONE_API_KEY = _env("ANGEL_ONE_API_KEY", "YOUR_ANGEL_ONE_API_KEY")
ANGEL_ONE_CLIENT_ID = _env("ANGEL_ONE_CLIENT_ID", "YOUR_CLIENT_ID")
ANGEL_ONE_PASSWORD = _env("ANGEL_ONE_PASSWORD", "YOUR_PASSWORD")
ANGEL_ONE_TOTP_SECRET = _env("ANGEL_ONE_TOTP_SECRET", "YOUR_TOTP_SECRET")

# --- News API ---
NEWS_API_KEY = _env("NEWS_API_KEY", "YOUR_NEWS_API_KEY")

# --- FRED API ---
FRED_API_KEY = _env("FRED_API_KEY", "YOUR_FRED_API_KEY")

# --- Risk Management ---
MAX_LOSS_PER_TRADE = _env_float("MAX_LOSS_PER_TRADE", 0.03)
MAX_DAILY_LOSS = _env_float("MAX_DAILY_LOSS", 0.06)
MAX_POSITION_SIZE = _env_float("MAX_POSITION_SIZE", 0.10)
DEFAULT_CAPITAL = _env_float("DEFAULT_CAPITAL", 100000)

# --- Slippage & Brokerage ---
SLIPPAGE_PCT = _env_float("SLIPPAGE_PCT", 0.001)          # 0.1% slippage per side
BROKERAGE_PCT = _env_float("BROKERAGE_PCT", 0.0003)       # 0.03% brokerage per side
STT_PCT = _env_float("STT_PCT", 0.001)                    # 0.1% STT on sell side (delivery)
OTHER_CHARGES_PCT = _env_float("OTHER_CHARGES_PCT", 0.0002) # Exchange + SEBI + stamp duty

# --- ATR Stop Loss ---
ATR_STOP_MULTIPLIER = _env_float("ATR_STOP_MULTIPLIER", 1.5)
ATR_STOP_MIN_PCT = _env_float("ATR_STOP_MIN_PCT", 0.015)
ATR_STOP_MAX_PCT = _env_float("ATR_STOP_MAX_PCT", 0.05)

# --- Market Regime Thresholds ---
VIX_HIGH_THRESHOLD = _env_float("VIX_HIGH_THRESHOLD", 25.0)
VIX_ELEVATED_THRESHOLD = _env_float("VIX_ELEVATED_THRESHOLD", 20.0)
FII_BEARISH_THRESHOLD = _env_float("FII_BEARISH_THRESHOLD", -5000.0)
VOLUME_BREAKOUT_THRESHOLD = _env_float("VOLUME_BREAKOUT_THRESHOLD", 1.5)

# --- Trading Behavior ---
AUTO_EXECUTE_TRADES = _env_bool("AUTO_EXECUTE_TRADES", True)
AUTO_CLOSE_POSITIONS = _env_bool("AUTO_CLOSE_POSITIONS", True)
PAPER_TRADING_MODE = _env_bool("PAPER_TRADING_MODE", True)

# --- Scheduled Briefings ---
MORNING_BRIEFING_ENABLED = _env_bool("MORNING_BRIEFING_ENABLED", True)
CLOSING_BRIEFING_ENABLED = _env_bool("CLOSING_BRIEFING_ENABLED", True)
MORNING_BRIEFING_HOUR = _env_int("MORNING_BRIEFING_HOUR", 9)
MORNING_BRIEFING_MINUTE = _env_int("MORNING_BRIEFING_MINUTE", 0)
CLOSING_BRIEFING_HOUR = _env_int("CLOSING_BRIEFING_HOUR", 15)
CLOSING_BRIEFING_MINUTE = _env_int("CLOSING_BRIEFING_MINUTE", 15)
MAX_STOCKS_TO_ANALYZE = _env_int("MAX_STOCKS_TO_ANALYZE", 5)
ENTRY_VALID_MINUTES = _env_int("ENTRY_VALID_MINUTES", 30)
EVENING_ANALYSIS_ENABLED = _env_bool("EVENING_ANALYSIS_ENABLED", True)
EVENING_ANALYSIS_HOUR = _env_int("EVENING_ANALYSIS_HOUR", 20)
EVENING_ANALYSIS_MINUTE = _env_int("EVENING_ANALYSIS_MINUTE", 0)
EVENING_TOP_PICKS = _env_int("EVENING_TOP_PICKS", 5)

# --- Scoring Weights ---
SCORING_WEIGHT_NEWS = _env_float("SCORING_WEIGHT_NEWS", 0.4)
SCORING_WEIGHT_VOLUME = _env_float("SCORING_WEIGHT_VOLUME", 0.3)
SCORING_WEIGHT_MOMENTUM = _env_float("SCORING_WEIGHT_MOMENTUM", 0.3)

# --- Market Hours (IST) ---
MARKET_OPEN_HOUR = 9
MARKET_OPEN_MINUTE = 15
MARKET_CLOSE_HOUR = 15
MARKET_CLOSE_MINUTE = 30

# --- Database ---
DB_PATH = _env("DB_PATH", "trading_bot.db")

# --- Position Monitor ---
POSITION_MONITOR_INTERVAL = _env_int("POSITION_MONITOR_INTERVAL", 30)

# --- Rate Limiting ---
ANALYSIS_COOLDOWN_SECONDS = _env_int("ANALYSIS_COOLDOWN_SECONDS", 60)
ANALYSIS_CACHE_TTL_SECONDS = _env_int("ANALYSIS_CACHE_TTL_SECONDS", 900)
MAX_ANALYSES_PER_5MIN = _env_int("MAX_ANALYSES_PER_5MIN", 10)

# --- Nifty 50 Stocks (review quarterly at nseindia.com) ---
NIFTY50_STOCKS = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS",
    "AXISBANK.NS", "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS",
    "BEL.NS", "BPCL.NS", "BHARTIARTL.NS", "BRITANNIA.NS",
    "CIPLA.NS", "COALINDIA.NS", "DIVISLAB.NS", "DRREDDY.NS",
    "EICHERMOT.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS",
    "HDFCLIFE.NS", "HEROMOTOCO.NS", "HINDALCO.NS", "HINDUNILVR.NS",
    "ICICIBANK.NS", "ITC.NS", "INDUSINDBK.NS", "INFY.NS",
    "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS", "M&M.NS",
    "MARUTI.NS", "NTPC.NS", "NESTLEIND.NS", "ONGC.NS",
    "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS",
    "SUNPHARMA.NS", "TCS.NS", "TATACONSUM.NS", "TATAMOTORS.NS",
    "TATASTEEL.NS", "TECHM.NS", "TITAN.NS", "ULTRACEMCO.NS",
    "WIPRO.NS", "SHRIRAMFIN.NS",
]
