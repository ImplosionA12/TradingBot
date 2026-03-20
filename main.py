"""
Multi-Agent AI Trading Bot for Indian Stock Markets (NSE/BSE)

Entry point - starts the Telegram bot interface.

Architecture:
- 5 AI agents (Technical, Fundamental, Sentiment, Risk, Verifier) powered by Claude
- Orchestrator coordinates all agents in sequence
- Paper trading simulator tracks performance
- SQLite database stores analyses and trades
- Telegram bot provides the user interface
"""
import os
import sys
import signal
from utils.logger import get_logger

log = get_logger(__name__)


def setup():
    """Ensure required directories exist."""
    os.makedirs("logs", exist_ok=True)


def validate_config():
    """Validate all required configuration values at startup."""
    from config import (
        CLAUDE_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_API_ID,
        TELEGRAM_API_HASH, ALLOWED_USER_ID, NEWS_API_KEY, FRED_API_KEY,
    )

    errors = []

    if CLAUDE_API_KEY == "YOUR_CLAUDE_API_KEY_HERE" or not CLAUDE_API_KEY:
        errors.append("CLAUDE_API_KEY not set in config.py")
    if TELEGRAM_BOT_TOKEN == "YOUR_BOT_TOKEN" or not TELEGRAM_BOT_TOKEN:
        errors.append("TELEGRAM_BOT_TOKEN not set in config.py")
    if TELEGRAM_API_ID == "YOUR_TELEGRAM_API_ID" or not TELEGRAM_API_ID:
        errors.append("TELEGRAM_API_ID not set in config.py")
    if TELEGRAM_API_HASH == "YOUR_TELEGRAM_API_HASH" or not TELEGRAM_API_HASH:
        errors.append("TELEGRAM_API_HASH not set in config.py")
    if ALLOWED_USER_ID == 123456789:
        log.warning("ALLOWED_USER_ID is still the default placeholder (123456789). Update it to your Telegram user ID.")

    # These are optional but warn if not set
    if NEWS_API_KEY == "YOUR_NEWS_API_KEY" or not NEWS_API_KEY:
        log.warning("NEWS_API_KEY not set — news sentiment analysis will be unavailable")
    if FRED_API_KEY == "YOUR_FRED_API_KEY" or not FRED_API_KEY:
        log.warning("FRED_API_KEY not set — macro data will use hardcoded fallbacks")

    if errors:
        for err in errors:
            log.error(err)
        log.error("Fix the above config errors before starting the bot.")
        sys.exit(1)

    log.info("Configuration validated successfully")


def _shutdown_handler(signum, frame):
    """Handle graceful shutdown on SIGINT/SIGTERM."""
    sig_name = signal.Signals(signum).name
    log.info(f"Received {sig_name} — shutting down gracefully...")

    # Disconnect Angel One session
    try:
        from trading.angel_one import disconnect as angel_disconnect
        angel_disconnect()
    except Exception as e:
        log.warning(f"Could not disconnect Angel One: {e}")

    # Save daily performance snapshot before exit
    try:
        from trading.paper_trade import get_portfolio_summary
        from memory.db import save_daily_performance, get_performance_summary

        portfolio = get_portfolio_summary()
        perf = get_performance_summary()
        starting = portfolio.get("starting_capital", 0)
        ending = portfolio.get("total_equity", starting)
        save_daily_performance(
            starting_capital=starting,
            ending_capital=ending,
            trades_opened=0,
            trades_closed=perf.get("total_trades", 0),
            win_count=perf.get("wins", 0),
            loss_count=perf.get("losses", 0),
        )
        log.info("Daily performance snapshot saved on shutdown")
    except Exception as e:
        log.warning(f"Could not save daily performance on shutdown: {e}")

    sys.exit(0)


def main():
    """Start the trading bot."""
    setup()
    log.info("=" * 50)
    log.info("Multi-Agent AI Trading Bot Starting")
    log.info("=" * 50)

    validate_config()

    # Connect Angel One at startup (once, session reused everywhere)
    from config import ANGEL_ONE_ENABLED
    if ANGEL_ONE_ENABLED:
        from trading.angel_one import connect as angel_connect
        session = angel_connect()
        if session:
            log.info("Angel One connected — using as primary price source")
        else:
            log.warning("Angel One unavailable — falling back to yfinance for prices")
    else:
        log.info("Angel One disabled — using yfinance only")

    # Register graceful shutdown handlers
    signal.signal(signal.SIGINT, _shutdown_handler)
    signal.signal(signal.SIGTERM, _shutdown_handler)

    log.info("Starting Telegram bot with scheduler...")
    from bot.telegram_bot import start_bot
    start_bot()


if __name__ == "__main__":
    main()
