"""
SQLite database module for storing analyses, trades, and performance.
Uses SQLAlchemy for ORM with proper session management.
"""
import os
import json
from datetime import datetime, date, timezone, timedelta
from contextlib import contextmanager
from sqlalchemy import create_engine, Column, Integer, Float, String, Text, DateTime, Date
from sqlalchemy.orm import declarative_base, sessionmaker
from config import DB_PATH
from utils.logger import get_logger

log = get_logger(__name__)

# IST timezone offset (UTC+5:30)
IST = timezone(timedelta(hours=5, minutes=30))

Base = declarative_base()


def _now_ist() -> datetime:
    """Return current datetime in IST as naive datetime (SQLite compatible)."""
    return datetime.now(IST).replace(tzinfo=None)


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ticker = Column(String(20), nullable=False, index=True)
    date = Column(DateTime, default=_now_ist)
    signal = Column(String(10))  # BUY, SELL, HOLD
    confidence = Column(Float)
    entry_price = Column(Float)
    stop_loss = Column(Float)
    target_price = Column(Float)
    agents_output = Column(Text)  # JSON string of all agent outputs
    summary = Column(Text)


class Trade(Base):
    __tablename__ = "trades"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ticker = Column(String(20), nullable=False, index=True)
    direction = Column(String(10))  # BUY or SELL
    entry_price = Column(Float, nullable=False)
    exit_price = Column(Float)
    stop_loss = Column(Float)
    target_price = Column(Float)
    quantity = Column(Integer)
    entry_date = Column(DateTime, default=_now_ist)
    exit_date = Column(DateTime)
    status = Column(String(10), default="OPEN")  # OPEN or CLOSED
    exit_reason = Column(String(50))  # target_hit, stop_loss, manual, trailing_sl
    pnl = Column(Float)
    pnl_percent = Column(Float)
    trailing_sl = Column(Float)  # Trailing stop loss — moves up as price rises
    highest_price = Column(Float)  # Highest price since entry (for trailing SL tracking)


class Performance(Base):
    __tablename__ = "performance"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(Date, default=date.today, index=True)
    starting_capital = Column(Float)
    ending_capital = Column(Float)
    daily_pnl = Column(Float)
    daily_pnl_percent = Column(Float)
    trades_opened = Column(Integer, default=0)
    trades_closed = Column(Integer, default=0)
    win_count = Column(Integer, default=0)
    loss_count = Column(Integer, default=0)


class Watchlist(Base):
    __tablename__ = "watchlist"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ticker = Column(String(20), nullable=False, unique=True, index=True)
    added_date = Column(DateTime, default=_now_ist)
    notes = Column(String(200))
    alert_above = Column(Float)   # Alert when price goes above
    alert_below = Column(Float)   # Alert when price drops below


# Use absolute path for database to avoid CWD-dependent behavior
_db_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), DB_PATH)
engine = create_engine(
    f"sqlite:///{_db_path}",
    echo=False,
    connect_args={"check_same_thread": False},
    pool_pre_ping=True,
)
Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)


@contextmanager
def get_session():
    """Return a managed database session that auto-closes and rolls back on error."""
    session = Session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# --- Analysis functions ---

def save_analysis(ticker: str, signal: str, confidence: float,
                  entry_price: float = None, stop_loss: float = None,
                  target_price: float = None, full_output: dict = None,
                  summary: str = None) -> int | None:
    """Save an analysis result to the database."""
    try:
        # Validate JSON before storing
        agents_json = None
        if full_output:
            try:
                agents_json = json.dumps(full_output, default=str)
            except (TypeError, ValueError) as e:
                log.warning(f"Could not serialize agents output: {e}")
                agents_json = json.dumps({"error": "serialization_failed"})

        with get_session() as session:
            analysis = Analysis(
                ticker=ticker,
                signal=signal,
                confidence=confidence,
                entry_price=entry_price,
                stop_loss=stop_loss,
                target_price=target_price,
                agents_output=agents_json,
                summary=summary,
            )
            session.add(analysis)
            session.flush()  # Get the ID before commit
            analysis_id = analysis.id
            log.info(f"Saved analysis #{analysis_id} for {ticker}: {signal}")
            return analysis_id
    except Exception as e:
        log.error(f"Failed to save analysis for {ticker}: {e}")
        return None


def get_past_analyses(ticker: str, limit: int = 5) -> list[dict]:
    """Get past analyses for a ticker, most recent first."""
    try:
        with get_session() as session:
            rows = (
                session.query(Analysis)
                .filter(Analysis.ticker == ticker)
                .order_by(Analysis.date.desc())
                .limit(limit)
                .all()
            )
            results = []
            for row in rows:
                results.append({
                    "id": row.id,
                    "date": row.date.isoformat() if row.date else None,
                    "signal": row.signal,
                    "confidence": row.confidence,
                    "entry_price": row.entry_price,
                    "stop_loss": row.stop_loss,
                    "target_price": row.target_price,
                    "summary": row.summary,
                })
            return results
    except Exception as e:
        log.error(f"Failed to fetch past analyses for {ticker}: {e}")
        return []


# --- Trade functions ---

def save_trade(ticker: str, direction: str, entry_price: float,
               stop_loss: float, target_price: float, quantity: int) -> int | None:
    """Open a new paper trade."""
    try:
        if quantity <= 0:
            log.warning(f"Invalid quantity {quantity} for {ticker}, skipping trade save")
            return None
        if entry_price <= 0:
            log.warning(f"Invalid entry price {entry_price} for {ticker}, skipping trade save")
            return None

        with get_session() as session:
            trade = Trade(
                ticker=ticker,
                direction=direction,
                entry_price=entry_price,
                stop_loss=stop_loss,
                trailing_sl=stop_loss,
                highest_price=entry_price,
                target_price=target_price,
                quantity=quantity,
                status="OPEN",
            )
            session.add(trade)
            session.flush()
            trade_id = trade.id
            log.info(f"Opened trade #{trade_id}: {direction} {quantity}x {ticker} @ {entry_price}")
            return trade_id
    except Exception as e:
        log.error(f"Failed to save trade for {ticker}: {e}")
        return None


def update_trade(trade_id: int, exit_price: float, reason: str) -> bool:
    """Close an open trade with exit price and reason."""
    try:
        if exit_price <= 0:
            log.warning(f"Invalid exit price {exit_price} for trade #{trade_id}")
            return False

        with get_session() as session:
            trade = session.query(Trade).filter(Trade.id == trade_id).first()
            if not trade:
                log.warning(f"Trade #{trade_id} not found")
                return False
            if trade.status == "CLOSED":
                log.warning(f"Trade #{trade_id} already closed")
                return False

            trade.exit_price = exit_price
            trade.exit_date = _now_ist()
            trade.status = "CLOSED"
            trade.exit_reason = reason

            # Calculate PnL safely
            if trade.quantity and trade.quantity > 0 and trade.entry_price and trade.entry_price > 0:
                if trade.direction == "BUY":
                    trade.pnl = round((exit_price - trade.entry_price) * trade.quantity, 2)
                else:
                    trade.pnl = round((trade.entry_price - exit_price) * trade.quantity, 2)
                investment = trade.entry_price * trade.quantity
                trade.pnl_percent = round((trade.pnl / investment) * 100, 2)
            else:
                trade.pnl = 0.0
                trade.pnl_percent = 0.0

            log.info(f"Closed trade #{trade_id}: PnL = {trade.pnl:.2f} ({trade.pnl_percent:.2f}%)")
            return True
    except Exception as e:
        log.error(f"Failed to update trade #{trade_id}: {e}")
        return False


def update_trailing_sl(trade_id: int, current_price: float, trailing_pct: float = 0.03) -> float | None:
    """
    Update trailing stop loss for a trade. Moves SL up as price rises (for longs).
    Returns new trailing SL or None.
    """
    try:
        with get_session() as session:
            trade = session.query(Trade).filter(Trade.id == trade_id, Trade.status == "OPEN").first()
            if not trade or not current_price or current_price <= 0:
                return None

            if trade.direction == "BUY":
                # Track highest price
                if current_price > (trade.highest_price or trade.entry_price):
                    trade.highest_price = current_price
                    new_trailing = round(current_price * (1 - trailing_pct), 2)
                    # Only move SL up, never down
                    if new_trailing > (trade.trailing_sl or trade.stop_loss or 0):
                        trade.trailing_sl = new_trailing
                        log.info(f"Trade #{trade_id} trailing SL updated to {new_trailing}")
            else:  # SELL (short) — track lowest price (reuse highest_price column)
                best_price = trade.highest_price if trade.highest_price is not None else trade.entry_price
                if current_price < best_price:
                    trade.highest_price = current_price
                    new_trailing = round(current_price * (1 + trailing_pct), 2)
                    # Only move SL down, never up (for shorts)
                    current_sl = trade.trailing_sl or trade.stop_loss or float("inf")
                    if new_trailing < current_sl:
                        trade.trailing_sl = new_trailing
                        log.info(f"Trade #{trade_id} trailing SL updated to {new_trailing}")

            return trade.trailing_sl
    except Exception as e:
        log.error(f"Failed to update trailing SL for trade #{trade_id}: {e}")
        return None


def get_open_trades() -> list[dict]:
    """Get all open paper trades."""
    try:
        with get_session() as session:
            rows = session.query(Trade).filter(Trade.status == "OPEN").all()
            results = []
            for row in rows:
                results.append({
                    "id": row.id,
                    "ticker": row.ticker,
                    "direction": row.direction,
                    "entry_price": row.entry_price,
                    "stop_loss": row.stop_loss,
                    "target_price": row.target_price,
                    "quantity": row.quantity,
                    "entry_date": row.entry_date.isoformat() if row.entry_date else None,
                    "trailing_sl": row.trailing_sl,
                    "highest_price": row.highest_price,
                })
            return results
    except Exception as e:
        log.error(f"Failed to fetch open trades: {e}")
        return []


def get_closed_trades(limit: int = 50) -> list[dict]:
    """Get closed trades, most recent first."""
    try:
        with get_session() as session:
            rows = (
                session.query(Trade)
                .filter(Trade.status == "CLOSED")
                .order_by(Trade.exit_date.desc())
                .limit(limit)
                .all()
            )
            results = []
            for row in rows:
                results.append({
                    "id": row.id,
                    "ticker": row.ticker,
                    "direction": row.direction,
                    "entry_price": row.entry_price,
                    "exit_price": row.exit_price,
                    "stop_loss": row.stop_loss,
                    "target_price": row.target_price,
                    "quantity": row.quantity,
                    "entry_date": row.entry_date.isoformat() if row.entry_date else None,
                    "exit_date": row.exit_date.isoformat() if row.exit_date else None,
                    "exit_reason": row.exit_reason,
                    "pnl": row.pnl,
                    "pnl_percent": row.pnl_percent,
                })
            return results
    except Exception as e:
        log.error(f"Failed to fetch closed trades: {e}")
        return []


def get_performance_summary() -> dict:
    """Get overall performance statistics."""
    try:
        with get_session() as session:
            closed = session.query(Trade).filter(Trade.status == "CLOSED").all()
            open_trades = session.query(Trade).filter(Trade.status == "OPEN").all()

            total_trades = len(closed)
            if total_trades == 0:
                return {
                    "total_trades": 0,
                    "open_trades": len(open_trades),
                    "win_rate": 0.0,
                    "total_pnl": 0.0,
                    "avg_pnl_percent": 0.0,
                    "best_trade": None,
                    "worst_trade": None,
                    "wins": 0,
                    "losses": 0,
                }

            # Filter trades with valid PnL
            trades_with_pnl = [t for t in closed if t.pnl is not None]
            if not trades_with_pnl:
                return {
                    "total_trades": total_trades,
                    "open_trades": len(open_trades),
                    "win_rate": 0.0,
                    "total_pnl": 0.0,
                    "avg_pnl_percent": 0.0,
                    "best_trade": None,
                    "worst_trade": None,
                    "wins": 0,
                    "losses": 0,
                }

            wins = [t for t in trades_with_pnl if t.pnl > 0]
            losses = [t for t in trades_with_pnl if t.pnl <= 0]
            total_pnl = sum(t.pnl for t in trades_with_pnl)
            pnl_percents = [t.pnl_percent for t in trades_with_pnl if t.pnl_percent is not None]
            avg_pnl_pct = sum(pnl_percents) / len(pnl_percents) if pnl_percents else 0.0

            best = max(trades_with_pnl, key=lambda t: t.pnl)
            worst = min(trades_with_pnl, key=lambda t: t.pnl)

            return {
                "total_trades": total_trades,
                "open_trades": len(open_trades),
                "wins": len(wins),
                "losses": len(losses),
                "win_rate": round(len(wins) / len(trades_with_pnl) * 100, 1),
                "total_pnl": round(total_pnl, 2),
                "avg_pnl_percent": round(avg_pnl_pct, 2),
                "best_trade": {
                    "ticker": best.ticker,
                    "pnl": round(best.pnl, 2),
                    "pnl_percent": round(best.pnl_percent, 2) if best.pnl_percent else 0.0,
                },
                "worst_trade": {
                    "ticker": worst.ticker,
                    "pnl": round(worst.pnl, 2),
                    "pnl_percent": round(worst.pnl_percent, 2) if worst.pnl_percent else 0.0,
                },
            }
    except Exception as e:
        log.error(f"Failed to get performance summary: {e}")
        return {"error": str(e)}


# --- Performance tracking ---

def save_daily_performance(starting_capital: float, ending_capital: float,
                           trades_opened: int, trades_closed: int,
                           win_count: int, loss_count: int) -> None:
    """Save daily performance snapshot."""
    try:
        if starting_capital <= 0:
            log.warning("Invalid starting capital for daily performance")
            return

        with get_session() as session:
            daily_pnl = ending_capital - starting_capital
            daily_pnl_pct = round((daily_pnl / starting_capital) * 100, 2)

            # Update existing row for today instead of creating duplicates
            today = date.today()
            existing = session.query(Performance).filter(Performance.date == today).first()
            if existing:
                existing.starting_capital = starting_capital
                existing.ending_capital = ending_capital
                existing.daily_pnl = round(daily_pnl, 2)
                existing.daily_pnl_percent = daily_pnl_pct
                existing.trades_opened = trades_opened
                existing.trades_closed = trades_closed
                existing.win_count = win_count
                existing.loss_count = loss_count
                log.info(f"Updated daily performance: PnL = {daily_pnl:.2f}")
            else:
                perf = Performance(
                    starting_capital=starting_capital,
                    ending_capital=ending_capital,
                    daily_pnl=round(daily_pnl, 2),
                    daily_pnl_percent=daily_pnl_pct,
                    trades_opened=trades_opened,
                    trades_closed=trades_closed,
                    win_count=win_count,
                    loss_count=loss_count,
                )
                session.add(perf)
                log.info(f"Saved daily performance: PnL = {daily_pnl:.2f}")
    except Exception as e:
        log.error(f"Failed to save daily performance: {e}")


def get_daily_performance_history(days: int = 30) -> list[dict]:
    """Get daily performance snapshots, most recent first."""
    try:
        with get_session() as session:
            rows = (
                session.query(Performance)
                .order_by(Performance.date.desc())
                .limit(days)
                .all()
            )
            return [{
                "date": row.date.isoformat() if row.date else None,
                "starting_capital": row.starting_capital,
                "ending_capital": row.ending_capital,
                "daily_pnl": row.daily_pnl,
                "daily_pnl_percent": row.daily_pnl_percent,
                "trades_opened": row.trades_opened,
                "trades_closed": row.trades_closed,
                "win_count": row.win_count,
                "loss_count": row.loss_count,
            } for row in rows]
    except Exception as e:
        log.error(f"Failed to get performance history: {e}")
        return []


def get_trade_stats() -> dict:
    """Get detailed trade statistics for analytics."""
    try:
        with get_session() as session:
            closed = session.query(Trade).filter(Trade.status == "CLOSED").all()
            if not closed:
                return {"total": 0}

            trades_with_pnl = [t for t in closed if t.pnl is not None]
            if not trades_with_pnl:
                return {"total": len(closed), "with_pnl": 0}

            wins = [t for t in trades_with_pnl if t.pnl > 0]
            losses = [t for t in trades_with_pnl if t.pnl <= 0]
            pnls = [t.pnl for t in trades_with_pnl]
            pnl_pcts = [t.pnl_percent for t in trades_with_pnl if t.pnl_percent is not None]

            # Streak calculation
            streak = 0
            current_streak_type = None
            max_win_streak = 0
            max_loss_streak = 0
            sorted_trades = sorted(trades_with_pnl, key=lambda t: t.exit_date or t.entry_date)
            for t in sorted_trades:
                is_win = t.pnl > 0
                if current_streak_type == is_win:
                    streak += 1
                else:
                    streak = 1
                    current_streak_type = is_win
                if is_win:
                    max_win_streak = max(max_win_streak, streak)
                else:
                    max_loss_streak = max(max_loss_streak, streak)

            # Max drawdown from cumulative P&L
            cumulative = 0
            peak = 0
            max_drawdown = 0
            for t in sorted_trades:
                cumulative += t.pnl
                peak = max(peak, cumulative)
                drawdown = peak - cumulative
                max_drawdown = max(max_drawdown, drawdown)

            # Average win vs average loss
            avg_win = sum(t.pnl for t in wins) / len(wins) if wins else 0
            avg_loss = sum(t.pnl for t in losses) / len(losses) if losses else 0

            return {
                "total": len(trades_with_pnl),
                "wins": len(wins),
                "losses": len(losses),
                "win_rate": round(len(wins) / len(trades_with_pnl) * 100, 1),
                "total_pnl": round(sum(pnls), 2),
                "avg_pnl": round(sum(pnls) / len(pnls), 2),
                "avg_pnl_pct": round(sum(pnl_pcts) / len(pnl_pcts), 2) if pnl_pcts else 0,
                "avg_win": round(avg_win, 2),
                "avg_loss": round(avg_loss, 2),
                "profit_factor": round(abs(avg_win / avg_loss), 2) if avg_loss != 0 else float("inf"),
                "max_win_streak": max_win_streak,
                "max_loss_streak": max_loss_streak,
                "max_drawdown": round(max_drawdown, 2),
                "best_pnl": round(max(pnls), 2),
                "worst_pnl": round(min(pnls), 2),
                "best_pnl_pct": round(max(pnl_pcts), 2) if pnl_pcts else 0,
                "worst_pnl_pct": round(min(pnl_pcts), 2) if pnl_pcts else 0,
            }
    except Exception as e:
        log.error(f"Failed to get trade stats: {e}")
        return {"error": str(e)}


def get_sector_pnl() -> dict[str, dict]:
    """Get P&L breakdown by sector from closed trades."""
    try:
        from data.stock_lists import SECTOR_MAP

        # Build reverse map: ticker -> sector
        ticker_to_sector = {}
        for sector, tickers in SECTOR_MAP.items():
            for t in tickers:
                ticker_to_sector[t] = sector

        with get_session() as session:
            closed = session.query(Trade).filter(Trade.status == "CLOSED").all()
            trades_with_pnl = [t for t in closed if t.pnl is not None]

            sector_stats = {}
            for t in trades_with_pnl:
                sector = ticker_to_sector.get(t.ticker, "Other")
                if sector not in sector_stats:
                    sector_stats[sector] = {"trades": 0, "wins": 0, "pnl": 0.0}
                sector_stats[sector]["trades"] += 1
                sector_stats[sector]["pnl"] += t.pnl
                if t.pnl > 0:
                    sector_stats[sector]["wins"] += 1

            # Calculate win rates and round
            for s in sector_stats:
                total = sector_stats[s]["trades"]
                sector_stats[s]["pnl"] = round(sector_stats[s]["pnl"], 2)
                sector_stats[s]["win_rate"] = round(sector_stats[s]["wins"] / total * 100, 1) if total else 0

            return dict(sorted(sector_stats.items(), key=lambda x: x[1]["pnl"], reverse=True))
    except Exception as e:
        log.error(f"Failed to get sector P&L: {e}")
        return {}


# --- Watchlist functions ---

def add_to_watchlist(ticker: str, notes: str = None,
                     alert_above: float = None, alert_below: float = None) -> int | None:
    """Add a stock to the watchlist. Returns watchlist entry ID or None if duplicate."""
    try:
        ticker = ticker.upper().strip()
        if not ticker:
            return None
        with get_session() as session:
            existing = session.query(Watchlist).filter(Watchlist.ticker == ticker).first()
            if existing:
                # Update notes/alerts if provided
                if notes is not None:
                    existing.notes = notes
                if alert_above is not None:
                    existing.alert_above = alert_above
                if alert_below is not None:
                    existing.alert_below = alert_below
                session.flush()
                return existing.id
            entry = Watchlist(
                ticker=ticker, notes=notes,
                alert_above=alert_above, alert_below=alert_below,
            )
            session.add(entry)
            session.flush()
            log.info(f"Added {ticker} to watchlist (ID: {entry.id})")
            return entry.id
    except Exception as e:
        log.error(f"Failed to add {ticker} to watchlist: {e}")
        return None


def remove_from_watchlist(ticker: str) -> bool:
    """Remove a stock from the watchlist."""
    try:
        ticker = ticker.upper().strip()
        with get_session() as session:
            entry = session.query(Watchlist).filter(Watchlist.ticker == ticker).first()
            if not entry:
                return False
            session.delete(entry)
            log.info(f"Removed {ticker} from watchlist")
            return True
    except Exception as e:
        log.error(f"Failed to remove {ticker} from watchlist: {e}")
        return False


def get_watchlist() -> list[dict]:
    """Get all watchlist entries."""
    try:
        with get_session() as session:
            entries = session.query(Watchlist).order_by(Watchlist.added_date.desc()).all()
            return [
                {
                    "id": e.id,
                    "ticker": e.ticker,
                    "added_date": e.added_date.isoformat() if e.added_date else None,
                    "notes": e.notes,
                    "alert_above": e.alert_above,
                    "alert_below": e.alert_below,
                }
                for e in entries
            ]
    except Exception as e:
        log.error(f"Failed to get watchlist: {e}")
        return []


def get_watchlist_alerts(prices: dict[str, float]) -> list[dict]:
    """
    Check watchlist price alerts. Takes dict of ticker -> current_price.
    Returns list of triggered alerts.
    """
    try:
        alerts = []
        with get_session() as session:
            entries = session.query(Watchlist).all()
            for e in entries:
                price = prices.get(e.ticker)
                if price is None:
                    continue
                if e.alert_above and price >= e.alert_above:
                    alerts.append({
                        "ticker": e.ticker, "type": "ABOVE",
                        "threshold": e.alert_above, "price": price,
                    })
                if e.alert_below and price <= e.alert_below:
                    alerts.append({
                        "ticker": e.ticker, "type": "BELOW",
                        "threshold": e.alert_below, "price": price,
                    })
        return alerts
    except Exception as e:
        log.error(f"Failed to check watchlist alerts: {e}")
        return []
