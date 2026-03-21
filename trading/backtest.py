"""
Lightweight backtesting engine — replays historical data through the scoring engine.

Usage:
    from trading.backtest import run_backtest
    results = run_backtest("RELIANCE.NS", period="1y")

Simulates entry/exit with ATR stop loss & 2:1 target, includes slippage/brokerage.
"""
import pandas as pd
from utils.logger import get_logger

log = get_logger(__name__)


def run_backtest(ticker: str, period: str = "1y", initial_capital: float = 100000,
                 risk_per_trade: float = 0.03) -> dict:
    """
    Backtest the scoring engine on historical data for a single ticker.

    Walks through daily bars, computes indicators at each point,
    generates signals, and simulates trades with realistic costs.

    Args:
        ticker: Stock ticker (e.g., "RELIANCE.NS")
        period: yfinance period string ("6mo", "1y", "2y")
        initial_capital: Starting capital
        risk_per_trade: Max loss per trade as fraction of capital

    Returns dict with trades, stats, and equity curve.
    """
    from data.fetcher import fetch_price_history

    hist = fetch_price_history(ticker, period=period, timeout=60)
    if hist is None or len(hist) < 100:
        return {"error": f"Insufficient data for {ticker} (need 100+ bars, got {len(hist) if hist is not None else 0})"}

    close = hist["Close"]
    high = hist["High"]
    low = hist["Low"]

    trades = []
    equity_curve = []
    capital = initial_capital
    position = None  # None or dict with entry details

    # We need at least 200 bars for EMA200, start evaluation after warmup
    warmup = min(200, len(hist) - 50)

    for i in range(warmup, len(hist)):
        current_price = float(close.iloc[i])
        current_high = float(high.iloc[i])
        current_low = float(low.iloc[i])
        current_date = hist.index[i]

        # Check exit conditions for open position
        if position is not None:
            hit_sl = current_low <= position["stop_loss"]
            hit_tp = current_high >= position["target"]

            if hit_sl or hit_tp:
                if hit_sl:
                    exit_price = position["stop_loss"]
                    reason = "stop_loss"
                else:
                    exit_price = position["target"]
                    reason = "target_hit"

                gross_pnl = (exit_price - position["entry"]) * position["qty"]
                costs = _calc_costs(position["entry"], exit_price, position["qty"])
                net_pnl = gross_pnl - costs

                capital += net_pnl
                trades.append({
                    "entry_date": position["date"].strftime("%Y-%m-%d"),
                    "exit_date": current_date.strftime("%Y-%m-%d"),
                    "entry": round(position["entry"], 2),
                    "exit": round(exit_price, 2),
                    "qty": position["qty"],
                    "gross_pnl": round(gross_pnl, 2),
                    "costs": round(costs, 2),
                    "net_pnl": round(net_pnl, 2),
                    "reason": reason,
                    "signal": position["signal"],
                })
                position = None

        # Generate signal on current bar (only if no position)
        if position is None and i < len(hist) - 1:  # Don't enter on last bar
            signal_data = _evaluate_bar(hist, i)
            if signal_data and signal_data["signal"] in ("BUY", "STRONG BUY"):
                entry = current_price
                sl = signal_data["stop_loss"]
                tp = signal_data["target"]

                if sl and tp and sl < entry:
                    risk_amount = capital * risk_per_trade
                    risk_per_share = entry - sl
                    if risk_per_share > 0:
                        qty = max(1, int(risk_amount / risk_per_share))
                        if entry * qty <= capital:
                            position = {
                                "entry": entry,
                                "stop_loss": sl,
                                "target": tp,
                                "qty": qty,
                                "date": current_date,
                                "signal": signal_data["signal"],
                            }

        equity_curve.append({
            "date": current_date.strftime("%Y-%m-%d"),
            "equity": round(capital + (
                (current_price - position["entry"]) * position["qty"]
                if position else 0
            ), 2),
        })

    # Close any remaining position at last price
    if position is not None:
        exit_price = float(close.iloc[-1])
        gross_pnl = (exit_price - position["entry"]) * position["qty"]
        costs = _calc_costs(position["entry"], exit_price, position["qty"])
        net_pnl = gross_pnl - costs
        capital += net_pnl
        trades.append({
            "entry_date": position["date"].strftime("%Y-%m-%d"),
            "exit_date": hist.index[-1].strftime("%Y-%m-%d"),
            "entry": round(position["entry"], 2),
            "exit": round(exit_price, 2),
            "qty": position["qty"],
            "gross_pnl": round(gross_pnl, 2),
            "costs": round(costs, 2),
            "net_pnl": round(net_pnl, 2),
            "reason": "end_of_data",
            "signal": position["signal"],
        })

    return _compile_stats(ticker, period, initial_capital, capital, trades, equity_curve)


def _evaluate_bar(hist: pd.DataFrame, idx: int) -> dict | None:
    """Evaluate a single bar using a subset of indicators (no API calls)."""
    try:
        close = hist["Close"]
        high = hist["High"]
        low = hist["Low"]

        # Need at least idx+1 bars
        if idx < 50:
            return None

        window = close.iloc[:idx + 1]

        # RSI
        delta = window.diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        rs = gain.iloc[-1] / loss.iloc[-1] if loss.iloc[-1] != 0 else 100
        rsi = 100 - (100 / (1 + rs))

        # EMA200
        if len(window) >= 200:
            ema200 = window.ewm(span=200, adjust=False).mean().iloc[-1]
        else:
            ema200 = None

        # MACD
        ema12 = window.ewm(span=12, adjust=False).mean().iloc[-1]
        ema26 = window.ewm(span=26, adjust=False).mean().iloc[-1]
        macd_line = ema12 - ema26
        macd_signal = window.ewm(span=12, adjust=False).mean()  # simplified
        macd_hist = macd_line - (window.ewm(span=26, adjust=False).mean().iloc[-1] * 0.9)

        # ATR
        h = high.iloc[:idx + 1]
        l = low.iloc[:idx + 1]
        c = close.iloc[:idx + 1]
        tr = pd.concat([
            h - l,
            (h - c.shift(1)).abs(),
            (l - c.shift(1)).abs(),
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1]

        current = float(window.iloc[-1])

        # Simple scoring
        score = 5
        if rsi < 35:
            score += 1
        if rsi < 25:
            score += 1
        if ema200 is not None and current > ema200:
            score += 1
        if macd_hist > 0:
            score += 1

        # EMA50 trend
        if len(window) >= 50:
            ema50 = window.ewm(span=50, adjust=False).mean().iloc[-1]
            if current > ema50:
                score += 1

        signal = "HOLD"
        if score >= 7 and (ema200 is None or current > ema200):
            signal = "BUY" if score < 9 else "STRONG BUY"

        if signal in ("BUY", "STRONG BUY"):
            # ATR-based stop loss
            atr_val = float(atr) if not pd.isna(atr) else current * 0.02
            sl = current - (atr_val * 1.5)
            sl = max(sl, current * 0.95)  # Min 5% stop
            sl = min(sl, current * 0.985)  # Max 1.5% stop
            tp = current + (current - sl) * 2  # 2:1 R:R

            return {"signal": signal, "stop_loss": round(sl, 2), "target": round(tp, 2)}

        return None

    except Exception:
        return None


def _calc_costs(entry: float, exit_price: float, qty: int) -> float:
    """Calculate round-trip trading costs."""
    from config import SLIPPAGE_PCT, BROKERAGE_PCT, STT_PCT, OTHER_CHARGES_PCT

    entry_val = entry * qty
    exit_val = exit_price * qty

    costs = (
        (entry_val + exit_val) * SLIPPAGE_PCT +      # Slippage both sides
        (entry_val + exit_val) * BROKERAGE_PCT +      # Brokerage both sides
        exit_val * STT_PCT +                           # STT on sell
        (entry_val + exit_val) * OTHER_CHARGES_PCT     # Other charges
    )
    return round(costs, 2)


def _compile_stats(ticker: str, period: str, initial: float, final: float,
                   trades: list, equity_curve: list) -> dict:
    """Compile backtest statistics."""
    if not trades:
        return {
            "ticker": ticker,
            "period": period,
            "total_trades": 0,
            "final_capital": round(final, 2),
            "total_return_pct": 0.0,
            "message": "No trades generated",
        }

    wins = [t for t in trades if t["net_pnl"] > 0]
    losses = [t for t in trades if t["net_pnl"] <= 0]
    total_pnl = sum(t["net_pnl"] for t in trades)
    total_costs = sum(t["costs"] for t in trades)

    # Max drawdown from equity curve
    max_equity = initial
    max_dd = 0
    for point in equity_curve:
        eq = point["equity"]
        max_equity = max(max_equity, eq)
        dd = (max_equity - eq) / max_equity * 100
        max_dd = max(max_dd, dd)

    avg_win = sum(t["net_pnl"] for t in wins) / len(wins) if wins else 0
    avg_loss = sum(t["net_pnl"] for t in losses) / len(losses) if losses else 0
    profit_factor = abs(sum(t["net_pnl"] for t in wins) / sum(t["net_pnl"] for t in losses)) if losses and sum(t["net_pnl"] for t in losses) != 0 else float("inf")

    return {
        "ticker": ticker,
        "period": period,
        "initial_capital": initial,
        "final_capital": round(final, 2),
        "total_return_pct": round((final - initial) / initial * 100, 2),
        "total_trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(trades) * 100, 1),
        "total_pnl": round(total_pnl, 2),
        "total_costs": round(total_costs, 2),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "profit_factor": round(profit_factor, 2) if profit_factor != float("inf") else "N/A",
        "max_drawdown_pct": round(max_dd, 2),
        "trades": trades,
        "equity_curve_start": equity_curve[0] if equity_curve else None,
        "equity_curve_end": equity_curve[-1] if equity_curve else None,
    }
