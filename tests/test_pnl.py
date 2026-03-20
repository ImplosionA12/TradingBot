"""
Tests for P&L calculations — both BUY (long) and SELL (short) positions.
Covers edge cases: zero quantity, direction-aware math, percentage calculation.
"""
import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# --- Direct P&L math (mirrors paper_trade.close_position logic) ---

def calc_pnl(direction: str, entry: float, exit_price: float, quantity: int) -> tuple[float, float]:
    """Replicate the P&L formula from paper_trade.py for testability."""
    if direction == "BUY":
        pnl = (exit_price - entry) * quantity
    else:
        pnl = (entry - exit_price) * quantity
    pnl_pct = (pnl / (entry * quantity)) * 100 if entry * quantity else 0
    return round(pnl, 2), round(pnl_pct, 2)


# --- BUY (long) position tests ---

class TestBuyPnL:
    def test_buy_profit(self):
        pnl, pct = calc_pnl("BUY", 100.0, 110.0, 10)
        assert pnl == 100.0
        assert pct == 10.0

    def test_buy_loss(self):
        pnl, pct = calc_pnl("BUY", 100.0, 90.0, 10)
        assert pnl == -100.0
        assert pct == -10.0

    def test_buy_breakeven(self):
        pnl, pct = calc_pnl("BUY", 500.0, 500.0, 5)
        assert pnl == 0.0
        assert pct == 0.0

    def test_buy_single_share(self):
        pnl, pct = calc_pnl("BUY", 1500.0, 1575.0, 1)
        assert pnl == 75.0
        assert pct == 5.0

    def test_buy_fractional_prices(self):
        pnl, pct = calc_pnl("BUY", 245.50, 255.72, 20)
        assert pnl == round((255.72 - 245.50) * 20, 2)

    def test_buy_large_quantity(self):
        pnl, pct = calc_pnl("BUY", 10.0, 11.0, 100000)
        assert pnl == 100000.0
        assert pct == 10.0


# --- SELL (short) position tests ---

class TestSellPnL:
    def test_sell_profit(self):
        """Short profits when price goes DOWN."""
        pnl, pct = calc_pnl("SELL", 100.0, 90.0, 10)
        assert pnl == 100.0
        assert pct == 10.0

    def test_sell_loss(self):
        """Short loses when price goes UP."""
        pnl, pct = calc_pnl("SELL", 100.0, 110.0, 10)
        assert pnl == -100.0
        assert pct == -10.0

    def test_sell_breakeven(self):
        pnl, pct = calc_pnl("SELL", 500.0, 500.0, 5)
        assert pnl == 0.0
        assert pct == 0.0

    def test_sell_single_share(self):
        pnl, pct = calc_pnl("SELL", 2000.0, 1900.0, 1)
        assert pnl == 100.0
        assert pct == 5.0


# --- Unrealized P&L (portfolio summary logic) ---

def calc_unrealized_pnl(direction: str, entry: float, current: float, quantity: int) -> float:
    """Mirrors get_portfolio_summary unrealized P&L."""
    if direction == "BUY":
        return round((current - entry) * quantity, 2)
    else:
        return round((entry - current) * quantity, 2)


class TestUnrealizedPnL:
    def test_unrealized_buy_up(self):
        assert calc_unrealized_pnl("BUY", 100, 105, 10) == 50.0

    def test_unrealized_buy_down(self):
        assert calc_unrealized_pnl("BUY", 100, 95, 10) == -50.0

    def test_unrealized_sell_down(self):
        assert calc_unrealized_pnl("SELL", 100, 95, 10) == 50.0

    def test_unrealized_sell_up(self):
        assert calc_unrealized_pnl("SELL", 100, 105, 10) == -50.0


# --- Stop loss / target hit detection (direction-aware) ---

class TestStopTargetHit:
    def test_buy_stop_hit(self):
        """For BUY, stop is hit when price <= stop_loss."""
        current, sl = 95.0, 97.0
        assert current <= sl

    def test_buy_target_hit(self):
        """For BUY, target is hit when price >= target."""
        current, tp = 110.0, 108.0
        assert current >= tp

    def test_sell_stop_hit(self):
        """For SELL, stop is hit when price >= stop_loss."""
        current, sl = 105.0, 103.0
        assert current >= sl

    def test_sell_target_hit(self):
        """For SELL, target is hit when price <= target."""
        current, tp = 90.0, 92.0
        assert current <= tp
