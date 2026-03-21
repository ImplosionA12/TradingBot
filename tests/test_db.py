"""
Tests for database operations: save/update trades, trailing SL, performance.
Uses an in-memory SQLite database to avoid touching production data.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from unittest.mock import patch
from memory.db import (
    Base, Trade, Analysis, Performance,
    save_trade, update_trade, get_open_trades, get_closed_trades,
    update_trailing_sl, save_analysis, get_past_analyses,
    get_session, _now_ist,
)


@pytest.fixture(autouse=True)
def in_memory_db():
    """Replace the DB engine with an in-memory SQLite for tests."""
    import memory.db as db_mod
    test_engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(test_engine)
    test_session = sessionmaker(bind=test_engine)

    original_session = db_mod.Session
    db_mod.Session = test_session
    yield
    db_mod.Session = original_session


class TestSaveTrade:
    def test_save_returns_id(self):
        tid = save_trade("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)
        assert tid is not None and tid > 0

    def test_save_zero_quantity_rejected(self):
        assert save_trade("TCS.NS", "BUY", 3500.0, 3400.0, 3700.0, 0) is None

    def test_save_negative_price_rejected(self):
        assert save_trade("TCS.NS", "BUY", -100.0, 90.0, 120.0, 5) is None

    def test_saved_trade_appears_in_open(self):
        save_trade("INFY.NS", "BUY", 1500.0, 1450.0, 1600.0, 20)
        trades = get_open_trades()
        assert len(trades) == 1
        assert trades[0]["ticker"] == "INFY.NS"
        assert trades[0]["direction"] == "BUY"
        assert trades[0]["quantity"] == 20


class TestUpdateTrade:
    def test_close_trade_success(self):
        tid = save_trade("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)
        result = update_trade(tid, 2600.0, "target_hit")
        assert result is True

    def test_close_trade_calculates_pnl(self):
        tid = save_trade("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)
        update_trade(tid, 2600.0, "target_hit")
        closed = get_closed_trades()
        assert len(closed) == 1
        assert closed[0]["pnl"] == 1000.0  # (2600 - 2500) * 10
        assert closed[0]["exit_reason"] == "target_hit"

    def test_close_sell_trade_pnl(self):
        tid = save_trade("TCS.NS", "SELL", 3500.0, 3600.0, 3300.0, 5)
        update_trade(tid, 3300.0, "target_hit")
        closed = get_closed_trades()
        assert closed[0]["pnl"] == 1000.0  # (3500 - 3300) * 5

    def test_close_nonexistent_trade(self):
        assert update_trade(9999, 100.0, "manual") is False

    def test_close_already_closed(self):
        tid = save_trade("INFY.NS", "BUY", 1500.0, 1450.0, 1600.0, 10)
        update_trade(tid, 1550.0, "manual")
        assert update_trade(tid, 1600.0, "manual") is False

    def test_zero_exit_price_rejected(self):
        tid = save_trade("INFY.NS", "BUY", 1500.0, 1450.0, 1600.0, 10)
        assert update_trade(tid, 0, "manual") is False

    def test_closed_trade_not_in_open(self):
        tid = save_trade("INFY.NS", "BUY", 1500.0, 1450.0, 1600.0, 10)
        update_trade(tid, 1550.0, "manual")
        assert len(get_open_trades()) == 0


class TestTrailingSL:
    def test_trailing_sl_moves_up_on_price_rise(self):
        tid = save_trade("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)
        sl = update_trailing_sl(tid, 2600.0, trailing_pct=0.03)
        assert sl is not None
        assert sl == round(2600.0 * 0.97, 2)

    def test_trailing_sl_does_not_move_down(self):
        tid = save_trade("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)
        sl1 = update_trailing_sl(tid, 2600.0, trailing_pct=0.03)
        sl2 = update_trailing_sl(tid, 2550.0, trailing_pct=0.03)
        # Price dropped but SL should stay at previous high
        assert sl2 == sl1

    def test_trailing_sl_short_moves_down(self):
        tid = save_trade("TCS.NS", "SELL", 3500.0, 3600.0, 3300.0, 5)
        sl = update_trailing_sl(tid, 3400.0, trailing_pct=0.03)
        assert sl is not None
        assert sl == round(3400.0 * 1.03, 2)

    def test_trailing_sl_short_does_not_move_up(self):
        tid = save_trade("TCS.NS", "SELL", 3500.0, 3600.0, 3300.0, 5)
        sl1 = update_trailing_sl(tid, 3400.0, trailing_pct=0.03)
        sl2 = update_trailing_sl(tid, 3450.0, trailing_pct=0.03)
        assert sl2 == sl1

    def test_trailing_sl_invalid_price(self):
        tid = save_trade("INFY.NS", "BUY", 1500.0, 1450.0, 1600.0, 10)
        assert update_trailing_sl(tid, 0, trailing_pct=0.03) is None

    def test_trailing_sl_closed_trade(self):
        tid = save_trade("INFY.NS", "BUY", 1500.0, 1450.0, 1600.0, 10)
        update_trade(tid, 1550.0, "manual")
        assert update_trailing_sl(tid, 1600.0) is None


class TestSaveAnalysis:
    def test_save_and_retrieve(self):
        aid = save_analysis("RELIANCE.NS", "BUY", 8.0, 2500.0, 2425.0, 2650.0)
        assert aid is not None
        analyses = get_past_analyses("RELIANCE.NS")
        assert len(analyses) == 1
        assert analyses[0]["signal"] == "BUY"
        assert analyses[0]["confidence"] == 8.0

    def test_multiple_analyses_stored(self):
        save_analysis("TCS.NS", "HOLD", 5.0)
        save_analysis("TCS.NS", "BUY", 8.0)
        analyses = get_past_analyses("TCS.NS")
        assert len(analyses) == 2
        signals = {a["signal"] for a in analyses}
        assert signals == {"HOLD", "BUY"}
