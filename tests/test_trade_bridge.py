"""
Tests for the trade execution bridge (paper vs live routing).
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from unittest.mock import patch, MagicMock
from memory.db import Base
from trading.trade_bridge import execute_trade, get_execution_mode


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


class TestPaperMode:
    @patch("trading.trade_bridge.PAPER_TRADING_MODE", True)
    def test_routes_to_paper(self):
        result = execute_trade("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)
        assert result["success"] is True
        assert result["mode"] == "PAPER"
        assert result["trade_id"] > 0

    @patch("trading.trade_bridge.PAPER_TRADING_MODE", True)
    def test_paper_mode_string(self):
        assert get_execution_mode() == "PAPER"

    @patch("trading.trade_bridge.PAPER_TRADING_MODE", True)
    def test_invalid_trade_paper(self):
        result = execute_trade("RELIANCE.NS", "WATCH", 2500.0, 2425.0, 2650.0, 10)
        assert result["success"] is False
        assert result["mode"] == "PAPER"


class TestLiveMode:
    @patch("trading.trade_bridge.PAPER_TRADING_MODE", False)
    @patch("trading.trade_bridge.AUTO_EXECUTE_TRADES", False)
    def test_auto_trade_blocked_when_disabled(self):
        result = execute_trade("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10,
                               auto_confirmed=True)
        assert result["success"] is False
        assert result["mode"] == "LIVE"
        assert "disabled" in result["error"].lower()

    @patch("trading.trade_bridge.PAPER_TRADING_MODE", False)
    @patch("trading.trade_bridge.AUTO_EXECUTE_TRADES", True)
    @patch("trading.angel_one.is_connected", return_value=False)
    def test_falls_back_to_paper_when_disconnected(self, mock_conn):
        result = execute_trade("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)
        assert result["success"] is True
        assert result["mode"] == "PAPER"
        assert result.get("fallback") is True

    @patch("trading.trade_bridge.PAPER_TRADING_MODE", False)
    @patch("trading.trade_bridge.AUTO_EXECUTE_TRADES", True)
    @patch("trading.angel_one.is_connected", return_value=True)
    @patch("trading.angel_one.search_symbol", return_value=None)
    def test_falls_back_when_symbol_not_found(self, mock_search, mock_conn):
        result = execute_trade("UNKNOWN.NS", "BUY", 100.0, 95.0, 110.0, 10)
        assert result["success"] is True
        assert result["mode"] == "PAPER"
        assert result.get("fallback") is True

    @patch("trading.trade_bridge.PAPER_TRADING_MODE", False)
    @patch("trading.trade_bridge.AUTO_EXECUTE_TRADES", True)
    @patch("trading.angel_one.is_connected", return_value=True)
    @patch("trading.angel_one.search_symbol", return_value={
        "symboltoken": "2885", "tradingsymbol": "RELIANCE-EQ", "exchange": "NSE"
    })
    @patch("trading.angel_one.place_order", return_value={"success": True, "order_id": "ORD123"})
    def test_live_order_success(self, mock_order, mock_search, mock_conn):
        result = execute_trade("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)
        assert result["success"] is True
        assert result["mode"] == "LIVE"
        assert result["order_id"] == "ORD123"
        assert result["trade_id"] is not None  # Paper trade also recorded

    @patch("trading.trade_bridge.PAPER_TRADING_MODE", False)
    @patch("trading.trade_bridge.AUTO_EXECUTE_TRADES", True)
    @patch("trading.angel_one.is_connected", return_value=True)
    @patch("trading.angel_one.search_symbol", return_value={
        "symboltoken": "2885", "tradingsymbol": "RELIANCE-EQ", "exchange": "NSE"
    })
    @patch("trading.angel_one.place_order", return_value={"success": False, "error": "Insufficient funds"})
    def test_falls_back_on_order_failure(self, mock_order, mock_search, mock_conn):
        result = execute_trade("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)
        assert result["success"] is True
        assert result["mode"] == "PAPER"
        assert result.get("fallback") is True

    @patch("trading.trade_bridge.PAPER_TRADING_MODE", False)
    def test_live_mode_string(self):
        assert get_execution_mode() == "LIVE"

    @patch("trading.trade_bridge.PAPER_TRADING_MODE", False)
    @patch("trading.trade_bridge.AUTO_EXECUTE_TRADES", True)
    def test_manual_trade_allowed_in_live_mode(self):
        """Manual trades (auto_confirmed=False) should work even without auto-execute."""
        with patch("trading.angel_one.is_connected", return_value=False):
            result = execute_trade("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10,
                                   auto_confirmed=False)
            assert result["success"] is True  # Falls back to paper
