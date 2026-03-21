"""
Tests for paper trading module: open/close positions, portfolio summary.
Uses an in-memory SQLite database.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from unittest.mock import patch
from memory.db import Base
from trading.paper_trade import open_position, close_position, get_portfolio_summary, calculate_trade_costs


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


class TestOpenPosition:
    def test_open_buy(self):
        result = open_position("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)
        assert result["success"] is True
        assert result["trade_id"] > 0
        assert result["investment"] == 25000.0

    def test_open_sell(self):
        result = open_position("TCS.NS", "SELL", 3500.0, 3600.0, 3300.0, 5)
        assert result["success"] is True
        assert result["direction"] == "SELL"

    def test_invalid_direction(self):
        result = open_position("INFY.NS", "WATCH", 1500.0, 1450.0, 1600.0, 10)
        assert result["success"] is False

    def test_zero_quantity(self):
        result = open_position("INFY.NS", "BUY", 1500.0, 1450.0, 1600.0, 0)
        assert result["success"] is False

    def test_negative_price(self):
        result = open_position("INFY.NS", "BUY", -100.0, 90.0, 120.0, 5)
        assert result["success"] is False

    def test_missing_ticker(self):
        result = open_position("", "BUY", 100.0, 90.0, 120.0, 5)
        assert result["success"] is False

    def test_missing_stop_loss(self):
        result = open_position("INFY.NS", "BUY", 100.0, 0, 120.0, 5)
        assert result["success"] is False


class TestClosePosition:
    def test_close_with_profit(self):
        res = open_position("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)
        result = close_position(res["trade_id"], exit_price=2600.0, reason="target_hit")
        assert result["success"] is True
        assert result["pnl"] == 1000.0
        assert result["reason"] == "target_hit"

    def test_close_with_loss(self):
        res = open_position("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)
        result = close_position(res["trade_id"], exit_price=2400.0, reason="stop_loss")
        assert result["success"] is True
        assert result["pnl"] == -1000.0

    def test_close_nonexistent(self):
        result = close_position(9999, exit_price=100.0)
        assert result["success"] is False

    def test_close_already_closed(self):
        res = open_position("INFY.NS", "BUY", 1500.0, 1450.0, 1600.0, 10)
        close_position(res["trade_id"], exit_price=1550.0)
        result = close_position(res["trade_id"], exit_price=1600.0)
        assert result["success"] is False


class TestPortfolioSummary:
    @patch("trading.paper_trade._get_current_price")
    def test_empty_portfolio(self, mock_price):
        summary = get_portfolio_summary()
        assert summary["open_positions"] == []
        assert summary["total_invested"] == 0.0

    @patch("trading.paper_trade._get_current_price")
    def test_portfolio_with_positions(self, mock_price):
        mock_price.return_value = (2600.0, "mock")
        open_position("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)

        summary = get_portfolio_summary()
        assert len(summary["open_positions"]) == 1
        pos = summary["open_positions"][0]
        assert pos["ticker"] == "RELIANCE.NS"
        assert pos["current_price"] == 2600.0
        assert pos["unrealized_pnl"] == 1000.0  # (2600 - 2500) * 10

    @patch("trading.paper_trade._get_current_price")
    def test_stop_hit_detection(self, mock_price):
        mock_price.return_value = (2400.0, "mock")
        open_position("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)

        summary = get_portfolio_summary()
        pos = summary["open_positions"][0]
        assert pos["stop_hit"] is True
        assert pos["target_hit"] is False

    @patch("trading.paper_trade._get_current_price")
    def test_target_hit_detection(self, mock_price):
        mock_price.return_value = (2700.0, "mock")
        open_position("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)

        summary = get_portfolio_summary()
        pos = summary["open_positions"][0]
        assert pos["stop_hit"] is False
        assert pos["target_hit"] is True

    @patch("trading.paper_trade._get_current_price")
    def test_portfolio_shows_estimated_costs(self, mock_price):
        mock_price.return_value = (2600.0, "mock")
        open_position("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)

        summary = get_portfolio_summary()
        pos = summary["open_positions"][0]
        assert pos["estimated_costs"] > 0
        assert pos["unrealized_net_pnl"] < pos["unrealized_pnl"]


class TestTradeCosts:
    def test_cost_calculation_buy(self):
        costs = calculate_trade_costs(100.0, 110.0, 10, "BUY")
        assert costs["gross_pnl"] == 100.0  # (110 - 100) * 10
        assert costs["total_costs"] > 0
        assert costs["net_pnl"] < costs["gross_pnl"]
        assert costs["net_pnl"] > 0  # Still profitable after costs

    def test_cost_calculation_sell(self):
        costs = calculate_trade_costs(100.0, 90.0, 10, "SELL")
        assert costs["gross_pnl"] == 100.0  # (100 - 90) * 10
        assert costs["net_pnl"] < costs["gross_pnl"]

    def test_costs_eat_small_profit(self):
        # Very small price move — costs should exceed profit
        costs = calculate_trade_costs(1000.0, 1001.0, 1, "BUY")
        assert costs["gross_pnl"] == 1.0
        assert costs["net_pnl"] < 0  # Costs > 1 rupee on 1000 rs trade

    def test_cost_breakdown_has_all_components(self):
        costs = calculate_trade_costs(100.0, 110.0, 10, "BUY")
        breakdown = costs["cost_breakdown"]
        assert "slippage" in breakdown
        assert "brokerage" in breakdown
        assert "stt" in breakdown
        assert "other_charges" in breakdown
        assert all(v > 0 for v in breakdown.values())

    def test_zero_quantity_returns_zero(self):
        costs = calculate_trade_costs(100.0, 110.0, 0, "BUY")
        assert costs["total_costs"] == 0.0

    def test_close_position_includes_costs(self):
        res = open_position("RELIANCE.NS", "BUY", 2500.0, 2425.0, 2650.0, 10)
        result = close_position(res["trade_id"], exit_price=2600.0, reason="target_hit")
        assert result["success"] is True
        assert result["pnl"] == 1000.0  # Gross
        assert result["net_pnl"] < 1000.0  # After costs
        assert result["trading_costs"] > 0
        assert "cost_breakdown" in result
        assert result["net_pnl_percent"] < result["pnl_percent"]

    def test_cost_percentage_reasonable(self):
        # Typical Indian delivery trade costs should be ~0.5-0.6% round trip
        costs = calculate_trade_costs(1000.0, 1000.0, 100, "BUY")
        assert 0.3 < costs["cost_pct"] < 1.0  # Between 0.3% and 1%
