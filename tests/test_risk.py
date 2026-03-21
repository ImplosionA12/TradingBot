"""
Tests for risk management functions: position sizing, kill switch, stop loss, targets.
"""
import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trading.risk_manager import (
    calculate_position_size,
    check_kill_switch,
    calculate_stop_loss,
    calculate_target,
)
from config import MAX_LOSS_PER_TRADE, MAX_DAILY_LOSS, MAX_POSITION_SIZE


class TestPositionSize:
    def test_basic_calculation(self):
        result = calculate_position_size(100000, 0.03, 500, 485)
        assert result["quantity"] > 0
        assert result["investment_amount"] > 0
        assert result["risk_per_share"] == 15.0

    def test_zero_capital(self):
        result = calculate_position_size(0, 0.03, 100, 97)
        assert result["quantity"] == 0
        assert "error" in result

    def test_negative_capital(self):
        result = calculate_position_size(-1000, 0.03, 100, 97)
        assert result["quantity"] == 0

    def test_invalid_risk_percent(self):
        result = calculate_position_size(100000, 0, 100, 97)
        assert result["quantity"] == 0

    def test_risk_percent_over_100(self):
        result = calculate_position_size(100000, 1.5, 100, 97)
        assert result["quantity"] == 0

    def test_entry_equals_sl(self):
        """Entry == stop loss → risk_per_share < 0.01 → error."""
        result = calculate_position_size(100000, 0.03, 100, 100)
        assert result["quantity"] == 0

    def test_position_capped_by_max_position_size(self):
        # With large risk tolerance but MAX_POSITION_SIZE caps it
        result = calculate_position_size(100000, 0.10, 10, 5)
        max_by_position = int(100000 * MAX_POSITION_SIZE / 10)
        assert result["quantity"] <= max_by_position

    def test_risk_percent_boundary(self):
        """1.0 (100% risk) should be accepted."""
        result = calculate_position_size(100000, 1.0, 100, 50)
        assert result["quantity"] > 0

    def test_none_entry_price(self):
        result = calculate_position_size(100000, 0.03, None, 97)
        assert result["quantity"] == 0

    def test_none_stop_loss(self):
        result = calculate_position_size(100000, 0.03, 100, None)
        assert result["quantity"] == 0


class TestKillSwitch:
    def test_no_loss(self):
        result = check_kill_switch(0.0, 100000)
        assert result["triggered"] is False

    def test_small_loss(self):
        result = check_kill_switch(-1000, 100000)
        assert result["triggered"] is False

    def test_exactly_at_threshold(self):
        """Loss exactly at MAX_DAILY_LOSS * capital → triggered."""
        threshold = MAX_DAILY_LOSS * 100000
        result = check_kill_switch(-threshold, 100000)
        assert result["triggered"] is True

    def test_over_threshold(self):
        result = check_kill_switch(-10000, 100000)
        assert result["triggered"] is True

    def test_profit_not_triggered(self):
        result = check_kill_switch(5000, 100000)
        assert result["triggered"] is False

    def test_none_pnl_treated_as_zero(self):
        result = check_kill_switch(None, 100000)
        assert result["triggered"] is False

    def test_invalid_capital(self):
        """Invalid capital → triggered for safety."""
        result = check_kill_switch(-100, 0)
        assert result["triggered"] is True

    def test_negative_capital(self):
        result = check_kill_switch(-100, -50000)
        assert result["triggered"] is True

    def test_remaining_before_trigger(self):
        result = check_kill_switch(-1000, 100000)
        threshold = MAX_DAILY_LOSS * 100000
        expected_remaining = threshold - 1000
        assert result["remaining_before_trigger"] == round(expected_remaining, 2)

    def test_daily_loss_percent_correct(self):
        result = check_kill_switch(-3000, 100000)
        assert result["daily_loss_percent"] == 3.0


class TestStopLoss:
    def test_buy_percentage_stop(self):
        result = calculate_stop_loss(100.0, "BUY")
        assert result["recommended_stop"] < 100.0
        assert result["recommended_stop"] == round(100.0 * (1 - MAX_LOSS_PER_TRADE), 2)

    def test_sell_percentage_stop(self):
        result = calculate_stop_loss(100.0, "SELL")
        assert result["recommended_stop"] > 100.0
        assert result["recommended_stop"] == round(100.0 * (1 + MAX_LOSS_PER_TRADE), 2)

    def test_buy_atr_stop(self):
        # ATR=2.0, 1.5*2=3.0, min=1.5%=1.5, max=5%=5.0, clamped=3.0
        result = calculate_stop_loss(100.0, "BUY", atr=2.0, method="atr")
        assert result["recommended_stop"] == 97.0  # 100 - 3.0

    def test_sell_atr_stop(self):
        # ATR=2.0, 1.5*2=3.0, clamped=3.0
        result = calculate_stop_loss(100.0, "SELL", atr=2.0, method="atr")
        assert result["recommended_stop"] == 103.0  # 100 + 3.0

    def test_auto_uses_atr_when_available(self):
        """Auto method uses ATR-based stop (clamped 1.5%-5%) when ATR is available."""
        result = calculate_stop_loss(100.0, "BUY", atr=2.0, method="auto")
        assert result["recommended_stop"] == 97.0
        assert result["method_used"] == "atr"

    def test_auto_uses_percentage_when_no_atr(self):
        result = calculate_stop_loss(100.0, "BUY", atr=None, method="auto")
        assert result["method_used"] == "percentage"

    def test_invalid_entry(self):
        result = calculate_stop_loss(0, "BUY")
        assert "error" in result

    def test_none_entry(self):
        result = calculate_stop_loss(None, "BUY")
        assert "error" in result

    def test_case_insensitive_direction(self):
        result = calculate_stop_loss(100.0, "buy")
        assert result["recommended_stop"] < 100.0

    def test_atr_distance_percent(self):
        # ATR=5.0, 1.5*5=7.5, but max=5% of 100=5.0, clamped to 5.0
        result = calculate_stop_loss(100.0, "BUY", atr=5.0)
        assert "atr_distance_percent" in result
        assert result["atr_distance_percent"] == 5.0  # clamped to 5% ceiling

    def test_atr_stop_floor(self):
        """ATR too small -> stop at minimum 1.5% away."""
        result = calculate_stop_loss(100.0, "BUY", atr=0.1, method="atr")
        # 1.5*0.1=0.15, but min=1.5%=1.5, so clamped to 1.5
        assert result["recommended_stop"] == 98.5  # 100 - 1.5

    def test_atr_stop_ceiling(self):
        """ATR too large -> stop at maximum 5% away."""
        result = calculate_stop_loss(100.0, "BUY", atr=50.0, method="atr")
        # 1.5*50=75, but max=5%=5.0, so clamped to 5.0
        assert result["recommended_stop"] == 95.0  # 100 - 5.0


class TestTarget:
    def test_buy_target(self):
        result = calculate_target(100.0, 95.0, risk_reward=2.0)
        # Risk = 5, reward = 10, target = 110
        assert result["target_price"] == 110.0

    def test_sell_target(self):
        result = calculate_target(100.0, 105.0, risk_reward=2.0)
        # Risk = 5, reward = 10, target = 90
        assert result["target_price"] == 90.0

    def test_risk_reward_3(self):
        result = calculate_target(100.0, 97.0, risk_reward=3.0)
        assert result["target_price"] == 109.0  # 100 + 3*3

    def test_entry_equals_sl(self):
        result = calculate_target(100.0, 100.0)
        assert "error" in result

    def test_none_entry(self):
        result = calculate_target(None, 95.0)
        assert "error" in result

    def test_none_sl(self):
        result = calculate_target(100.0, None)
        assert "error" in result

    def test_zero_rr(self):
        result = calculate_target(100.0, 95.0, risk_reward=0)
        assert "error" in result

    def test_potential_return_percent(self):
        result = calculate_target(100.0, 95.0, risk_reward=2.0)
        assert result["potential_return_percent"] == 10.0

    def test_risk_amount(self):
        result = calculate_target(100.0, 95.0, risk_reward=2.0)
        assert result["risk_amount"] == 5.0

    def test_reward_amount(self):
        result = calculate_target(100.0, 95.0, risk_reward=2.0)
        assert result["reward_amount"] == 10.0
