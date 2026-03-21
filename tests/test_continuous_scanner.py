"""
Tests for continuous scanner alert logic, cooldown, and signal upgrade detection.
"""
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import patch
from agents.continuous_scanner import (
    _should_alert, _record_alert, _reset_daily,
    _is_market_hours, _SIGNAL_RANK, _alerted, _scan_stats, _alert_cooldown,
)


@pytest.fixture(autouse=True)
def reset_state():
    """Reset scanner state before each test."""
    _reset_daily()
    yield
    _reset_daily()


class TestShouldAlert:
    def test_buy_signal_no_prior_alert(self):
        assert _should_alert("RELIANCE.NS", "BUY", 7.5) is True

    def test_strong_buy_no_prior_alert(self):
        assert _should_alert("TCS.NS", "STRONG BUY", 9.0) is True

    def test_hold_never_alerts(self):
        assert _should_alert("INFY.NS", "HOLD", 5.0) is False

    def test_sell_never_alerts(self):
        assert _should_alert("INFY.NS", "SELL", 2.0) is False

    def test_watch_never_alerts(self):
        assert _should_alert("INFY.NS", "WATCH", 6.0) is False

    def test_cooldown_blocks_same_signal(self):
        _record_alert("RELIANCE.NS", "BUY", 7.5)
        assert _should_alert("RELIANCE.NS", "BUY", 7.5) is False

    def test_upgrade_during_cooldown_alerts(self):
        _record_alert("RELIANCE.NS", "BUY", 7.5)
        assert _should_alert("RELIANCE.NS", "STRONG BUY", 9.0) is True

    def test_downgrade_during_cooldown_blocked(self):
        _record_alert("RELIANCE.NS", "STRONG BUY", 9.0)
        assert _should_alert("RELIANCE.NS", "BUY", 7.5) is False

    def test_cooldown_expired_alerts_again(self):
        _record_alert("RELIANCE.NS", "BUY", 7.5)
        # Manually expire the cooldown
        _alerted["RELIANCE.NS"]["time"] = time.time() - _alert_cooldown - 1
        assert _should_alert("RELIANCE.NS", "BUY", 7.5) is True

    def test_different_tickers_independent(self):
        _record_alert("RELIANCE.NS", "BUY", 7.5)
        assert _should_alert("TCS.NS", "BUY", 7.0) is True


class TestRecordAlert:
    def test_records_signal_and_time(self):
        _record_alert("INFY.NS", "BUY", 7.0)
        assert "INFY.NS" in _alerted
        assert _alerted["INFY.NS"]["signal"] == "BUY"
        assert _alerted["INFY.NS"]["score"] == 7.0
        assert time.time() - _alerted["INFY.NS"]["time"] < 2

    def test_overwrites_previous(self):
        _record_alert("INFY.NS", "BUY", 7.0)
        _record_alert("INFY.NS", "STRONG BUY", 9.0)
        assert _alerted["INFY.NS"]["signal"] == "STRONG BUY"


class TestResetDaily:
    def test_clears_alerts(self):
        _record_alert("TCS.NS", "BUY", 7.0)
        _reset_daily()
        assert len(_alerted) == 0

    def test_resets_stats(self):
        _scan_stats["cycle"] = 5
        _scan_stats["alerts_sent"] = 10
        _reset_daily()
        assert _scan_stats["cycle"] == 0
        assert _scan_stats["alerts_sent"] == 0


class TestSignalRank:
    def test_rank_ordering(self):
        assert _SIGNAL_RANK["HOLD"] < _SIGNAL_RANK["WATCH"]
        assert _SIGNAL_RANK["WATCH"] < _SIGNAL_RANK["BUY"]
        assert _SIGNAL_RANK["BUY"] < _SIGNAL_RANK["STRONG BUY"]


class TestMarketHours:
    @patch("agents.continuous_scanner.datetime")
    def test_during_market_hours(self, mock_dt):
        from datetime import datetime, timezone, timedelta
        IST = timezone(timedelta(hours=5, minutes=30))
        mock_dt.now.return_value = datetime(2026, 3, 20, 10, 30, tzinfo=IST)
        assert _is_market_hours() is True

    @patch("agents.continuous_scanner.datetime")
    def test_before_market(self, mock_dt):
        from datetime import datetime, timezone, timedelta
        IST = timezone(timedelta(hours=5, minutes=30))
        mock_dt.now.return_value = datetime(2026, 3, 20, 9, 0, tzinfo=IST)
        assert _is_market_hours() is False

    @patch("agents.continuous_scanner.datetime")
    def test_after_market(self, mock_dt):
        from datetime import datetime, timezone, timedelta
        IST = timezone(timedelta(hours=5, minutes=30))
        mock_dt.now.return_value = datetime(2026, 3, 20, 16, 0, tzinfo=IST)
        assert _is_market_hours() is False
