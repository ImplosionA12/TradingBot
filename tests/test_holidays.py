"""
Tests for Indian market holiday calendar and trading day detection.
"""
import sys
import os
from datetime import date
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.scheduler import (
    _FALLBACK_HOLIDAYS_2026,
    _ALL_HOLIDAYS,
    is_market_holiday,
    is_market_day,
)
from utils.market_hours import NSE_HOLIDAYS


class TestHolidayCalendar:
    def test_republic_day_in_set(self):
        assert date(2026, 1, 26) in _FALLBACK_HOLIDAYS_2026

    def test_diwali_in_set(self):
        assert date(2026, 11, 9) in _FALLBACK_HOLIDAYS_2026

    def test_christmas_in_set(self):
        assert date(2026, 12, 25) in _FALLBACK_HOLIDAYS_2026

    def test_ganesh_chaturthi_in_set(self):
        assert date(2026, 9, 4) in _FALLBACK_HOLIDAYS_2026

    def test_non_holiday_not_in_set(self):
        assert date(2026, 6, 15) not in _FALLBACK_HOLIDAYS_2026

    def test_nse_holidays_merged_into_all(self):
        """All string-based holidays from market_hours should be in _ALL_HOLIDAYS."""
        for h_str in NSE_HOLIDAYS:
            d = date.fromisoformat(h_str)
            assert d in _ALL_HOLIDAYS, f"{h_str} missing from merged holidays"

    def test_all_holidays_superset(self):
        """_ALL_HOLIDAYS should contain all holidays from both sources."""
        assert _FALLBACK_HOLIDAYS_2026.issubset(_ALL_HOLIDAYS)


class TestIsMarketHoliday:
    def test_republic_day(self):
        assert is_market_holiday(date(2026, 1, 26)) is True

    def test_normal_weekday(self):
        assert is_market_holiday(date(2026, 6, 15)) is False

    def test_holi(self):
        assert is_market_holiday(date(2026, 3, 17)) is True


class TestIsMarketDay:
    def test_saturday_not_market_day(self):
        # 2026-01-03 is a Saturday
        assert is_market_day(date(2026, 1, 3)) is False

    def test_sunday_not_market_day(self):
        # 2026-01-04 is a Sunday
        assert is_market_day(date(2026, 1, 4)) is False

    def test_normal_monday(self):
        # 2026-01-05 is a Monday, not a holiday
        assert is_market_day(date(2026, 1, 5)) is True

    def test_holiday_on_weekday(self):
        # 2026-01-26 is Monday (Republic Day)
        assert is_market_day(date(2026, 1, 26)) is False

    def test_normal_trading_day(self):
        # 2026-06-15 is Monday, not holiday
        assert is_market_day(date(2026, 6, 15)) is True

    def test_mahavir_jayanti(self):
        # 2026-04-03 is Friday, Mahavir Jayanti
        assert is_market_day(date(2026, 4, 3)) is False

    def test_day_after_diwali(self):
        # Nov 10, 2026 is Balipratipada
        assert is_market_day(date(2026, 11, 10)) is False


class TestNSEHolidaysFormat:
    def test_all_strings_are_valid_dates(self):
        for h_str in NSE_HOLIDAYS:
            d = date.fromisoformat(h_str)
            assert d.year == 2026

    def test_holiday_count_reasonable(self):
        """NSE typically has 14-20 holidays per year."""
        assert 10 <= len(NSE_HOLIDAYS) <= 25

    def test_no_weekends_in_holidays(self):
        """Holidays should only list weekdays (weekends are already non-trading days)."""
        weekend_holidays = []
        for h_str in NSE_HOLIDAYS:
            d = date.fromisoformat(h_str)
            if d.weekday() >= 5:
                weekend_holidays.append(h_str)
        assert len(weekend_holidays) == 0, f"Weekend holidays are redundant: {weekend_holidays}"
