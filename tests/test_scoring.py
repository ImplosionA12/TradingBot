"""
Tests for the stock discovery scoring algorithm.
Covers sentiment normalization, volume scoring, momentum scoring, and composite.
"""
import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# --- Sentiment score normalization (raw -10..+10 → 0..1) ---

def normalize_sentiment(raw: float) -> float:
    """Mirrors stock_discovery.py sentiment normalization."""
    raw = max(-10, min(10, raw))
    return (raw + 10) / 20.0


class TestSentimentNormalization:
    def test_max_positive(self):
        assert normalize_sentiment(10) == 1.0

    def test_max_negative(self):
        assert normalize_sentiment(-10) == 0.0

    def test_neutral(self):
        assert normalize_sentiment(0) == 0.5

    def test_clamp_above_10(self):
        assert normalize_sentiment(15) == 1.0

    def test_clamp_below_neg10(self):
        assert normalize_sentiment(-20) == 0.0

    def test_moderate_positive(self):
        assert normalize_sentiment(5) == 0.75

    def test_moderate_negative(self):
        assert normalize_sentiment(-5) == 0.25


# --- Volume score normalization (1x=0, 3x+=1) ---

def normalize_volume(vol_ratio: float) -> float:
    """Mirrors stock_discovery.py volume scoring."""
    return min(max((vol_ratio - 1.0) / 2.0, 0), 1.0)


class TestVolumeScoring:
    def test_normal_volume(self):
        """1x average → score 0."""
        assert normalize_volume(1.0) == 0.0

    def test_double_volume(self):
        """2x average → score 0.5."""
        assert normalize_volume(2.0) == 0.5

    def test_triple_volume(self):
        """3x average → score 1.0 (capped)."""
        assert normalize_volume(3.0) == 1.0

    def test_extreme_volume(self):
        """10x average → still capped at 1.0."""
        assert normalize_volume(10.0) == 1.0

    def test_below_average(self):
        """0.5x average → clamped to 0."""
        assert normalize_volume(0.5) == 0.0

    def test_zero_volume(self):
        assert normalize_volume(0.0) == 0.0

    def test_slight_above(self):
        assert normalize_volume(1.5) == 0.25


# --- Momentum scoring (RSI + MACD + MA position) ---

def calc_momentum_score(rsi=None, macd_histogram=None, price_vs_ma50=None) -> float:
    """Mirrors stock_discovery.py momentum scoring logic."""
    score = 0.0
    if rsi is not None:
        if 30 <= rsi <= 60:
            score += 0.6   # sweet spot
        elif rsi < 30:
            score += 0.8   # oversold bounce
        else:
            score += 0.2   # overbought
    if macd_histogram is not None and macd_histogram > 0:
        score += 0.5
    if price_vs_ma50 == "above":
        score += 0.4
    return min(score / 1.7, 1.0)  # normalized to 0-1


class TestMomentumScoring:
    def test_perfect_momentum(self):
        """RSI sweet spot + MACD bullish + above MA50."""
        score = calc_momentum_score(rsi=45, macd_histogram=0.5, price_vs_ma50="above")
        assert round(score, 4) == round((0.6 + 0.5 + 0.4) / 1.7, 4)

    def test_oversold_bounce(self):
        """RSI oversold = highest RSI score."""
        score = calc_momentum_score(rsi=25)
        assert round(score, 4) == round(0.8 / 1.7, 4)

    def test_overbought(self):
        score = calc_momentum_score(rsi=75)
        assert round(score, 4) == round(0.2 / 1.7, 4)

    def test_no_indicators(self):
        score = calc_momentum_score()
        assert score == 0.0

    def test_macd_only(self):
        score = calc_momentum_score(macd_histogram=0.1)
        assert round(score, 4) == round(0.5 / 1.7, 4)

    def test_max_capped_at_1(self):
        """Even with all max values, should not exceed 1.0."""
        score = calc_momentum_score(rsi=25, macd_histogram=1.0, price_vs_ma50="above")
        assert score <= 1.0

    def test_negative_macd(self):
        """Negative MACD should not add to score."""
        score = calc_momentum_score(rsi=50, macd_histogram=-0.5)
        assert round(score, 4) == round(0.6 / 1.7, 4)


# --- Composite score (0.4 * news + 0.3 * volume + 0.3 * momentum) ---

def calc_composite(news_score: float, volume_score: float, tech_score: float) -> float:
    return round(news_score * 0.4 + volume_score * 0.3 + tech_score * 0.3, 3)


class TestCompositeScore:
    def test_all_max(self):
        assert calc_composite(1.0, 1.0, 1.0) == 1.0

    def test_all_zero(self):
        assert calc_composite(0.0, 0.0, 0.0) == 0.0

    def test_news_only(self):
        assert calc_composite(1.0, 0.0, 0.0) == 0.4

    def test_volume_only(self):
        assert calc_composite(0.0, 1.0, 0.0) == 0.3

    def test_tech_only(self):
        assert calc_composite(0.0, 0.0, 1.0) == 0.3

    def test_balanced_medium(self):
        assert calc_composite(0.5, 0.5, 0.5) == 0.5

    def test_weights_sum_to_1(self):
        """Verify weight correctness: 0.4 + 0.3 + 0.3 = 1.0."""
        assert 0.4 + 0.3 + 0.3 == pytest.approx(1.0)


# --- Engine scoring weights (0.5 * tech + 0.3 * fund + 0.2 * sent) ---

class TestEngineWeights:
    """Test the Python engine's weighted scoring."""

    def test_engine_weights_sum_to_1(self):
        from config import ENGINE_WEIGHT_TECHNICAL, ENGINE_WEIGHT_FUNDAMENTAL, ENGINE_WEIGHT_SENTIMENT
        total = ENGINE_WEIGHT_TECHNICAL + ENGINE_WEIGHT_FUNDAMENTAL + ENGINE_WEIGHT_SENTIMENT
        assert total == pytest.approx(1.0)

    def test_engine_total_score_calculation(self):
        from agents.python_engine import TradingEngine
        engine = TradingEngine()
        total = engine._calculate_total_score(10, 10, 10)
        assert total == pytest.approx(10.0)

    def test_engine_total_all_zero(self):
        from agents.python_engine import TradingEngine
        engine = TradingEngine()
        total = engine._calculate_total_score(0, 0, 0)
        assert total == pytest.approx(0.0)

    def test_engine_tech_dominates(self):
        from agents.python_engine import TradingEngine
        engine = TradingEngine()
        total = engine._calculate_total_score(10, 0, 0)
        assert total == pytest.approx(5.0)  # 0.5 * 10

    def test_engine_fund_weight(self):
        from agents.python_engine import TradingEngine
        engine = TradingEngine()
        total = engine._calculate_total_score(0, 10, 0)
        assert total == pytest.approx(3.0)  # 0.3 * 10

    def test_engine_sent_weight(self):
        from agents.python_engine import TradingEngine
        engine = TradingEngine()
        total = engine._calculate_total_score(0, 0, 10)
        assert total == pytest.approx(2.0)  # 0.2 * 10
