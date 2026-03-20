"""
Pure Python trading engine — zero Claude calls.
Calculates technical, fundamental, and sentiment scores using rule-based logic.
Signal (BUY/SELL/HOLD) is always determined by Python scoring rules.
"""
from utils.logger import get_logger
from data.fetcher import fetch_technical_indicators, fetch_live_price, fetch_fundamentals
from data.news import fetch_news, score_sentiment
from trading.risk_manager import calculate_stop_loss, calculate_target, calculate_position_size
from config import (
    DEFAULT_CAPITAL, MAX_LOSS_PER_TRADE,
    ENGINE_WEIGHT_TECHNICAL, ENGINE_WEIGHT_FUNDAMENTAL, ENGINE_WEIGHT_SENTIMENT,
)

log = get_logger(__name__)


class TradingEngine:
    """Pure Python scoring engine. Never calls Claude."""

    def analyze(self, ticker: str) -> dict:
        """Full analysis — tech + fundamentals + news + risk levels."""
        log.info(f"[Engine] Full analysis for {ticker}")

        # Fetch all data
        live = fetch_live_price(ticker)
        tech = fetch_technical_indicators(ticker)
        fund = fetch_fundamentals(ticker)

        company_name = ticker.replace(".NS", "").replace(".BO", "")
        if fund and fund.get("company_name"):
            company_name = fund["company_name"]

        # Fetch news + sentiment
        news_data = None
        sentiment_data = None
        try:
            news_data = fetch_news(company_name, ticker)
            sentiment_data = score_sentiment(news_data) if news_data else None
        except Exception as e:
            log.warning(f"[Engine] News fetch failed for {ticker}: {e}")

        # Calculate scores
        tech_score, tech_reasons = self._calculate_technical_score(tech)
        fund_score, fund_reasons = self._calculate_fundamental_score(fund)

        vol_ratio = tech.get("volume_ratio") if tech else None
        sent_score, sent_reasons = self._calculate_sentiment_score(sentiment_data, vol_ratio)

        total = self._calculate_total_score(tech_score, fund_score, sent_score)
        signal, confidence = self._determine_signal(total, tech_score)

        # Risk levels
        price = None
        if live:
            price = live.get("last_price")
        elif tech:
            price = tech.get("current_price")

        atr = tech.get("atr") if tech else None
        risk_levels = self._calculate_risk_levels(price, atr, signal)

        support, resistance = self._find_support_resistance(tech)

        return {
            "ticker": ticker,
            "company_name": company_name,
            "live_price": live,
            "signal": signal,
            "confidence": confidence,
            "total_score": round(total, 1),
            "technical_score": tech_score,
            "technical_reasons": tech_reasons,
            "fundamental_score": fund_score,
            "fundamental_reasons": fund_reasons,
            "sentiment_score": sent_score,
            "sentiment_reasons": sent_reasons,
            "news_sentiment": sentiment_data,
            "support": support,
            "resistance": resistance,
            "entry_price": risk_levels.get("entry_price"),
            "stop_loss": risk_levels.get("stop_loss"),
            "target_price": risk_levels.get("target_price"),
            "risk_reward_ratio": risk_levels.get("risk_reward_ratio"),
            "position_size_percent": risk_levels.get("position_size_percent"),
            "technicals_raw": tech,
            "fundamentals_raw": fund,
            "news_headlines": news_data,
        }

    def quick_scan(self, ticker: str) -> dict:
        """Lightweight scan — tech indicators + price only, skip fundamentals/news."""
        log.info(f"[Engine] Quick scan for {ticker}")

        tech = fetch_technical_indicators(ticker)
        if not tech:
            return {"ticker": ticker, "score": 0, "error": "No data"}

        tech_score, tech_reasons = self._calculate_technical_score(tech)

        # Use tech score alone for quick scan
        signal = "HOLD"
        if tech_score >= 7:
            signal = "BUY"
        elif tech_score <= 3:
            signal = "SELL"

        return {
            "ticker": ticker,
            "score": tech_score,
            "signal": signal,
            "current_price": tech.get("current_price"),
            "rsi": tech.get("rsi"),
            "macd_signal": "bullish" if (tech.get("macd_histogram") and tech["macd_histogram"] > 0) else "bearish" if tech.get("macd_histogram") is not None else "N/A",
            "trend": tech.get("price_vs_ma50", "N/A"),
            "volume_ratio": tech.get("volume_ratio"),
            "reasons": tech_reasons,
            "change_5d": tech.get("price_change_5d"),
        }

    def _calculate_technical_score(self, tech: dict | None) -> tuple[int, list[str]]:
        """Start at 5, apply rules, clamp 0-10."""
        if not tech:
            return 5, ["No technical data"]

        score = 5
        reasons = []

        # RSI
        rsi = tech.get("rsi")
        if rsi is not None:
            if rsi < 30:
                score += 3; reasons.append(f"RSI oversold ({rsi:.0f})")
            elif 30 <= rsi < 40:
                score += 1; reasons.append(f"RSI low ({rsi:.0f})")
            elif rsi > 70:
                score -= 3; reasons.append(f"RSI overbought ({rsi:.0f})")
            elif 60 <= rsi <= 70:
                score -= 1; reasons.append(f"RSI elevated ({rsi:.0f})")

        # MACD
        macd_hist = tech.get("macd_histogram")
        if macd_hist is not None:
            if macd_hist > 0:
                score += 2; reasons.append("MACD bullish")
            else:
                score -= 2; reasons.append("MACD bearish")

        # Volume
        vol_ratio = tech.get("volume_ratio")
        if vol_ratio is not None:
            if vol_ratio > 3:
                score += 2; reasons.append(f"Volume spike ({vol_ratio:.1f}x)")
            elif vol_ratio > 2:
                score += 1; reasons.append(f"High volume ({vol_ratio:.1f}x)")
            elif vol_ratio < 0.5:
                score -= 1; reasons.append("Low volume")

        # Bollinger Bands
        price = tech.get("current_price")
        bb_lower = tech.get("bb_lower")
        bb_upper = tech.get("bb_upper")
        if price is not None and bb_lower is not None and price < bb_lower:
            score += 2; reasons.append("Below lower BB")
        elif price is not None and bb_upper is not None and price > bb_upper:
            score -= 2; reasons.append("Above upper BB")

        # Moving averages
        above_ma50 = tech.get("price_vs_ma50") == "above"
        above_ma200 = tech.get("price_vs_ma200") == "above"
        below_ma50 = tech.get("price_vs_ma50") == "below"
        below_ma200 = tech.get("price_vs_ma200") == "below"

        if above_ma50 and above_ma200:
            score += 1; reasons.append("Above MA50 & MA200")
        elif below_ma50 and below_ma200:
            score -= 1; reasons.append("Below MA50 & MA200")

        return max(0, min(10, score)), reasons

    def _calculate_fundamental_score(self, fund: dict | None) -> tuple[int, list[str]]:
        """Start at 5, apply rules, clamp 0-10."""
        if not fund:
            return 5, ["No fundamental data"]

        score = 5
        reasons = []

        # P/E ratio
        pe = fund.get("pe_ratio")
        if pe is not None:
            if pe < 15:
                score += 3; reasons.append(f"Low P/E ({pe:.1f})")
            elif pe > 40:
                score -= 3; reasons.append(f"High P/E ({pe:.1f})")

        # Revenue growth (yfinance returns as decimal, e.g. 0.15 = 15%)
        rev_growth = fund.get("revenue_growth")
        if rev_growth is not None:
            pct = rev_growth * 100 if abs(rev_growth) < 5 else rev_growth  # Handle both formats
            if pct > 20:
                score += 2; reasons.append(f"Strong revenue growth ({pct:.0f}%)")
            elif pct > 10:
                score += 1; reasons.append(f"Good revenue growth ({pct:.0f}%)")
            elif pct < 0:
                score -= 2; reasons.append(f"Revenue declining ({pct:.0f}%)")

        # Debt/Equity (yfinance returns as %, e.g. 150 = 150%)
        de = fund.get("debt_to_equity")
        if de is not None:
            if de < 50:
                score += 2; reasons.append(f"Low debt (D/E: {de:.0f}%)")
            elif de < 100:
                score += 1; reasons.append(f"Moderate debt (D/E: {de:.0f}%)")
            elif de > 200:
                score -= 2; reasons.append(f"High debt (D/E: {de:.0f}%)")

        # ROE (yfinance returns as decimal, e.g. 0.20 = 20%)
        roe = fund.get("roe")
        if roe is not None:
            if roe > 0.20:
                score += 2; reasons.append(f"Excellent ROE ({roe*100:.0f}%)")
            elif roe > 0.15:
                score += 1; reasons.append(f"Good ROE ({roe*100:.0f}%)")
            elif roe < 0.05:
                score -= 2; reasons.append(f"Weak ROE ({roe*100:.0f}%)")

        return max(0, min(10, score)), reasons

    def _calculate_sentiment_score(self, news_sentiment: dict | None, vol_ratio: float | None) -> tuple[int, list[str]]:
        """Start at 5, apply rules, clamp 0-10. News score is -1 to +1."""
        if not news_sentiment or not news_sentiment.get("data_available"):
            return 5, ["No news data"]

        score = 5
        reasons = []

        news_score = news_sentiment.get("score", 0)
        if news_score > 0.3:
            score += 3; reasons.append(f"Strong positive sentiment ({news_score:+.2f})")
        elif news_score > 0.1:
            score += 1; reasons.append(f"Mild positive sentiment ({news_score:+.2f})")
        elif news_score < -0.3:
            score -= 3; reasons.append(f"Strong negative sentiment ({news_score:+.2f})")
        elif news_score < -0.1:
            score -= 1; reasons.append(f"Mild negative sentiment ({news_score:+.2f})")

        # Volume confirmation
        if vol_ratio is not None and vol_ratio > 2 and news_score > 0:
            score += 1; reasons.append("Volume confirms positive sentiment")
        elif vol_ratio is not None and vol_ratio > 2 and news_score < 0:
            score -= 1; reasons.append("Volume confirms negative sentiment")

        pos = news_sentiment.get("positive", 0)
        neg = news_sentiment.get("negative", 0)
        total = news_sentiment.get("total", 0)
        if total > 0:
            reasons.append(f"{pos} positive, {neg} negative out of {total} articles")

        return max(0, min(10, score)), reasons

    def _calculate_total_score(self, tech: int, fund: int, sent: int) -> float:
        """Weighted average: tech*0.5 + fund*0.3 + sent*0.2."""
        return tech * ENGINE_WEIGHT_TECHNICAL + fund * ENGINE_WEIGHT_FUNDAMENTAL + sent * ENGINE_WEIGHT_SENTIMENT

    def _determine_signal(self, total: float, tech_score: int) -> tuple[str, int]:
        """
        Signal + confidence (1-10) from scores.
        BUY: total>=7 AND tech>=6
        SELL: total<=3 AND tech<=4
        Else: HOLD
        """
        if total >= 7 and tech_score >= 6:
            signal = "BUY"
        elif total <= 3 and tech_score <= 4:
            signal = "SELL"
        else:
            signal = "HOLD"

        # Confidence as int 1-10 based on distance from neutral (5)
        distance = abs(total - 5)  # 0 to 5
        confidence = min(10, max(1, round(distance * 2)))

        return signal, confidence

    def _calculate_risk_levels(self, price: float | None, atr: float | None, direction: str) -> dict:
        """Delegates to trading.risk_manager for stop loss, target, position sizing."""
        if not price or price <= 0:
            return {}

        sl_data = calculate_stop_loss(price, direction=direction, atr=atr)
        stop = sl_data.get("recommended_stop")
        if not stop:
            return {"entry_price": round(price, 2)}

        target_data = calculate_target(price, stop, risk_reward=2.0)
        target = target_data.get("target_price")

        pos_data = calculate_position_size(DEFAULT_CAPITAL, MAX_LOSS_PER_TRADE, price, stop)
        pos_pct = pos_data.get("position_percent_of_capital")

        rr = target_data.get("risk_reward_ratio")

        return {
            "entry_price": round(price, 2),
            "stop_loss": round(stop, 2) if stop else None,
            "target_price": round(target, 2) if target else None,
            "risk_reward_ratio": rr,
            "position_size_percent": round(pos_pct, 1) if pos_pct else None,
        }

    def _find_support_resistance(self, tech: dict | None) -> tuple[float | None, float | None]:
        """Derive support/resistance from MAs + BB bands."""
        if not tech:
            return None, None

        # Support candidates: lower BB, MA50 (if below price), MA200 (if below price)
        price = tech.get("current_price")
        if not price:
            return None, None

        support_candidates = []
        resistance_candidates = []

        bb_lower = tech.get("bb_lower")
        bb_upper = tech.get("bb_upper")
        ma50 = tech.get("ma50")
        ma200 = tech.get("ma200")

        for level in [bb_lower, bb_upper, ma50, ma200]:
            if level is not None:
                if level < price:
                    support_candidates.append(level)
                else:
                    resistance_candidates.append(level)

        # Deduplicate
        support_candidates = sorted(set(support_candidates), reverse=True)
        resistance_candidates = sorted(set(resistance_candidates))

        support = round(support_candidates[0], 2) if support_candidates else None
        resistance = round(resistance_candidates[0], 2) if resistance_candidates else None

        return support, resistance
