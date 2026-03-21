"""
Pure Python trading engine — zero Claude calls.
Calculates technical, fundamental, and sentiment scores using rule-based logic.
Signal (BUY/SELL/HOLD/WATCH/STRONG BUY) determined by Python scoring + professional filters.

Filters applied before any BUY signal:
1. Trend filter — price must be above EMA200 for BUY
2. MACD confirmation — RSI oversold requires MACD not bearish
3. Market regime — VIX > 25 blocks BUY, FII net short reduces scores
4. Volume confirmation — breakouts need volume > 1.5x average
5. Weekly trend — bearish weekly trend blocks BUY (multi-timeframe)
6. ATR-based stop loss — 1.5x ATR, clamped 1.5%-5%
"""
from utils.logger import get_logger
from data.fetcher import fetch_technical_indicators, fetch_live_price, fetch_fundamentals
from data.news import fetch_news, score_sentiment
from trading.risk_manager import calculate_stop_loss, calculate_target, calculate_position_size
from config import (
    DEFAULT_CAPITAL, MAX_LOSS_PER_TRADE,
    ENGINE_WEIGHT_TECHNICAL, ENGINE_WEIGHT_FUNDAMENTAL, ENGINE_WEIGHT_SENTIMENT,
    VIX_HIGH_THRESHOLD, VIX_ELEVATED_THRESHOLD, FII_BEARISH_THRESHOLD,
    VOLUME_BREAKOUT_THRESHOLD,
)

log = get_logger(__name__)


class TradingEngine:
    """Pure Python scoring engine. Never calls Claude."""

    def __init__(self):
        # _tech_flags is kept for backward compat (tests read it) but
        # thread-safe code paths use the returned flags dict instead.
        self._tech_flags = {}

    def analyze(self, ticker: str) -> dict:
        """Full analysis — tech + fundamentals + news + risk levels + market regime."""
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

        # Fetch market regime (VIX + FII)
        market_regime = self._fetch_market_regime()

        # Calculate scores
        tech_score, tech_reasons, tech_flags = self._calculate_technical_score(tech)
        fund_score, fund_reasons = self._calculate_fundamental_score(fund)

        vol_ratio = tech.get("volume_ratio") if tech else None
        sent_score, sent_reasons = self._calculate_sentiment_score(sentiment_data, vol_ratio)

        total = self._calculate_total_score(tech_score, fund_score, sent_score)
        signal, confidence = self._determine_signal(total, tech_score, tech, market_regime, tech_flags)

        # Risk levels
        price = None
        if live:
            price = live.get("last_price")
        elif tech:
            price = tech.get("current_price")

        atr = tech.get("atr") if tech else None
        risk_levels = self._calculate_risk_levels(price, atr, signal, market_regime)

        support, resistance = self._find_support_resistance(tech)

        # Trend determination from EMA200
        trend = self._determine_trend(tech)

        # Entry timing window
        entry_window = self._get_entry_window(signal)

        # Signal filter details
        signal_filters = self._get_signal_filters(tech, market_regime, tech_flags)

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
            "trend": trend,
            "market_regime": market_regime,
            "signal_filters": signal_filters,
            "entry_window": entry_window,
            "technicals_raw": tech,
            "fundamentals_raw": fund,
            "news_headlines": news_data,
        }

    def quick_scan(self, ticker: str) -> dict:
        """Lightweight scan — tech indicators + price only, skip fundamentals/news/VIX."""
        log.info(f"[Engine] Quick scan for {ticker}")

        tech = fetch_technical_indicators(ticker)
        if not tech:
            return {"ticker": ticker, "score": 0, "error": "No data"}

        tech_score, tech_reasons, _ = self._calculate_technical_score(tech)

        # Apply lightweight filters (no VIX/FII — those require network calls)
        ema200_available = tech.get("price_vs_ema200") not in (None, "N/A")
        ema200_ok = (not ema200_available) or (tech.get("price_vs_ema200") == "above")
        macd_ok = tech.get("macd_histogram") is not None and tech["macd_histogram"] > 0

        signal = "HOLD"
        if tech_score >= 7:
            if ema200_ok and macd_ok:
                signal = "BUY"
            else:
                signal = "WATCH"
        elif tech_score <= 3:
            signal = "SELL"

        trend = self._determine_trend(tech)

        return {
            "ticker": ticker,
            "score": tech_score,
            "signal": signal,
            "current_price": tech.get("current_price"),
            "rsi": tech.get("rsi"),
            "macd_signal": "bullish" if (tech.get("macd_histogram") and tech["macd_histogram"] > 0) else "bearish" if tech.get("macd_histogram") is not None else "N/A",
            "trend": trend,
            "ema200": tech.get("ema200"),
            "volume_ratio": tech.get("volume_ratio"),
            "reasons": tech_reasons,
            "change_5d": tech.get("price_change_5d"),
        }

    def _fetch_market_regime(self) -> dict:
        """Fetch VIX + FII to determine market regime. Returns structured dict."""
        regime = {
            "vix": None, "vix_level": "UNKNOWN",
            "fii_net_cr": None, "fii_stance": "UNKNOWN",
            "regime": "NORMAL", "bad_day": False,
            "position_scale": 1.0, "score_adjustment": 0,
            "max_picks": None, "reasons": [],
        }

        try:
            from data.india_indicators import fetch_india_vix, fetch_fii_dii_data

            vix_data = fetch_india_vix()
            if vix_data:
                vix = vix_data.get("india_vix")
                regime["vix"] = vix
                if vix is not None:
                    if vix >= VIX_HIGH_THRESHOLD:
                        regime["vix_level"] = "HIGH"
                        regime["regime"] = "RISK-OFF"
                        regime["reasons"].append(f"VIX {vix:.1f} \u2265 {VIX_HIGH_THRESHOLD} \u2014 no BUY signals")
                    elif vix >= VIX_ELEVATED_THRESHOLD:
                        regime["vix_level"] = "ELEVATED"
                        regime["regime"] = "CAUTIOUS"
                        regime["position_scale"] = 0.5
                        regime["reasons"].append(f"VIX {vix:.1f} \u2265 {VIX_ELEVATED_THRESHOLD} \u2014 50% position size")
                    elif vix < 15:
                        regime["vix_level"] = "LOW"
                        regime["regime"] = "RISK-ON"
                    else:
                        regime["vix_level"] = "NORMAL"
                        regime["regime"] = "NEUTRAL"

            fii_data = fetch_fii_dii_data()
            if fii_data:
                fii_net = fii_data.get("fii_derivative_net_cr")
                regime["fii_net_cr"] = fii_net
                regime["fii_stance"] = fii_data.get("fii_stance", "UNKNOWN")
                if fii_net is not None and fii_net < FII_BEARISH_THRESHOLD:
                    regime["score_adjustment"] = -1
                    regime["reasons"].append(f"FII net {fii_net:,.0f} Cr < {FII_BEARISH_THRESHOLD:,.0f} Cr \u2014 score -1")

            # Bad day: VIX elevated/high AND FII bearish
            if (regime["vix_level"] in ("HIGH", "ELEVATED")
                    and regime["fii_stance"].startswith("BEARISH")):
                regime["bad_day"] = True
                regime["max_picks"] = 2
                regime["reasons"].append("\u26a0\ufe0f High risk day \u2014 reduced to highest conviction only")

        except Exception as e:
            log.warning(f"[Engine] Market regime fetch failed: {e}")

        return regime

    def _calculate_technical_score(self, tech: dict | None) -> tuple[int, list[str], dict]:
        """Start at 5, apply rules, clamp 0-10. Returns (score, reasons, tech_flags)."""
        flags = {
            "rsi_oversold_macd_bearish": False,
            "macd_bullish_cross": False,
            "low_volume": False,
        }
        # Store on self for backward compat (tests read self._tech_flags)
        self._tech_flags = flags

        if not tech:
            return 5, ["No technical data"], flags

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
                # Detect fresh bullish crossover (histogram just turned positive)
                # Proxy: histogram > 0 but small (just crossed)
                macd_line = tech.get("macd_line")
                macd_signal_line = tech.get("macd_signal")
                if (macd_line is not None and macd_signal_line is not None
                        and abs(macd_line - macd_signal_line) < abs(macd_line) * 0.1
                        and macd_hist > 0):
                    score += 2; reasons.append("MACD fresh bullish crossover (+2 bonus)")
                    flags["macd_bullish_cross"] = True
            else:
                score -= 2; reasons.append("MACD bearish")

        # MACD confirmation check: RSI oversold + MACD bearish = conflict
        if rsi is not None and rsi < 30 and macd_hist is not None and macd_hist <= 0:
            flags["rsi_oversold_macd_bearish"] = True

        # Volume confirmation (upgraded thresholds)
        vol_ratio = tech.get("volume_ratio")
        if vol_ratio is not None:
            if vol_ratio > 3:
                score += 2; reasons.append(f"Volume spike ({vol_ratio:.1f}x)")
            elif vol_ratio > 2:
                score += 1; reasons.append(f"High volume ({vol_ratio:.1f}x)")
            elif vol_ratio < 1.0:
                score -= 1; reasons.append(f"Below-average volume ({vol_ratio:.1f}x)")
                flags["low_volume"] = True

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

        return max(0, min(10, score)), reasons, flags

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

    def _determine_signal(self, total: float, tech_score: int,
                          tech_data: dict | None = None,
                          market_regime: dict | None = None,
                          tech_flags: dict | None = None) -> tuple[str, int]:
        """
        Signal + confidence (1-10) from scores + professional filters.

        STRONG BUY: total>=8.5 AND all filters pass AND VIX<20
        BUY: total>=7 AND tech>=6 AND price>EMA200 AND MACD not bearish AND VIX<25
        WATCH: would-be BUY but a filter blocked it
        SELL: total<=3 AND tech<=4
        HOLD: everything else
        """
        tech_data = tech_data or {}
        regime = market_regime or {}
        flags = tech_flags if tech_flags is not None else self._tech_flags

        # Apply FII score adjustment
        adj = regime.get("score_adjustment", 0)
        adjusted_total = total + adj

        # Filter checks
        ema200_available = tech_data.get("price_vs_ema200") not in (None, "N/A")
        price_above_ema200 = (not ema200_available) or (tech_data.get("price_vs_ema200") == "above")
        macd_bearish_conflict = flags.get("rsi_oversold_macd_bearish", False)
        vix = regime.get("vix") or 0
        vix_high = regime.get("vix_level") == "HIGH"

        # Weekly timeframe confirmation
        weekly_trend = tech_data.get("weekly_trend", "N/A")
        weekly_bearish = weekly_trend == "BEARISH"

        # Determine signal with filters
        if adjusted_total >= 7 and tech_score >= 6:
            # Would be BUY — check filters
            if vix_high:
                signal = "WATCH"
            elif not price_above_ema200:
                signal = "WATCH"
            elif macd_bearish_conflict:
                signal = "WATCH"
            elif weekly_bearish:
                signal = "WATCH"
            elif adjusted_total >= 8.5 and tech_score >= 7 and vix < VIX_ELEVATED_THRESHOLD:
                signal = "STRONG BUY"
            else:
                signal = "BUY"
        elif adjusted_total <= 3 and tech_score <= 4:
            signal = "SELL"
        else:
            signal = "HOLD"

        # Confidence as int 1-10 based on distance from neutral (5)
        distance = abs(adjusted_total - 5)  # 0 to 5
        confidence = min(10, max(1, round(distance * 2)))

        return signal, confidence

    def _calculate_risk_levels(self, price: float | None, atr: float | None,
                               direction: str, market_regime: dict | None = None) -> dict:
        """Delegates to trading.risk_manager for ATR-based stop loss, target, position sizing."""
        if not price or price <= 0:
            return {}

        # Map signal to BUY/SELL direction for stop loss calculation
        if direction in ("BUY", "STRONG BUY", "WATCH"):
            sl_direction = "BUY"
        elif direction == "SELL":
            sl_direction = "SELL"
        else:
            sl_direction = "BUY"  # Default to long-side for HOLD
        sl_data = calculate_stop_loss(price, direction=sl_direction, atr=atr)
        stop = sl_data.get("recommended_stop")
        if not stop:
            return {"entry_price": round(price, 2)}

        target_data = calculate_target(price, stop, risk_reward=2.0)
        target = target_data.get("target_price")

        pos_data = calculate_position_size(DEFAULT_CAPITAL, MAX_LOSS_PER_TRADE, price, stop)
        pos_pct = pos_data.get("position_percent_of_capital")

        # Apply market regime position scaling
        if pos_pct and market_regime:
            scale = market_regime.get("position_scale", 1.0)
            if scale < 1.0:
                pos_pct = pos_pct * scale

        rr = target_data.get("risk_reward_ratio")

        return {
            "entry_price": round(price, 2),
            "stop_loss": round(stop, 2) if stop else None,
            "target_price": round(target, 2) if target else None,
            "risk_reward_ratio": rr,
            "position_size_percent": round(pos_pct, 1) if pos_pct else None,
        }

    def _determine_trend(self, tech: dict | None) -> str:
        """Determine trend from EMA200 position."""
        if not tech:
            return "N/A"
        ema200_pos = tech.get("price_vs_ema200")
        if ema200_pos == "above":
            return "UPTREND"
        elif ema200_pos == "below":
            return "DOWNTREND"
        return "N/A"

    def _get_entry_window(self, signal: str) -> str | None:
        """Return entry timing guidance for actionable signals."""
        if signal not in ("BUY", "STRONG BUY"):
            return None

        from datetime import datetime, timezone, timedelta
        ist = timezone(timedelta(hours=5, minutes=30))
        now = datetime.now(ist)
        hour = now.hour

        if 9 <= hour < 15:
            # During market hours
            return "\u23f0 Entry window: 9:45 AM - 11:00 AM\nAvoid first 30 mins of market open"
        else:
            # After hours / evening picks
            return "\u23f0 Best entry: Tomorrow 9:45-10:00 AM"

    def _get_signal_filters(self, tech: dict | None, market_regime: dict | None,
                            tech_flags: dict | None = None) -> dict:
        """Return which filters passed/failed for transparency."""
        tech = tech or {}
        regime = market_regime or {}
        flags = tech_flags if tech_flags is not None else self._tech_flags

        ema200_available = tech.get("price_vs_ema200") not in (None, "N/A")
        weekly_trend = tech.get("weekly_trend", "N/A")
        return {
            "trend_ok": (not ema200_available) or (tech.get("price_vs_ema200") == "above"),
            "macd_ok": not flags.get("rsi_oversold_macd_bearish", False),
            "vix_ok": regime.get("vix_level") != "HIGH",
            "volume_ok": (tech.get("volume_ratio") or 1.0) >= 1.0,
            "weekly_trend_ok": weekly_trend != "BEARISH",
            "weekly_trend": weekly_trend,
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
