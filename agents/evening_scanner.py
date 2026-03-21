"""
Evening Scanner — runs at 8 PM IST to find tomorrow's best picks.

Scans ~500 stocks across 4 setups:
1. Oversold Bounce: RSI < 35, above 200MA, volume spike, strong fundamentals
2. Breakout: Near resistance, rising volume, MACD about to cross bullish
3. News Catalysts: Stocks mentioned positively in recent market news (Claude-extracted)
4. Sector Momentum: Strongest sectors today, FII sector buying

Picks top 5 across all setups, runs full 5-agent analysis on each.
"""
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from utils.logger import get_logger

log = get_logger(__name__)

_executor = ThreadPoolExecutor(max_workers=10)


def _scan_stock(ticker: str) -> dict | None:
    """
    Scan a single stock for all setup types.
    Returns enriched scan result with setup tags, or None if no data.
    """
    from data.fetcher import fetch_technical_indicators, fetch_fundamentals
    from agents.python_engine import TradingEngine

    try:
        engine = TradingEngine()
        tech = fetch_technical_indicators(ticker)
        if not tech:
            return None

        # Calculate scores
        tech_score, tech_reasons, _ = engine._calculate_technical_score(tech)
        fund = fetch_fundamentals(ticker)
        fund_score, fund_reasons = engine._calculate_fundamental_score(fund)

        result = {
            "ticker": ticker,
            "tech_score": tech_score,
            "fund_score": fund_score,
            "tech_reasons": tech_reasons,
            "fund_reasons": fund_reasons,
            "current_price": tech.get("current_price"),
            "rsi": tech.get("rsi"),
            "ma200": tech.get("ma200"),
            "ma50": tech.get("ma50"),
            "price_vs_ma200": tech.get("price_vs_ma200"),
            "price_vs_ma50": tech.get("price_vs_ma50"),
            "volume_ratio": tech.get("volume_ratio"),
            "macd_histogram": tech.get("macd_histogram"),
            "macd_line": tech.get("macd_line"),
            "macd_signal": tech.get("macd_signal"),
            "bb_lower": tech.get("bb_lower"),
            "bb_upper": tech.get("bb_upper"),
            "atr": tech.get("atr"),
            "price_change_5d": tech.get("price_change_5d"),
            "high_period": tech.get("high_period"),
            "low_period": tech.get("low_period"),
            "pct_from_period_high": tech.get("pct_from_period_high"),
            "setups": [],
            "setup_score": 0,
            "company_name": fund.get("company_name", ticker.replace(".NS", "")) if fund else ticker.replace(".NS", ""),
            "pe_ratio": fund.get("pe_ratio") if fund else None,
            "roe": fund.get("roe") if fund else None,
            "debt_to_equity": fund.get("debt_to_equity") if fund else None,
            "revenue_growth": fund.get("revenue_growth") if fund else None,
        }

        # --- Setup 1: Oversold Bounce ---
        _check_oversold_bounce(result)

        # --- Setup 2: Breakout ---
        _check_breakout(result)

        # --- Setup 3: News Catalyst (if news data provided via _news_catalysts) ---
        _check_news_catalyst(result)

        # Total setup score = sum of individual setup scores + base tech/fund
        result["total_score"] = result["setup_score"] + (tech_score * 0.3) + (fund_score * 0.2)

        return result

    except Exception as e:
        log.warning(f"[Scanner] Error scanning {ticker}: {e}")
        return None


def _check_oversold_bounce(result: dict):
    """
    Setup 1: Oversold Bounce
    - RSI < 35 at close
    - Stock above 200 MA (still in uptrend)
    - Volume spike (accumulation)
    - Fundamentals score > 6/10
    """
    rsi = result.get("rsi")
    price_vs_ma200 = result.get("price_vs_ma200")
    volume_ratio = result.get("volume_ratio")
    fund_score = result.get("fund_score", 0)

    if rsi is None or rsi >= 35:
        return
    if price_vs_ma200 != "above":
        return

    score = 0
    reasons = []

    # RSI oversold — the lower the better
    if rsi < 25:
        score += 4
        reasons.append(f"RSI deeply oversold ({rsi:.0f})")
    elif rsi < 30:
        score += 3
        reasons.append(f"RSI oversold ({rsi:.0f})")
    else:
        score += 2
        reasons.append(f"RSI low ({rsi:.0f})")

    # Volume spike = accumulation
    if volume_ratio and volume_ratio > 1.5:
        score += 2
        reasons.append(f"Volume spike ({volume_ratio:.1f}x avg)")
    elif volume_ratio and volume_ratio > 1.2:
        score += 1
        reasons.append(f"Above-avg volume ({volume_ratio:.1f}x)")

    # Strong fundamentals
    if fund_score >= 7:
        score += 2
        reasons.append(f"Strong fundamentals ({fund_score}/10)")
    elif fund_score >= 6:
        score += 1
        reasons.append(f"Good fundamentals ({fund_score}/10)")
    else:
        return  # Fundamentals too weak for this setup

    # Above 200 MA confirms uptrend
    reasons.append("Above 200 MA (uptrend intact)")

    result["setups"].append({
        "type": "OVERSOLD_BOUNCE",
        "label": "Oversold Bounce",
        "score": score,
        "reasons": reasons,
    })
    result["setup_score"] += score


def _check_breakout(result: dict):
    """
    Setup 2: Breakout candidate
    - Price near resistance (within 3% of period high or BB upper)
    - Volume increasing
    - MACD about to cross bullish or just crossed
    - Decent fundamentals
    """
    price = result.get("current_price")
    high = result.get("high_period")
    bb_upper = result.get("bb_upper")
    volume_ratio = result.get("volume_ratio")
    macd_hist = result.get("macd_histogram")
    macd_line = result.get("macd_line")
    macd_sig = result.get("macd_signal")
    fund_score = result.get("fund_score", 0)

    if not price or not high:
        return
    if fund_score < 5:
        return

    score = 0
    reasons = []

    # Near resistance — within 3% of period high
    pct_from_high = result.get("pct_from_period_high")
    near_high = pct_from_high is not None and pct_from_high > -3
    near_bb = bb_upper is not None and price > bb_upper * 0.97

    if not near_high and not near_bb:
        return

    if near_high:
        score += 3
        reasons.append(f"Near period high ({pct_from_high:+.1f}%)")
    if near_bb:
        score += 1
        reasons.append("Near Bollinger upper band")

    # Volume confirmation
    if volume_ratio and volume_ratio > 1.3:
        score += 2
        reasons.append(f"Strong volume ({volume_ratio:.1f}x avg)")
    elif volume_ratio and volume_ratio > 1.0:
        score += 1
        reasons.append(f"Volume confirming ({volume_ratio:.1f}x)")
    else:
        return  # No volume = fake breakout risk

    # MACD bullish or about to cross
    if macd_hist is not None and macd_line is not None and macd_sig is not None:
        if macd_hist > 0:
            score += 2
            reasons.append("MACD bullish")
        elif macd_line > macd_sig * 0.99:  # Very close to crossing
            score += 1
            reasons.append("MACD about to cross bullish")

    result["setups"].append({
        "type": "BREAKOUT",
        "label": "Breakout Setup",
        "score": score,
        "reasons": reasons,
    })
    result["setup_score"] += score


# Module-level cache: populated once per evening scan, consumed by _check_news_catalyst
_news_catalysts: dict[str, dict] = {}  # ticker -> {sentiment_score, catalyst, headline, mention_count}


def _fetch_news_catalysts() -> dict[str, dict]:
    """
    Setup 3: Fetch market news, extract stock mentions with sentiment.
    Returns dict of ticker -> catalyst data.
    """
    try:
        from data.news import fetch_market_news, extract_stock_mentions

        articles = fetch_market_news(max_articles=20)
        if not articles:
            log.info("[Evening Scan] No market news found for catalyst detection")
            return {}

        mentions = extract_stock_mentions(articles)
        if not mentions:
            log.info("[Evening Scan] No stock mentions extracted from news")
            return {}

        catalysts = {}
        for m in mentions:
            ticker = m.get("ticker", "")
            if not ticker:
                continue
            catalysts[ticker] = {
                "sentiment_score": m.get("sentiment_score", 0),
                "catalyst": m.get("catalyst", "News mention"),
                "headline": m.get("headline", ""),
                "mention_count": m.get("mention_count", 1),
            }

        log.info(f"[Evening Scan] Found news catalysts for {len(catalysts)} stocks")
        return catalysts
    except Exception as e:
        log.warning(f"[Evening Scan] News catalyst fetch failed: {e}")
        return {}


def _check_news_catalyst(result: dict):
    """
    Setup 3: News Catalyst
    - Stock mentioned in recent market news
    - Positive sentiment from Claude extraction
    - Multiple mentions = stronger signal
    - Must have decent technicals (tech_score >= 5) to avoid value traps
    """
    ticker = result.get("ticker", "")
    catalyst_data = _news_catalysts.get(ticker)
    if not catalyst_data:
        return

    sentiment = catalyst_data.get("sentiment_score", 0)
    mention_count = catalyst_data.get("mention_count", 1)
    catalyst = catalyst_data.get("catalyst", "News mention")
    tech_score = result.get("tech_score", 0)

    # Only flag positive catalysts with decent technicals
    if sentiment <= 0 or tech_score < 5:
        return

    score = 0
    reasons = []

    # Sentiment strength
    if sentiment >= 7:
        score += 4
        reasons.append(f"Strong positive catalyst ({sentiment:+d}): {catalyst}")
    elif sentiment >= 4:
        score += 3
        reasons.append(f"Positive catalyst ({sentiment:+d}): {catalyst}")
    else:
        score += 2
        reasons.append(f"Mild positive catalyst ({sentiment:+d}): {catalyst}")

    # Multiple mentions = more attention
    if mention_count >= 3:
        score += 2
        reasons.append(f"High news coverage ({mention_count} mentions)")
    elif mention_count >= 2:
        score += 1
        reasons.append(f"Multiple mentions ({mention_count})")

    result["setups"].append({
        "type": "NEWS_CATALYST",
        "label": "News Catalyst",
        "score": score,
        "reasons": reasons,
    })
    result["setup_score"] += score


def _get_sector_momentum() -> dict:
    """
    Setup 4: Calculate sector-wise momentum.
    Returns dict of sector → avg change, sorted strongest first.
    """
    from data.stock_lists import SECTOR_MAP
    from data.fetcher import fetch_technical_indicators

    sector_data = {}
    for sector, tickers in SECTOR_MAP.items():
        changes = []
        for ticker in tickers[:5]:  # Sample top 5 per sector for speed
            try:
                tech = fetch_technical_indicators(ticker)
                if tech and tech.get("price_change_5d") is not None:
                    changes.append(tech["price_change_5d"])
            except Exception:
                pass

        if changes:
            avg_change = sum(changes) / len(changes)
            sector_data[sector] = {
                "avg_change_5d": round(avg_change, 2),
                "stocks_sampled": len(changes),
                "strongest": max(changes),
                "weakest": min(changes),
            }

    # Sort by avg change descending
    return dict(sorted(sector_data.items(), key=lambda x: x[1]["avg_change_5d"], reverse=True))


async def run_evening_scan(top_n: int = 5) -> dict:
    """
    Main evening scan pipeline:
    1. Scan all ~200 stocks for setups
    2. Rank by setup score
    3. Run full analysis on top N
    4. Get sector momentum
    5. Return formatted results
    """
    from data.stock_lists import get_full_stock_universe

    start_time = time.time()
    universe = get_full_stock_universe()
    log.info(f"=== EVENING SCAN STARTED — scanning {len(universe)} stocks ===")

    loop = asyncio.get_running_loop()

    # Step 0: Fetch news catalysts (populates module-level _news_catalysts)
    global _news_catalysts
    try:
        _news_catalysts = await loop.run_in_executor(_executor, _fetch_news_catalysts)
        log.info(f"[Evening Scan] News catalysts loaded: {len(_news_catalysts)} stocks")
    except Exception as e:
        log.warning(f"[Evening Scan] News catalyst fetch failed: {e}")
        _news_catalysts = {}

    # Step 1: Scan all stocks in parallel batches
    all_results = []
    batch_size = 10

    for i in range(0, len(universe), batch_size):
        batch = universe[i:i + batch_size]
        tasks = [loop.run_in_executor(_executor, _scan_stock, t) for t in batch]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)

        for r in batch_results:
            if isinstance(r, Exception):
                log.debug(f"[Scanner] Scan task failed: {r}")
                continue
            if isinstance(r, dict) and r.get("setups"):
                all_results.append(r)
            elif isinstance(r, dict) and r.get("tech_score", 0) >= 7:
                # Include high-scoring stocks even without specific setups
                r["setups"].append({
                    "type": "HIGH_SCORE",
                    "label": "High Technical Score",
                    "score": r["tech_score"] - 5,
                    "reasons": r.get("tech_reasons", [])[:3],
                })
                r["setup_score"] += r["tech_score"] - 5
                r["total_score"] = r["setup_score"] + (r["tech_score"] * 0.3) + (r.get("fund_score", 5) * 0.2)
                all_results.append(r)

        done = min(i + batch_size, len(universe))
        if done % 50 == 0 or done == len(universe):
            log.info(f"[Evening Scan] Scanned {done}/{len(universe)} — {len(all_results)} candidates found")

    # Step 2: Rank by total score
    all_results.sort(key=lambda x: x.get("total_score", 0), reverse=True)

    # Take top N candidates
    candidates = all_results[:max(top_n, 3)]
    log.info(f"[Evening Scan] Top {len(candidates)} candidates selected for full analysis")

    # Step 3: Run full 5-agent analysis on top picks
    from agents.orchestrator import run_full_analysis
    analyzed = []

    for candidate in candidates:
        try:
            log.info(f"[Evening Scan] Running full analysis on {candidate['ticker']}")
            analysis = await run_full_analysis(candidate["ticker"], auto_trade=False)
            analysis["evening_setups"] = candidate["setups"]
            analysis["evening_setup_score"] = candidate.get("setup_score", 0)
            analysis["evening_scan_data"] = {
                "rsi": candidate.get("rsi"),
                "volume_ratio": candidate.get("volume_ratio"),
                "price_vs_ma200": candidate.get("price_vs_ma200"),
                "pct_from_high": candidate.get("pct_from_period_high"),
                "pe_ratio": candidate.get("pe_ratio"),
                "roe": candidate.get("roe"),
            }
            analyzed.append(analysis)
        except Exception as e:
            log.error(f"[Evening Scan] Full analysis failed for {candidate['ticker']}: {e}")

    # Step 4: Sector momentum (run in parallel with analysis if needed)
    try:
        sector_momentum = await loop.run_in_executor(_executor, _get_sector_momentum)
    except Exception as e:
        log.warning(f"[Evening Scan] Sector momentum failed: {e}")
        sector_momentum = {}

    elapsed = time.time() - start_time
    log.info(f"=== EVENING SCAN COMPLETE — {len(analyzed)} picks in {elapsed:.1f}s ===")

    return {
        "picks": analyzed,
        "candidates_found": len(all_results),
        "stocks_scanned": len(universe),
        "sector_momentum": sector_momentum,
        "news_catalysts_found": len(_news_catalysts),
        "scan_time_seconds": round(elapsed, 1),
    }
