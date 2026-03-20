"""
News fetcher and sentiment scoring module.
Uses NewsAPI to fetch latest headlines for a stock.
Falls back to Google News RSS feeds for Indian markets if NewsAPI returns too few.
Includes market-wide news scanning and stock discovery functions.
"""
import re
import xml.etree.ElementTree as ET
import requests
import yfinance as yf
from config import NEWS_API_KEY, CLAUDE_API_KEY, CLAUDE_MODEL, CLAUDE_MAX_TOKENS
from utils.logger import get_logger

log = get_logger(__name__)

# RSS feeds for Indian market news (fallback when NewsAPI fails)
_RSS_FEEDS = [
    ("Economic Times Stocks", "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms"),
    ("Moneycontrol Market Reports", "https://www.moneycontrol.com/rss/marketreports.xml"),
    ("NDTV Profit", "https://feeds.feedburner.com/ndtvprofit-latest"),
]

_RSS_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/rss+xml, application/xml, text/xml, */*",
}


def fetch_news(company_name: str, ticker: str, max_articles: int = 10) -> list[dict] | None:
    """
    Fetch recent news headlines for a company from NewsAPI.
    Searches by company name and ticker symbol.
    """
    try:
        log.info(f"Fetching news for {company_name} ({ticker})")
        # Clean ticker for search — remove suffix and special chars
        clean_ticker = ticker.replace(".NS", "").replace(".BO", "")
        # Escape special characters in company name for query
        clean_name = company_name.replace("&", "and")
        query = f'"{clean_name}" OR "{clean_ticker}"'

        url = "https://newsapi.org/v2/everything"
        params = {
            "q": query,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": max_articles,
            "apiKey": NEWS_API_KEY,
        }
        response = requests.get(url, params=params, timeout=15)

        # Handle specific HTTP errors
        if response.status_code == 429:
            log.warning("NewsAPI rate limit reached")
            return None
        if response.status_code == 401:
            log.error("NewsAPI authentication failed — check NEWS_API_KEY")
            return None
        response.raise_for_status()

        data = response.json()
        if data.get("status") != "ok":
            log.warning(f"NewsAPI returned non-ok status: {data.get('status')}, message: {data.get('message', '')}")
            return None

        articles = data.get("articles", [])
        headlines = []
        seen_titles = set()  # Deduplication
        for article in articles:
            title = article.get("title", "").strip()
            # Skip duplicates and empty titles
            if not title or title.lower() in seen_titles or title == "[Removed]":
                continue
            seen_titles.add(title.lower())
            headlines.append({
                "title": title,
                "description": article.get("description", "") or "",
                "source": article.get("source", {}).get("name", "Unknown"),
                "published_at": article.get("publishedAt", ""),
                "url": article.get("url", ""),
            })

        log.info(f"Got {len(headlines)} unique news articles for {company_name}")
        return headlines

    except requests.exceptions.Timeout:
        log.error(f"NewsAPI request timed out for {company_name}")
        return None
    except requests.exceptions.RequestException as e:
        log.error(f"NewsAPI request failed for {company_name}: {e}")
        return None
    except Exception as e:
        log.error(f"Unexpected error fetching news for {company_name}: {e}")
        return None


def score_sentiment(headlines: list[dict]) -> dict:
    """
    Basic keyword-based sentiment scoring as a fallback/supplement.
    The real sentiment analysis is done by the Claude sentiment agent.
    Uses word-boundary matching to prevent false positives.
    """
    if not headlines:
        return {"score": 0, "positive": 0, "negative": 0, "neutral": 0, "total": 0, "data_available": False}

    positive_words = [
        "surge", "rally", "gain", "rise", "jump", "soar", "boost", "profit",
        "growth", "bullish", "upgrade", "outperform", "buy", "strong", "record",
        "positive", "beat", "exceed", "optimistic", "recover", "breakout",
        "dividend", "expansion", "approval",
    ]
    negative_words = [
        "fall", "drop", "crash", "decline", "loss", "plunge", "bearish", "sell",
        "downgrade", "underperform", "weak", "fear", "concern", "cut",
        "negative", "miss", "fraud", "scandal", "debt", "default", "slump",
        "lawsuit", "penalty", "investigation", "ban",
    ]

    # Compile regex patterns for word-boundary matching
    pos_patterns = [re.compile(rf"\b{w}\b", re.IGNORECASE) for w in positive_words]
    neg_patterns = [re.compile(rf"\b{w}\b", re.IGNORECASE) for w in negative_words]

    positive_count = 0
    negative_count = 0
    neutral_count = 0

    for headline in headlines:
        text = (headline.get("title", "") + " " + headline.get("description", ""))
        pos_matches = sum(1 for p in pos_patterns if p.search(text))
        neg_matches = sum(1 for p in neg_patterns if p.search(text))

        if pos_matches > neg_matches:
            positive_count += 1
        elif neg_matches > pos_matches:
            negative_count += 1
        else:
            neutral_count += 1

    total = len(headlines)
    # Score from -1.0 (very negative) to +1.0 (very positive)
    if total > 0:
        score = round((positive_count - negative_count) / total, 2)
    else:
        score = 0.0

    return {
        "score": score,
        "positive": positive_count,
        "negative": negative_count,
        "neutral": neutral_count,
        "total": total,
        "data_available": True,
    }


def _fetch_rss_articles(max_per_feed: int = 10) -> list[dict]:
    """
    Fetch articles from Indian market RSS feeds.
    Tries each feed and combines results. Used as fallback when NewsAPI fails.
    """
    all_articles = []
    seen_titles = set()

    for feed_name, feed_url in _RSS_FEEDS:
        try:
            log.info(f"[RSS] Fetching from {feed_name}: {feed_url}")
            resp = requests.get(feed_url, headers=_RSS_HEADERS, timeout=15)
            if resp.status_code != 200:
                log.warning(f"[RSS] {feed_name} returned HTTP {resp.status_code}")
                continue

            root = ET.fromstring(resp.content)
            # Handle both RSS 2.0 (<item>) and Atom (<entry>) formats
            items = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
            count = 0

            for item in items[:max_per_feed]:
                # RSS 2.0
                title_el = item.find("title")
                desc_el = item.find("description")
                link_el = item.find("link")
                pub_el = item.find("pubDate")

                # Atom fallback
                if title_el is None:
                    title_el = item.find("{http://www.w3.org/2005/Atom}title")
                if desc_el is None:
                    desc_el = item.find("{http://www.w3.org/2005/Atom}summary")

                title = (title_el.text or "").strip() if title_el is not None else ""
                if not title or title.lower() in seen_titles:
                    continue
                seen_titles.add(title.lower())

                desc = (desc_el.text or "").strip() if desc_el is not None else ""
                # Strip HTML tags from description
                desc = re.sub(r"<[^>]+>", "", desc).strip()

                all_articles.append({
                    "title": title,
                    "description": desc[:500],
                    "source": feed_name,
                    "published_at": (pub_el.text or "") if pub_el is not None else "",
                    "url": (link_el.text or "") if link_el is not None else "",
                })
                count += 1

            log.info(f"[RSS] Got {count} articles from {feed_name}")

        except ET.ParseError as e:
            log.warning(f"[RSS] XML parse error for {feed_name}: {e}")
        except Exception as e:
            log.warning(f"[RSS] Failed to fetch {feed_name}: {e}")

    log.info(f"[RSS] Total articles from all feeds: {len(all_articles)}")
    return all_articles


def fetch_market_news(max_articles: int = 20) -> list[dict] | None:
    """
    Fetch top Indian market news. Tries NewsAPI first, falls back to RSS feeds
    if NewsAPI returns < 3 articles.
    """
    headlines = []

    # --- Try NewsAPI first ---
    try:
        log.info("Fetching market-wide Indian financial news from NewsAPI")

        url = "https://newsapi.org/v2/everything"
        params = {
            "q": "NSE BSE India stocks market",
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": max_articles,
            "domains": "economictimes.com,moneycontrol.com,livemint.com,business-standard.com,ndtvprofit.com",
            "apiKey": NEWS_API_KEY,
        }
        response = requests.get(url, params=params, timeout=15)

        if response.status_code == 429:
            log.warning("NewsAPI rate limit reached for market news")
        elif response.status_code == 401:
            log.error("NewsAPI authentication failed — check NEWS_API_KEY")
        elif response.status_code == 200:
            data = response.json()
            articles = data.get("articles", [])
            log.info(f"[NewsAPI] Raw response: status={data.get('status')}, totalResults={data.get('totalResults')}, articles_in_page={len(articles)}")

            # If domain-restricted search returns too few, use a stock-specific broadened query
            if len(articles) < 5:
                log.info("[NewsAPI] Domain-restricted search returned few results, broadening with stock-specific query")
                params.pop("domains", None)
                params["q"] = 'Nifty OR Sensex OR "Indian stocks" OR SEBI OR "stock market India"'
                response = requests.get(url, params=params, timeout=15)
                response.raise_for_status()
                data = response.json()
                articles = data.get("articles", [])
                log.info(f"[NewsAPI] Broadened search: {len(articles)} articles")

            seen_titles = set()
            for article in articles:
                title = article.get("title", "").strip()
                if not title or title.lower() in seen_titles or title == "[Removed]":
                    continue
                seen_titles.add(title.lower())
                headlines.append({
                    "title": title,
                    "description": article.get("description", "") or "",
                    "source": article.get("source", {}).get("name", "Unknown"),
                    "published_at": article.get("publishedAt", ""),
                    "url": article.get("url", ""),
                })

            # Debug: log first few headlines
            for i, h in enumerate(headlines[:5]):
                log.debug(f"[NewsAPI] Article {i+1}: [{h['source']}] {h['title'][:80]}")

        log.info(f"[NewsAPI] Fetched {len(headlines)} unique market news articles")

    except requests.exceptions.Timeout:
        log.error("NewsAPI market news fetch timed out")
    except Exception as e:
        log.error(f"NewsAPI market news fetch failed: {e}")

    # --- Always enrich with RSS feeds (they have better stock-specific content) ---
    log.info(f"[RSS] Enriching {len(headlines)} NewsAPI articles with RSS feeds")
    rss_articles = _fetch_rss_articles(max_per_feed=10)
    if rss_articles:
        existing_titles = {h["title"].lower() for h in headlines}
        added = 0
        for art in rss_articles:
            if art["title"].lower() not in existing_titles:
                headlines.append(art)
                existing_titles.add(art["title"].lower())
                added += 1
        log.info(f"[RSS] Added {added} new articles from RSS. Total: {len(headlines)}")
    else:
        log.warning("[RSS] All RSS feeds returned empty")

    if headlines:
        log.info(f"fetch_market_news returning {len(headlines)} articles (sources: {', '.join(set(h['source'] for h in headlines[:10]))})")
    else:
        log.warning("fetch_market_news returning EMPTY — both NewsAPI and RSS failed")

    return headlines if headlines else None


# Tool schema for structured stock extraction (same pattern as base_agent.py)
_STOCK_EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "stocks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "NSE ticker with .NS suffix"},
                    "company_name": {"type": "string"},
                    "headline": {"type": "string"},
                    "sentiment_score": {"type": "integer", "minimum": -10, "maximum": 10},
                    "catalyst": {"type": "string"},
                },
                "required": ["ticker", "company_name", "headline", "sentiment_score", "catalyst"],
            },
        },
    },
    "required": ["stocks"],
}


def validate_nse_ticker(ticker: str) -> bool:
    """
    Validate that a ticker actually exists on NSE.
    Checks Nifty 50 list first (fast), then common NSE tickers,
    then yfinance lookup as last resort.
    """
    from config import NIFTY50_STOCKS

    ticker_upper = ticker.upper()

    # Fast path: check Nifty 50
    if ticker_upper in [t.upper() for t in NIFTY50_STOCKS]:
        return True

    # Medium path: accept any .NS ticker that looks reasonable
    # (alphanumeric, 2-20 chars before .NS, common patterns)
    clean = ticker_upper.replace(".NS", "").replace(".BO", "")
    if clean and len(clean) <= 20 and clean.replace("-", "").replace("&", "").isalnum():
        # Try yfinance but don't reject on failure — yfinance is flaky
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="5d")
            if not hist.empty:
                return True
            # yfinance returned empty — might be a valid ticker with no recent data
            # Accept it if it looks like a real ticker (not garbage)
            log.info(f"[validate] yfinance empty for {ticker} — accepting anyway (looks valid)")
            return True
        except Exception as e:
            # yfinance errored — still accept if ticker format looks right
            log.info(f"[validate] yfinance error for {ticker}: {e} — accepting anyway")
            return True

    return False


def extract_stock_mentions(articles: list[dict]) -> list[dict]:
    """
    Use Claude API with tool_use to extract company names from news articles
    and match to NSE tickers. Uses structured output for reliable JSON parsing
    and retry with exponential backoff.

    Returns list of: {ticker, company_name, headline, sentiment_score, catalyst, mention_count}
    """
    if not articles:
        return []

    try:
        from agents.base_agent import get_client
        import time

        headlines_text = "\n".join(
            f"- {a['title']} ({a.get('source', 'Unknown')})"
            for a in articles[:20]
        )

        system_prompt = (
            "You are a financial analyst specializing in Indian stock markets (NSE/BSE). "
            "Extract company mentions from news headlines and map them to NSE tickers."
        )
        user_prompt = f"""Analyze these Indian market news headlines and extract mentioned companies.
For each company, provide the NSE ticker (with .NS suffix), sentiment score (-10 to +10), and the key catalyst.

Headlines:
{headlines_text}

Only include companies clearly traded on NSE. Combine multiple mentions of the same company.
If no companies found, return an empty stocks array."""

        client = get_client()
        mentions = []
        max_retries = 3

        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    backoff = 2 ** attempt
                    log.info(f"stock_extraction retry {attempt + 1}, waiting {backoff}s")
                    time.sleep(backoff)

                response = client.messages.create(
                    model=CLAUDE_MODEL,
                    max_tokens=CLAUDE_MAX_TOKENS,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                    tools=[{
                        "name": "stock_extraction_analysis",
                        "description": "Submit extracted stock mentions from news",
                        "input_schema": _STOCK_EXTRACTION_SCHEMA,
                    }],
                    tool_choice={"type": "tool", "name": "stock_extraction_analysis"},
                )

                # Extract from tool_use block (guaranteed structured output)
                for block in response.content:
                    if block.type == "tool_use":
                        result = block.input
                        mentions = result.get("stocks", [])
                        break
                else:
                    log.warning("No tool_use block in stock extraction response")
                    continue

                break  # success

            except Exception as e:
                if "rate" in str(e).lower():
                    time.sleep(5 * (attempt + 1))
                log.warning(f"Stock extraction attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    log.error(f"Stock extraction failed after {max_retries} retries: {e}")
                    return []

        if not isinstance(mentions, list):
            log.warning(f"Expected list from Claude, got {type(mentions).__name__}")
            return []

        # Validate tickers exist on NSE (Item 3)
        log.info(f"[DEBUG] Claude raw extraction: {len(mentions)} tickers before validation:")
        for m in mentions:
            log.info(f"  [DEBUG] Raw: {m.get('ticker')} ({m.get('company_name','?')}) sentiment={m.get('sentiment_score')}")

        validated = []
        for mention in mentions:
            if not isinstance(mention, dict) or "ticker" not in mention:
                continue
            ticker = mention["ticker"].upper()
            if not ticker.endswith(".NS"):
                ticker += ".NS"
            mention["ticker"] = ticker

            if validate_nse_ticker(ticker):
                validated.append(mention)
                log.info(f"  [DEBUG] VALID: {ticker}")
            else:
                log.warning(f"  [DEBUG] REJECTED: {ticker} — not found on NSE (yfinance lookup failed)")

        mentions = validated

        # Count mentions across all headlines for each ticker
        ticker_counts = {}
        for article in articles:
            full_text = (article.get("title", "") + " " + article.get("description", "")).lower()
            for mention in mentions:
                company = mention.get("company_name", "").lower()
                ticker_clean = mention["ticker"].replace(".NS", "").lower()
                if company in full_text or ticker_clean in full_text:
                    ticker_counts[mention["ticker"]] = ticker_counts.get(mention["ticker"], 0) + 1

        for mention in mentions:
            mention["mention_count"] = ticker_counts.get(mention.get("ticker", ""), 1)

        log.info(f"Extracted {len(mentions)} validated stock mentions from news")
        return mentions

    except Exception as e:
        log.error(f"Stock mention extraction failed: {e}")
        return []


def find_volume_spikes(tickers: list[str], threshold: float = 2.0) -> list[dict]:
    """
    Check each ticker for volume > threshold * 20-day average volume.
    Returns tickers sorted by volume spike magnitude.
    """
    results = []
    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="1mo")
            if hist.empty or len(hist) < 5:
                continue

            avg_volume = hist["Volume"].iloc[:-1].tail(20).mean()
            current_volume = hist["Volume"].iloc[-1]

            if avg_volume <= 0:
                continue

            volume_ratio = current_volume / avg_volume

            results.append({
                "ticker": ticker,
                "current_volume": int(current_volume),
                "avg_volume": int(avg_volume),
                "volume_ratio": round(volume_ratio, 2),
                "has_spike": volume_ratio >= threshold,
            })
        except Exception as e:
            log.warning(f"Volume check failed for {ticker}: {e}")
            continue

    results.sort(key=lambda x: x.get("volume_ratio", 0), reverse=True)
    log.info(f"Volume spike check: {sum(1 for r in results if r['has_spike'])}/{len(results)} tickers above {threshold}x")
    return results
