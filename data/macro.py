"""
Macro-economic data fetcher.
Fetches India macro indicators from FRED API with hardcoded fallbacks.
"""
from fredapi import Fred
from config import FRED_API_KEY
from utils.logger import get_logger

log = get_logger(__name__)

# Fallback values — updated March 2026. Review and update these periodically.
FALLBACK_MACRO = {
    "repo_rate": 6.50,
    "repo_rate_note": "RBI repo rate (fallback — verify at rbi.org.in)",
    "inflation_cpi_yoy": 5.1,
    "inflation_note": "India CPI YoY % (fallback value)",
    "us_10y_yield": 4.25,
    "us_10y_note": "US 10Y Treasury yield (fallback value)",
    "usd_inr": 83.5,
    "usd_inr_note": "USD/INR exchange rate (fallback value)",
    "india_gdp_growth": 7.0,
    "gdp_note": "India GDP growth % (fallback value)",
    "data_source": "fallback_hardcoded",
    "fallback_warning": "Using hardcoded values — FRED API unavailable. Verify data manually.",
}


def _fetch_fred_series(fred: Fred, series_id: str, start: str = "2023-01-01") -> float | None:
    """Safely fetch the latest value of a FRED series."""
    try:
        data = fred.get_series(series_id, observation_start=start)
        if data is not None and len(data) > 0:
            val = data.dropna().iloc[-1]
            return round(float(val), 2)
    except Exception as e:
        log.warning(f"Failed to fetch FRED series {series_id}: {e}")
    return None


def fetch_india_macro() -> dict:
    """
    Fetch India macro-economic data from FRED API.
    Falls back to hardcoded recent values if API is unavailable.

    FRED series used:
    - FPCPITOTLZGIND: India CPI inflation, YoY % change (World Bank)
    - DGS10: US 10-Year Treasury yield
    - DEXINUS: USD/INR exchange rate
    - NYGDPMKTPKDZIND: India GDP growth annual % (World Bank)
    """
    macro = {}
    fetched_from_api = []

    try:
        log.info("Fetching macro data from FRED API")
        fred = Fred(api_key=FRED_API_KEY)

        # India CPI inflation YoY % (World Bank series — actual percentage, not index)
        val = _fetch_fred_series(fred, "FPCPITOTLZGIND", "2020-01-01")
        if val is not None:
            macro["inflation_cpi_yoy"] = val
            macro["inflation_note"] = "India CPI inflation YoY % (World Bank via FRED)"
            fetched_from_api.append("inflation")

        # US 10Y Treasury yield (affects FII flows to India)
        val = _fetch_fred_series(fred, "DGS10", "2024-01-01")
        if val is not None:
            macro["us_10y_yield"] = val
            macro["us_10y_note"] = "US 10Y Treasury yield (FRED)"
            fetched_from_api.append("us_10y")

        # USD/INR exchange rate
        val = _fetch_fred_series(fred, "DEXINUS", "2024-01-01")
        if val is not None:
            macro["usd_inr"] = val
            macro["usd_inr_note"] = "USD/INR rate (FRED)"
            fetched_from_api.append("usd_inr")

        # India GDP growth annual % (World Bank series — actual percentage)
        val = _fetch_fred_series(fred, "NYGDPMKTPKDZIND", "2020-01-01")
        if val is not None:
            macro["india_gdp_growth"] = val
            macro["gdp_note"] = "India GDP growth annual % (World Bank via FRED)"
            fetched_from_api.append("gdp")

    except Exception as e:
        log.error(f"FRED API connection failed: {e}")

    # Fill missing fields with fallback values
    for key, value in FALLBACK_MACRO.items():
        if key not in macro:
            macro[key] = value

    # Set accurate data source indicator
    total_indicators = 4  # inflation, us_10y, usd_inr, gdp
    api_count = len(fetched_from_api)
    if api_count == total_indicators:
        macro["data_source"] = "fred_api"
    elif api_count > 0:
        macro["data_source"] = f"mixed ({api_count}/{total_indicators} from API)"
        macro["api_fetched"] = fetched_from_api
    else:
        macro["data_source"] = "fallback_hardcoded"
        macro["fallback_warning"] = "All data from hardcoded fallbacks — FRED API unavailable."

    log.info(f"Macro data fetched: {api_count}/{total_indicators} from API, source={macro['data_source']}")
    return macro
