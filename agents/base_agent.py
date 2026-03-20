"""
Base agent class with shared functionality.
Uses Claude tool_use for guaranteed structured JSON output.
All AI agents use these shared functions.
"""
import json
import time
import re
import anthropic
from config import CLAUDE_API_KEY, CLAUDE_MODEL, CLAUDE_MAX_TOKENS
from utils.logger import get_logger

log = get_logger(__name__)

_client = None


def get_client() -> anthropic.Anthropic:
    """Get or create the shared Anthropic client."""
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=CLAUDE_API_KEY, timeout=60.0)
    return _client


def parse_json_response(text: str) -> dict:
    """
    Fallback JSON parser for non-tool_use responses.
    Tries: direct parse → code block → brace extraction.
    """
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last > first:
        try:
            return json.loads(text[first:last + 1])
        except json.JSONDecodeError:
            pass
    raise json.JSONDecodeError("Could not extract JSON", text, 0)


def make_error_result(agent_name: str, error_msg: str, extra: dict = None) -> dict:
    """Return a standardized error result dict for any agent."""
    result = {
        "error": error_msg,
        "signal": "HOLD",
        "confidence_score": 0,
        "agent": agent_name,
        "is_error": True,
    }
    if extra:
        result.update(extra)
    return result


def call_claude_with_retry(agent_name: str, system_prompt: str, user_prompt: str,
                           max_retries: int = 3, tool_schema: dict = None) -> dict:
    """
    Call Claude API with retry logic, exponential backoff.
    If tool_schema is provided, uses tool_use for guaranteed structured output.
    Otherwise falls back to text response with JSON parsing.
    """
    client = get_client()

    for attempt in range(max_retries):
        try:
            if attempt > 0:
                backoff = 2 ** attempt
                log.info(f"{agent_name} retry {attempt + 1}, waiting {backoff}s")
                time.sleep(backoff)

            log.info(f"{agent_name} calling Claude (attempt {attempt + 1})")

            # Build request kwargs
            kwargs = {
                "model": CLAUDE_MODEL,
                "max_tokens": CLAUDE_MAX_TOKENS,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }

            # Use tool_use for guaranteed structured output
            if tool_schema:
                kwargs["tools"] = [{
                    "name": f"{agent_name}_analysis",
                    "description": f"Submit the {agent_name} analysis results",
                    "input_schema": tool_schema,
                }]
                kwargs["tool_choice"] = {"type": "tool", "name": f"{agent_name}_analysis"}

            response = client.messages.create(**kwargs)

            # Extract result based on response type
            if tool_schema:
                # tool_use response — guaranteed valid schema
                for block in response.content:
                    if block.type == "tool_use":
                        result = block.input
                        result["agent"] = agent_name
                        result["is_error"] = False
                        return result
                # Fallback if no tool_use block found
                log.warning(f"{agent_name}: no tool_use block, falling back to text parse")

            # Text response — parse JSON
            text = response.content[0].text
            result = parse_json_response(text)
            result["agent"] = agent_name
            result["is_error"] = False
            return result

        except json.JSONDecodeError as e:
            log.warning(f"{agent_name} JSON parse error (attempt {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                return make_error_result(agent_name, "Failed to parse response after retries")
        except anthropic.RateLimitError as e:
            log.warning(f"{agent_name} rate limited (attempt {attempt + 1}): {e}")
            time.sleep(5 * (attempt + 1))
            if attempt == max_retries - 1:
                return make_error_result(agent_name, "Rate limit exceeded")
        except anthropic.APITimeoutError as e:
            log.error(f"{agent_name} API timeout (attempt {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                return make_error_result(agent_name, "API timeout")
        except anthropic.APIError as e:
            log.error(f"{agent_name} API error (attempt {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                return make_error_result(agent_name, f"API error: {e}")
        except Exception as e:
            log.error(f"{agent_name} unexpected error (attempt {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                return make_error_result(agent_name, str(e))

    return make_error_result(agent_name, "All retry attempts exhausted")


# === Shared Tool Schemas for Structured Output ===
# These guarantee Claude returns valid JSON matching the schema.

TECHNICAL_SCHEMA = {
    "type": "object",
    "properties": {
        "trend_direction": {"type": "string", "enum": ["BULLISH", "BEARISH", "NEUTRAL"]},
        "trend_strength": {"type": "string", "enum": ["STRONG", "MODERATE", "WEAK"]},
        "key_support_levels": {"type": "array", "items": {"type": "number"}},
        "key_resistance_levels": {"type": "array", "items": {"type": "number"}},
        "ma_crossover_signal": {"type": "string"},
        "rsi_interpretation": {"type": "string"},
        "macd_signal": {"type": "string"},
        "bollinger_band_position": {"type": "string"},
        "chart_pattern": {"type": "string"},
        "volume_analysis": {"type": "string"},
        "entry_price_zone": {"type": "object", "properties": {"low": {"type": "number"}, "high": {"type": "number"}}},
        "stop_loss_level": {"type": "number"},
        "target_price_12m": {"type": "number"},
        "short_term_target": {"type": "number"},
        "signal": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]},
        "confidence_score": {"type": "integer", "minimum": 1, "maximum": 10},
        "reasoning": {"type": "string"},
    },
    "required": ["signal", "confidence_score", "reasoning", "trend_direction", "stop_loss_level"],
}

FUNDAMENTAL_SCHEMA = {
    "type": "object",
    "properties": {
        "pe_assessment": {"type": "string"},
        "pe_vs_sector": {"type": "string", "enum": ["UNDERVALUED", "FAIR", "OVERVALUED"]},
        "revenue_growth_trend": {"type": "string"},
        "debt_health": {"type": "string", "enum": ["HEALTHY", "MODERATE", "CONCERNING"]},
        "debt_analysis": {"type": "string"},
        "competitive_moat": {"type": "string", "enum": ["WIDE", "NARROW", "NONE"]},
        "moat_reasoning": {"type": "string"},
        "roe_quality": {"type": "string"},
        "dcf_rough_estimate": {"type": "number"},
        "bull_case_target": {"type": "number"},
        "base_case_target": {"type": "number"},
        "bear_case_target": {"type": "number"},
        "key_strengths": {"type": "array", "items": {"type": "string"}},
        "key_risks": {"type": "array", "items": {"type": "string"}},
        "risk_rating": {"type": "integer", "minimum": 1, "maximum": 10},
        "signal": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]},
        "confidence_score": {"type": "integer", "minimum": 1, "maximum": 10},
        "reasoning": {"type": "string"},
    },
    "required": ["signal", "confidence_score", "reasoning", "pe_vs_sector", "debt_health"],
}

SENTIMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "overall_sentiment": {"type": "string", "enum": ["POSITIVE", "NEGATIVE", "NEUTRAL", "MIXED"]},
        "sentiment_score": {"type": "integer", "minimum": -10, "maximum": 10},
        "key_themes": {"type": "array", "items": {"type": "string"}},
        "positive_catalysts": {"type": "array", "items": {"type": "string"}},
        "negative_catalysts": {"type": "array", "items": {"type": "string"}},
        "red_flags": {"type": "array", "items": {"type": "string"}},
        "short_term_impact": {"type": "string"},
        "medium_term_impact": {"type": "string"},
        "institutional_sentiment": {"type": "string"},
        "retail_sentiment": {"type": "string"},
        "signal": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]},
        "confidence_score": {"type": "integer", "minimum": 1, "maximum": 10},
        "reasoning": {"type": "string"},
    },
    "required": ["signal", "confidence_score", "reasoning", "overall_sentiment"],
}

RISK_SCHEMA = {
    "type": "object",
    "properties": {
        "overall_risk_level": {"type": "integer", "minimum": 1, "maximum": 10},
        "risk_category": {"type": "string", "enum": ["LOW", "MODERATE", "HIGH", "EXTREME"]},
        "recommended_position_size_percent": {"type": "number"},
        "recommended_quantity": {"type": "integer"},
        "stop_loss_price": {"type": "number"},
        "stop_loss_type": {"type": "string"},
        "target_price": {"type": "number"},
        "risk_reward_ratio": {"type": "number"},
        "max_loss_amount": {"type": "number"},
        "biggest_risks": {"type": "array", "items": {"type": "string"}},
        "risk_mitigants": {"type": "array", "items": {"type": "string"}},
        "correlation_risk": {"type": "string"},
        "liquidity_risk": {"type": "string"},
        "timing_risk": {"type": "string"},
        "signal": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]},
        "confidence_score": {"type": "integer", "minimum": 1, "maximum": 10},
        "reasoning": {"type": "string"},
    },
    "required": ["signal", "confidence_score", "reasoning", "overall_risk_level", "risk_category"],
}

VERIFIER_SCHEMA = {
    "type": "object",
    "properties": {
        "technical_challenge": {"type": "string"},
        "fundamental_challenge": {"type": "string"},
        "sentiment_challenge": {"type": "string"},
        "contradictions_found": {"type": "array", "items": {"type": "string"}},
        "what_could_go_wrong": {"type": "array", "items": {"type": "string"}},
        "agent_agreement": {
            "type": "object",
            "properties": {
                "technical_signal": {"type": "string"},
                "fundamental_signal": {"type": "string"},
                "sentiment_signal": {"type": "string"},
                "agreeing_on_buy": {"type": "integer"},
                "agreeing_on_sell": {"type": "integer"},
                "consensus_met": {"type": "boolean"},
            },
        },
        "risk_acceptable": {"type": "boolean"},
        "final_signal": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]},
        "final_confidence": {"type": "integer", "minimum": 1, "maximum": 10},
        "entry_price": {"type": ["number", "null"]},
        "stop_loss": {"type": ["number", "null"]},
        "target_price": {"type": ["number", "null"]},
        "position_size_percent": {"type": ["number", "null"]},
        "risk_reward_ratio": {"type": ["number", "null"]},
        "verdict_reasoning": {"type": "string"},
        "key_monitoring_points": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["final_signal", "final_confidence", "verdict_reasoning"],
}
