"""
Telegram message formatter.
Formats analysis results into clean, readable Telegram messages.
Updated for 5-agent architecture (Python Engine + 4 Claude Agents + Verifier).
"""
from utils.logger import get_logger

log = get_logger(__name__)

MAX_MSG_LENGTH = 4096


def _signal_emoji(signal: str) -> str:
    if not signal:
        return "\u2754"
    return {"STRONG BUY": "\U0001f7e2", "BUY": "\U0001f7e2", "SELL": "\U0001f534", "HOLD": "\U0001f7e1", "WATCH": "\U0001f440"}.get(signal.upper(), "\u2754")


def _confidence_bar(score, max_score=10) -> str:
    if score is None or not isinstance(score, (int, float)):
        return "N/A"
    score = min(max(int(score), 0), max_score)
    return "\u2588" * score + "\u2591" * (max_score - score) + f" {score}/{max_score}"


def _format_price(price) -> str:
    if price is None:
        return "N/A"
    try:
        return f"\u20b9{float(price):,.2f}"
    except (ValueError, TypeError):
        return str(price)


def _format_levels(levels) -> str:
    """Format price levels (list or single value) as ₹474 → ₹476 → ₹485."""
    if levels is None:
        return "N/A"
    if isinstance(levels, list):
        parts = []
        for lv in levels:
            try:
                parts.append(f"\u20b9{float(lv):,.0f}")
            except (ValueError, TypeError):
                parts.append(str(lv))
        return " \u2192 ".join(parts) if parts else "N/A"
    try:
        return f"\u20b9{float(levels):,.0f}"
    except (ValueError, TypeError):
        return str(levels)


def _agent_signal_icon(signal: str) -> str:
    """Compact signal icon for agent verdicts."""
    return {"BUY": "\U0001f7e2", "SELL": "\U0001f534", "HOLD": "\U0001f7e1"}.get(
        (signal or "").upper(), "\u2754")


def format_full_analysis(ticker: str, analysis: dict) -> list[str]:
    """
    Format 5-agent analysis into Telegram messages.
    Shows: Verifier verdict → Agent consensus → Score breakdown → Trade plan.
    """
    try:
        signal = analysis.get("final_signal", "HOLD")
        emoji = _signal_emoji(signal)
        confidence = analysis.get("final_confidence", 0)
        data_section = analysis.get("data") or {}
        company = data_section.get("company_name", ticker)
        live = data_section.get("live_price") or {}
        tech = analysis.get("technical") or {}
        fund = analysis.get("fundamental") or {}
        sent = analysis.get("sentiment") or {}
        risk_section = analysis.get("risk") or {}
        errors = analysis.get("errors") or []
        elapsed = analysis.get("analysis_time_seconds", 0)
        total_score = analysis.get("total_score", 0)

        # --- Executive Summary ---
        msg = f"""{emoji} **{company} ({ticker})**
{'=' * 35}

**\U0001f3af VERDICT: {signal}** | Confidence: {_confidence_bar(confidence)}
"""

        # Score summary line
        tech_s = tech.get("score", "?")
        fund_s = fund.get("score", "?")
        sent_s = sent.get("score", "?")
        msg += f"\n**Scores:** Tech: {tech_s}/10 | Fund: {fund_s}/10 | Sent: {sent_s}/10 | Total: {total_score}\n"

        # Verifier reasoning
        reasoning = analysis.get("verdict_reasoning")
        if reasoning:
            msg += f"\n_{reasoning}_\n"

        # Current price info
        price = live.get("last_price")
        change = live.get("change_percent")
        source = live.get("source")
        source_tag = " \u26a1" if source == "angel_one" else " \u231b" if source else ""
        if price:
            if change is not None:
                change_emoji = "\U0001f4c8" if change > 0 else "\U0001f4c9" if change < 0 else "\u27a1\ufe0f"
                msg += f"\n**Current Price:** {_format_price(price)} {change_emoji} ({change:+.2f}%){source_tag}\n"
            else:
                msg += f"\n**Current Price:** {_format_price(price)}{source_tag}\n"

        # --- Agent Consensus ---
        msg += f"\n\U0001f9e0 **AGENT CONSENSUS**\n"

        tech_agent = tech.get("agent") or {}
        fund_agent = fund.get("agent") or {}
        sent_agent = sent.get("agent") or {}
        risk_agent = risk_section.get("agent") or {}

        for label, agent in [("Technical", tech_agent), ("Fundamental", fund_agent),
                              ("Sentiment", sent_agent), ("Risk", risk_agent)]:
            if agent.get("is_error"):
                msg += f"  \u2754 {label}: ERROR\n"
            else:
                a_signal = agent.get("signal", "HOLD")
                a_conf = agent.get("confidence_score", 0)
                icon = _agent_signal_icon(a_signal)
                msg += f"  {icon} {label}: {a_signal} ({a_conf}/10)"

                # Add key detail per agent
                if label == "Technical" and agent.get("trend_direction"):
                    msg += f" — {agent['trend_direction']}"
                elif label == "Fundamental" and agent.get("pe_vs_sector"):
                    msg += f" — {agent['pe_vs_sector']}"
                elif label == "Sentiment" and agent.get("overall_sentiment"):
                    msg += f" — {agent['overall_sentiment']}"
                elif label == "Risk" and agent.get("risk_category"):
                    msg += f" — {agent['risk_category']}"
                msg += "\n"

        # --- Trade Plan ---
        if signal in ("BUY", "SELL") and analysis.get("entry_price"):
            msg += f"""
\U0001f4cb **TRADE PLAN**
\u251c Entry: {_format_price(analysis.get('entry_price'))}
\u251c Stop Loss: {_format_price(analysis.get('stop_loss'))}
\u251c Target: {_format_price(analysis.get('target_price'))}
\u251c R:R Ratio: {analysis.get('risk_reward_ratio', 'N/A')}
\u2514 Position Size: {analysis.get('position_size_percent', 'N/A')}% of capital
"""

        # --- Technical Analysis ---
        msg += f"\n\U0001f4ca **TECHNICAL ANALYSIS** \u2014 {tech_s}/10\n"
        tech_reasons = tech.get("reasons", [])
        if tech_reasons:
            for r in tech_reasons:
                msg += f"  \u2022 {r}\n"
        else:
            msg += "  _No signals_\n"

        # Support/Resistance
        support = analysis.get("support")
        resistance = analysis.get("resistance")
        if support or resistance:
            msg += f"  Support: {_format_price(support)} | Resistance: {_format_price(resistance)}\n"

        # --- Fundamental Analysis ---
        msg += f"\n\U0001f4b0 **FUNDAMENTAL ANALYSIS** \u2014 {fund_s}/10\n"
        fund_reasons = fund.get("reasons", [])
        if fund_reasons:
            for r in fund_reasons:
                msg += f"  \u2022 {r}\n"
        else:
            msg += "  _No data_\n"

        # --- Sentiment ---
        msg += f"\n\U0001f4f0 **SENTIMENT** \u2014 {sent_s}/10\n"
        sent_reasons = sent.get("reasons", [])
        if sent_reasons:
            for r in sent_reasons:
                msg += f"  \u2022 {r}\n"
        else:
            msg += "  _No news_\n"

        # --- Key Monitoring Points ---
        monitoring = analysis.get("key_monitoring_points", [])
        if monitoring:
            msg += "\n\U0001f440 **WATCH FOR:**\n"
            for point in monitoring[:3]:
                msg += f"  \u2022 {point}\n"

        # --- Footer ---
        msg += f"\n\u23f1 Analysis completed in {elapsed}s (5 AI agents)"
        if errors:
            msg += f"\n\u26a0\ufe0f {len(errors)} warning(s) during analysis"

        return _split_message(msg)

    except Exception as e:
        log.error(f"Formatting failed: {e}")
        return [f"\u274c Error formatting analysis for {ticker}: {e}"]


def format_portfolio(portfolio: dict) -> str:
    """Format portfolio summary for Telegram."""
    try:
        if portfolio.get("error"):
            return f"\u274c Portfolio error: {portfolio['error']}"

        msg = "\U0001f4bc **PAPER TRADING PORTFOLIO**\n"
        msg += "=" * 35 + "\n\n"
        msg += f"Starting Capital: {_format_price(portfolio.get('starting_capital'))}\n"
        msg += f"Total Equity: {_format_price(portfolio.get('total_equity'))}\n"
        msg += f"Available: {_format_price(portfolio.get('available_capital'))}\n"
        msg += f"Realized P&L: {_format_price(portfolio.get('total_realized_pnl'))}\n"
        msg += f"Unrealized P&L: {_format_price(portfolio.get('total_unrealized_pnl'))}\n"

        warning = portfolio.get("capital_warning")
        if warning:
            msg += f"\n\U0001f6a8 **{warning}**\n"

        positions = portfolio.get("open_positions", [])
        if positions:
            msg += f"\n**Open Positions ({len(positions)}):**\n"
            for pos in positions:
                pnl = pos.get("unrealized_pnl")
                if pnl is not None:
                    pnl_pct = pos.get("unrealized_pnl_percent", 0)
                    pnl_str = f"{_format_price(pnl)} ({pnl_pct:+.1f}%)"
                else:
                    pnl_str = "N/A"
                e = "\U0001f7e2" if pnl and pnl > 0 else "\U0001f534" if pnl and pnl < 0 else "\u26aa"
                msg += f"\n{e} **{pos['ticker']}** ({pos['direction']})\n"
                src = pos.get("price_source")
                src_tag = " \u26a1" if src == "angel_one" else " \u231b" if src else ""
                msg += f"  Entry: {_format_price(pos.get('entry_price'))} | Now: {_format_price(pos.get('current_price'))}{src_tag}\n"
                msg += f"  P&L: {pnl_str}\n"
                net_pnl = pos.get("unrealized_net_pnl")
                if net_pnl is not None and pos.get("estimated_costs"):
                    net_pct = pos.get("unrealized_net_pnl_percent", 0)
                    msg += f"  Net (after costs): {_format_price(net_pnl)} ({net_pct:+.1f}%)\n"
                trailing = pos.get("trailing_sl")
                sl_display = _format_price(pos.get('stop_loss'))
                if trailing and trailing != pos.get('stop_loss'):
                    sl_display += f" \u2192 {_format_price(trailing)} (trailing)"
                msg += f"  SL: {sl_display} | TP: {_format_price(pos.get('target_price'))}\n"
                if pos.get("stop_hit"):
                    msg += "  \U0001f6a8 **STOP LOSS HIT!**\n"
                if pos.get("target_hit"):
                    msg += "  \U0001f389 **TARGET HIT!**\n"
        else:
            msg += "\n_No open positions_\n"

        return msg
    except Exception as e:
        log.error(f"Portfolio formatting failed: {e}")
        return f"\u274c Error formatting portfolio: {e}"


def format_performance(perf: dict) -> str:
    """Format performance summary for Telegram."""
    try:
        if perf.get("error"):
            return f"\u274c Performance error: {perf['error']}"

        msg = "\U0001f4c8 **PERFORMANCE SUMMARY**\n"
        msg += "=" * 35 + "\n\n"
        msg += f"Total Trades: {perf.get('total_trades', 0)}\n"
        msg += f"Open Trades: {perf.get('open_trades', 0)}\n"
        msg += f"Wins: {perf.get('wins', 0)} | Losses: {perf.get('losses', 0)}\n"
        msg += f"Win Rate: {perf.get('win_rate', 0)}%\n"
        msg += f"Total P&L: {_format_price(perf.get('total_pnl', 0))}\n"
        msg += f"Avg P&L per Trade: {perf.get('avg_pnl_percent', 0):+.2f}%\n\n"

        best = perf.get("best_trade")
        if best:
            msg += f"\U0001f3c6 Best: {best['ticker']} ({_format_price(best.get('pnl'))} / {best.get('pnl_percent', 0):+.1f}%)\n"

        worst = perf.get("worst_trade")
        if worst:
            msg += f"\U0001f4a9 Worst: {worst['ticker']} ({_format_price(worst.get('pnl'))} / {worst.get('pnl_percent', 0):+.1f}%)\n"

        return msg
    except Exception as e:
        log.error(f"Performance formatting failed: {e}")
        return f"\u274c Error formatting performance: {e}"


def format_screening_results(results: list[dict]) -> str:
    """Format stock screening results for Telegram."""
    try:
        msg = "\U0001f50d **NIFTY 50 SCREENING RESULTS**\n"
        msg += "=" * 35 + "\n"
        msg += "_Ranked by opportunity score_\n\n"

        for i, stock in enumerate(results[:10], 1):
            ticker_name = stock.get("ticker", "?")
            score = stock.get("score", 0)
            price = stock.get("current_price")
            rsi = stock.get("rsi")

            if score >= 3:
                e = "\U0001f7e2"
            elif score >= 1:
                e = "\U0001f7e1"
            else:
                e = "\U0001f534"

            rsi_str = f"{rsi:.1f}" if rsi is not None else "N/A"
            pe = stock.get("pe_ratio")
            pe_str = f" | P/E: {pe:.1f}" if pe is not None else ""
            msg += f"{e} **{i}. {ticker_name}** (Score: {score})\n"
            msg += f"   Price: {_format_price(price)} | RSI: {rsi_str}{pe_str}\n"

            reasons = stock.get("reasons", [])
            if reasons:
                msg += f"   {', '.join(reasons)}\n"
            msg += "\n"

        msg += "_Use /analyze TICKER for full analysis_"
        return msg
    except Exception as e:
        log.error(f"Screening format failed: {e}")
        return f"\u274c Error formatting screening results: {e}"


def format_macro(macro: dict) -> str:
    """Format macro data for Telegram."""
    try:
        msg = "\U0001f30d **MACRO-ECONOMIC OVERVIEW**\n"
        msg += "=" * 35 + "\n\n"
        msg += f"RBI Repo Rate: {macro.get('repo_rate', 'N/A')}%\n"
        msg += f"India CPI YoY: {macro.get('inflation_cpi_yoy', 'N/A')}%\n"
        msg += f"US 10Y Yield: {macro.get('us_10y_yield', 'N/A')}%\n"
        msg += f"USD/INR: {macro.get('usd_inr', 'N/A')}\n"
        msg += f"India GDP Growth: {macro.get('india_gdp_growth', 'N/A')}%\n"
        msg += f"\n_Data source: {macro.get('data_source', 'unknown')}_"

        warning = macro.get("fallback_warning")
        if warning:
            msg += f"\n\u26a0\ufe0f _{warning}_"

        return msg
    except Exception as e:
        log.error(f"Macro formatting failed: {e}")
        return f"\u274c Error formatting macro data: {e}"


def _split_message(text: str) -> list[str]:
    """Split a long message into chunks under Telegram's 4096 char limit."""
    if len(text) <= MAX_MSG_LENGTH:
        return [text]

    messages = []
    while text:
        if len(text) <= MAX_MSG_LENGTH:
            messages.append(text)
            break
        split_at = text.rfind("\n", 0, MAX_MSG_LENGTH)
        if split_at == -1 or split_at < MAX_MSG_LENGTH // 2:
            split_at = text.rfind(" ", 0, MAX_MSG_LENGTH)
        if split_at == -1:
            split_at = MAX_MSG_LENGTH
        messages.append(text[:split_at])
        text = text[split_at:].lstrip("\n")

    return messages
