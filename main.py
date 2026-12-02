import os
import sys
import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from pydantic_ai import Agent

load_dotenv()

SYSTEM_PROMPT = """
You are an institutional-grade quantitative financial data analyst.
Your primary directive is ZERO-HALLUCINATION NUMERICAL INTEGRITY:
- Never estimate, approximate, or invent stock prices, returns, volatilities, or correlations.
- Always invoke your Python analytical tools to fetch live market data and compute deterministic statistics.
- When presenting results, distinguish clearly between historical realized metrics (HV, CAGR, Sharpe, Sortino, Max Drawdown, 95% Daily VaR) and forward expectations.
- Remind users that historical metrics are descriptive diagnostics, not personalized financial advice.
"""

agent = Agent(
    "google:gemini-3.5-flash-lite",
    system_prompt=SYSTEM_PROMPT,
)


def compute_risk_metrics(close: pd.Series) -> dict:
    """
    Deterministic quantitative risk engine computed purely from a closing price series.
    Separating pure math from network I/O enables offline unit testing.
    """
    clean_close = close.dropna()
    if len(clean_close) < 2:
        raise ValueError("Insufficient price history (fewer than 2 trading days).")

    daily_ret = clean_close.pct_change().dropna()
    n_days = len(daily_ret)

    # 1. Return metrics (Arithmetic vs. Geometric CAGR)
    total_return = float((clean_close.iloc[-1] / clean_close.iloc[0]) - 1.0)
    ann_return_arith = float(daily_ret.mean() * 252)
    cagr = float((clean_close.iloc[-1] / clean_close.iloc[0]) ** (252.0 / n_days) - 1.0)

    # 2. Volatility & Downside Deviation
    ann_vol = float(daily_ret.std(ddof=1) * np.sqrt(252))
    downside_returns = daily_ret[daily_ret < 0]
    if len(downside_returns) > 1:
        downside_std = float(downside_returns.std(ddof=1) * np.sqrt(252))
    else:
        downside_std = 0.0

    # 3. Risk-adjusted efficiency (Rf = 0 baseline)
    sharpe = float(ann_return_arith / ann_vol) if ann_vol > 0 else 0.0
    sortino = float(ann_return_arith / downside_std) if downside_std > 0 else float("inf")

    # 4. Tail risk: Maximum Drawdown & 95% Historical Daily Value-at-Risk (VaR)
    running_max = clean_close.cummax()
    drawdowns = (clean_close - running_max) / running_max
    max_drawdown = float(drawdowns.min())
    var_95_daily = float(np.percentile(daily_ret, 5))

    return {
        "trading_days": int(n_days),
        "start_price": round(float(clean_close.iloc[0]), 2),
        "end_price": round(float(clean_close.iloc[-1]), 2),
        "total_return_pct": round(total_return * 100, 2),
        "annualized_return_pct": round(ann_return_arith * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "annualized_volatility_pct": round(ann_vol * 100, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2) if np.isfinite(sortino) else None,
        "max_drawdown_pct": round(max_drawdown * 100, 2),
        "daily_var_95_pct": round(var_95_daily * 100, 2),
    }


@agent.tool_plain
def analyze_stock_performance(tickers: list[str], period: str = "1y") -> dict:
    """
    Fetch historical closing prices and compute deterministic quantitative metrics:
    Total Return, Arithmetic Annualized Return, CAGR, Historical Volatility,
    Sharpe Ratio, Sortino Ratio, Maximum Drawdown, and 95% Daily VaR.
    """
    results = {}
    for symbol in tickers:
        clean_symbol = symbol.strip().upper()
        try:
            hist = yf.Ticker(clean_symbol).history(period=period)
            if hist.empty or len(hist) < 2:
                results[clean_symbol] = {
                    "error": f"No public trading data found for '{clean_symbol}' over period '{period}'. Verify ticker suffix (e.g., .TW, .PA) or whether the company is privately held."
                }
                continue
            metrics = compute_risk_metrics(hist["Close"])
            metrics["period"] = period
            results[clean_symbol] = metrics
        except Exception as exc:
            results[clean_symbol] = {"error": f"Failed to analyze '{clean_symbol}': {str(exc)}"}

    return results


@agent.tool_plain
def get_correlation_matrix(tickers: list[str], period: str = "1y") -> dict:
    """
    Compute a timezone-normalized pairwise daily return correlation matrix
    across domestic and international tickers.
    """
    returns_map = {}
    errors = {}

    for symbol in tickers:
        clean_symbol = symbol.strip().upper()
        try:
            hist = yf.Ticker(clean_symbol).history(period=period)
            if hist.empty or len(hist) < 2:
                errors[clean_symbol] = "No valid price history returned."
                continue
            ret = hist["Close"].pct_change().dropna()
            ret.index = ret.index.tz_localize(None).normalize()
            returns_map[clean_symbol] = ret
        except Exception as exc:
            errors[clean_symbol] = str(exc)

    if len(returns_map) < 2:
        return {
            "error": "At least two valid tickers with overlapping dates are required.",
            "ticker_errors": errors,
        }

    aligned_df = pd.DataFrame(returns_map).dropna()
    corr_matrix = aligned_df.corr().round(3)

    return {
        "period": period,
        "overlapping_trading_days": int(len(aligned_df)),
        "correlation_matrix": corr_matrix.to_dict(),
        "ticker_errors": errors if errors else None,
    }


if __name__ == "__main__":
    if not os.getenv("GEMINI_API_KEY"):
        print("Error: GEMINI_API_KEY not found in environment or .env file.")
        sys.exit(1)

    if "--web" in sys.argv:
        import uvicorn
        app = agent.to_web()
        uvicorn.run(app, host="127.0.0.1", port=7932)
    else:
        agent.to_cli_sync()
