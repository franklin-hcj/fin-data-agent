import sys
import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from pydantic_ai import Agent

load_dotenv()

agent = Agent(
    model="google:gemini-3.5-flash-lite",
    system_prompt=(
        "You are a quantitative financial data analyst. "
        "Always use your tools to fetch live market data before answering. "
        "Never guess or invent prices, returns, or risk metrics. "
        "Note that Taiwan stocks on Yahoo Finance use '.TW' (e.g., 0050.TW, 2330.TW)."
    ),
)


@agent.tool_plain
def analyze_stock_performance(tickers: list[str], period: str = "6mo") -> dict:
    """
    Fetch live historical daily closing prices from Yahoo Finance and compute
    deterministic return, annualized volatility, Sharpe ratio, and max drawdown.
    Valid periods: '1mo', '3mo', '6mo', '1y', '2y', '5y'.
    """
    results = {}
    for symbol in tickers:
        clean_symbol = symbol.strip().upper()
        hist = yf.Ticker(clean_symbol).history(period=period)
        if hist.empty:
            results[clean_symbol] = {"error": f"No market data found for '{clean_symbol}'."}
            continue

        close = hist["Close"].dropna()
        daily_ret = close.pct_change().dropna()

        total_return = (close.iloc[-1] / close.iloc[0]) - 1
        ann_return = daily_ret.mean() * 252
        ann_volatility = daily_ret.std() * np.sqrt(252)
        sharpe_ratio = ann_return / ann_volatility if ann_volatility > 0 else 0.0
        max_drawdown = ((close / close.cummax()) - 1).min()

        results[clean_symbol] = {
            "period": period,
            "trading_days": int(len(close)),
            "start_price": round(float(close.iloc[0]), 2),
            "latest_price": round(float(close.iloc[-1]), 2),
            "total_return_pct": round(float(total_return * 100), 2),
            "annualized_return_pct": round(float(ann_return * 100), 2),
            "annualized_volatility_pct": round(float(ann_volatility * 100), 2),
            "sharpe_ratio_rf0": round(float(sharpe_ratio), 2),
            "max_drawdown_pct": round(float(max_drawdown * 100), 2),
        }
    return results


@agent.tool_plain
def get_correlation_matrix(tickers: list[str], period: str = "6mo") -> dict:
    """Compute the daily return correlation matrix across multiple stock tickers."""
    if len(tickers) < 2:
        return {"error": "Provide at least two tickers to compute correlation."}

    returns = {}
    for symbol in tickers:
        clean_symbol = symbol.strip().upper()
        hist = yf.Ticker(clean_symbol).history(period=period)
        if not hist.empty:
            # Normalize timezone to date-only so TWSE and NYSE/NASDAQ dates align cleanly
            s = hist["Close"].pct_change().dropna()
            s.index = s.index.tz_localize(None).normalize()
            returns[clean_symbol] = s

    if len(returns) < 2:
        return {"error": "Could not retrieve enough valid tickers for correlation."}

    df = pd.DataFrame(returns).dropna()
    return df.corr().round(3).to_dict()


app = agent.to_web()

if __name__ == "__main__":
    if "--web" in sys.argv:
        import uvicorn

        print("Starting Web Chat UI at http://127.0.0.1:7932 ...")
        uvicorn.run("main:app", host="127.0.0.1", port=7932)
    else:
        agent.to_cli_sync()
