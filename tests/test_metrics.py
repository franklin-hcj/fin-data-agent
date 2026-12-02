import numpy as np
import pandas as pd
import pytest
from main import compute_risk_metrics, analyze_stock_performance, get_correlation_matrix


def test_deterministic_upward_trend_metrics():
    """Offline unit test: constant +1% daily growth has zero downside volatility and zero drawdown."""
    prices = pd.Series([100.0 * (1.01 ** i) for i in range(253)])
    metrics = compute_risk_metrics(prices)

    assert metrics["trading_days"] == 252
    assert metrics["max_drawdown_pct"] == 0.0
    assert metrics["sortino_ratio"] is None  # Zero downside days -> infinite Sortino represented as None
    assert metrics["cagr_pct"] > 0


def test_deterministic_drawdown_and_volatility_drag():
    """Offline unit test: -50% drop followed by +50% gain yields -25% total return and -50% MDD."""
    prices = pd.Series([100.0, 50.0, 75.0])
    metrics = compute_risk_metrics(prices)

    assert metrics["total_return_pct"] == -25.0
    assert metrics["max_drawdown_pct"] == -50.0
    # Arithmetic mean is (-0.5 + 0.5)/2 = 0%, whereas geometric CAGR is strictly negative
    assert metrics["annualized_return_pct"] == 0.0
    assert metrics["cagr_pct"] < 0.0
    assert metrics["daily_var_95_pct"] < 0.0


def test_invalid_ticker_graceful_handling():
    """Verify private or non-existent tickers return structured diagnostic errors instead of crashing."""
    res = analyze_stock_performance(["CHANEL_PRIVATE_TEST"], period="1mo")
    assert "CHANEL_PRIVATE_TEST" in res
    assert "error" in res["CHANEL_PRIVATE_TEST"]


@pytest.mark.integration
def test_live_cross_market_correlation():
    """Live integration test verifying cross-market timezone alignment between TWSE and US equities."""
    res = get_correlation_matrix(["0050.TW", "SPY"], period="1mo")
    assert "correlation_matrix" in res
    corr_val = res["correlation_matrix"]["0050.TW"]["SPY"]
    assert -1.0 <= corr_val <= 1.0
