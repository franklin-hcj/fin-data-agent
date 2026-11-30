from main import analyze_stock_performance, get_correlation_matrix


def test_single_ticker_metrics():
    res = analyze_stock_performance(["0050.TW"], period="1mo")
    assert "0050.TW" in res
    assert "sharpe_ratio_rf0" in res["0050.TW"]
    assert res["0050.TW"]["annualized_volatility_pct"] > 0


def test_cross_market_correlation():
    corr = get_correlation_matrix(["2330.TW", "NVDA"], period="3mo")
    assert "2330.TW" in corr
    assert -1.0 <= corr["2330.TW"]["NVDA"] <= 1.0
