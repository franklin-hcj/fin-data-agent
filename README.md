# Quantitative Financial Data Agent (`fin-data-agent`)

An autonomous, type-safe AI financial analyst built with **PydanticAI**, **Google Gemini**, **pandas/NumPy**, and **yfinance**. Designed with a strict separation between **probabilistic LLM orchestration** and **deterministic quantitative computation** to eliminate numerical hallucinations.

## Key Engineering Highlights
* **Zero-Hallucination Quantitative Tools:** All financial metrics—arithmetic annualized return ($\mu \times 252$), geometric **CAGR**, realized historical volatility ($\sigma \times \sqrt{252}$), **Sharpe Ratio** ($R_f = 0$), **Sortino Ratio**, **Maximum Drawdown**, **95% Historical Daily VaR**, and return correlation matrices—are computed deterministically in Python rather than estimated by the LLM.
* **Cross-Market Calendar & Timezone Alignment:** Normalizes trading timestamps across Asian (`.TW` / TWSE), European (`.PA`, `.SW`), and U.S. (NYSE/NASDAQ) exchanges prior to correlation matrix construction to prevent holiday-induced `NaN` distortions.
* **Dual Interface (Interactive CLI + Local Web UI):** Supports streaming terminal sessions (`agent.to_cli_sync()`) and an ASGI browser chat interface (`agent.to_web()`) via Uvicorn.
* **Reproducible Dependency Locking & Testing:** Managed with `uv` (`pyproject.toml` + `uv.lock`) and verified with offline deterministic unit tests alongside live integration checks in `pytest`.

## Quickstart
1. Install dependencies: `uv sync`
2. Add API key: `echo 'GEMINI_API_KEY="your-key-here"' > .env`
3. Run interactive CLI: `uv run main.py`
4. Or run local Web UI (`http://127.0.0.1:7932`): `uv run main.py --web`
5. Run automated tests: `uv run pytest`

## Methodological Assumptions & Limitations
1. **Gaussian & Stationarity Assumptions:** Historical Volatility and the Sharpe Ratio assume normally distributed, stationary returns. Real financial markets exhibit leptokurtic ("fat-tail") crash behavior and correlation spikes during systemic crises.
2. **Historical vs. Implied Volatility:** All volatility figures represent backward-looking **Realized Historical Volatility (HV)** derived from daily closing prices rather than forward-looking options-derived **Implied Volatility (IV)**.
3. **Estimation Noise & Lookback Sensitivity:** Point estimates over short windows (e.g., `1mo`, `3mo`) reflect sample noise without confidence intervals, and using a zero risk-free rate baseline ($R_f = 0$) slightly overstates excess return in high-rate regimes.
4. **Nominal Local-Currency Evaluation:** Cross-market comparisons evaluate each security in its native listing currency (`TWD`, `USD`, `EUR`, `CHF`), omitting foreign exchange (FX) fluctuations, dividend withholding taxes, and transaction slippage.

## Version History
| Version | Focus | Key Engineering & Quantitative Changes |
| :--- | :--- | :--- |
| **`v1.0.0`** | Initial MVP | Built `yfinance` + `NumPy`/`pandas` tools for annualized return, HV, Sharpe ($R_f=0$), Max Drawdown, and timezone-normalized correlation matrices. |
| **`v2.0.0`** | Quantitative & Testing Rigor | Added **CAGR** (volatility-drag correction), **Sortino Ratio**, **95% Daily VaR**, graceful invalid-ticker handling, offline deterministic `pytest` unit tests, and formal methodological limitations. |

## Disclaimer
This software is built for quantitative finance education and empirical data exploration. Historical metrics are descriptive diagnostics and do not constitute personalized investment advice.
