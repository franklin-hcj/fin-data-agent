# Quantitative Financial Data Agent (`fin-data-agent`)

An autonomous, type-safe AI financial analyst built with **PydanticAI**, **Google Gemini**, **pandas/NumPy**, and **yfinance**. Designed with a strict separation between **probabilistic LLM orchestration** and **deterministic quantitative computation** to eliminate numerical hallucinations.

## Key Engineering Highlights
* **Zero-Hallucination Quantitative Tools:** All financial metrics—annualized return (mu x 252), annualized volatility (sigma x sqrt(252)), Sharpe ratio (Rf = 0), maximum drawdown, and return correlation matrices—are computed deterministically in Python rather than estimated by the LLM.
* **Cross-Market Calendar & Timezone Alignment:** Normalizes trading timestamps across Asian (`.TW` / TWSE) and U.S. (NYSE/NASDAQ) exchanges prior to correlation matrix construction to prevent holiday-induced NaN distortions.
* **Dual Interface (Interactive CLI + Local Web UI):** Supports streaming terminal sessions (`agent.to_cli_sync()`) and an ASGI browser chat interface (`agent.to_web()` via Uvicorn).
* **Reproducible Dependency Locking & Testing:** Managed with `uv` (`pyproject.toml` + `uv.lock`) and verified with `pytest`.

## Quickstart
1. Install dependencies: `uv sync`
2. Add API key: `echo 'GEMINI_API_KEY="your-key-here"' > .env`
3. Run interactive CLI: `uv run main.py`
4. Or run local Web UI (`[http://127.0.0.1:7932](http://127.0.0.1:7932)`): `uv run main.py --web`
5. Run automated tests: `uv run pytest`
