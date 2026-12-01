# Trading Strategy Simulation

An educational, long-only market simulation that compares a transparent moving-average baseline against a supplied sample price series.

## What it does
- Simulates buy, sell and hold actions against historical/sample prices.
- Includes a configurable transaction fee and tracks portfolio equity.
- Monitors reward drift with River ADWIN (monitoring only; it does not train the strategy).
- Displays an equity curve and step-by-step action ledger in Streamlit.

## Important limitations
This repository does **not** contain a trained reinforcement-learning agent, verified market-data feed, statistically valid backtest, or production risk controls. The moving-average rule is a simple educational baseline. Results are not evidence of future performance and are not investment advice. No brokerage integration or real-money orders are supported.

## Run
```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
streamlit run app.py
```

The app expects `market_data.csv` in the repository root with a positive numeric `price` column and at least two rows.
