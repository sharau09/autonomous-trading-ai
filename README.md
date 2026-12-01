# Trading Strategy Simulation

An interactive Streamlit project for exploring rule-based trading decisions in a simulated market environment. It runs a simple strategy against a sample price series and records simulated actions, portfolio equity and rewards.

## What it demonstrates
- Loading and validating a local price series from `market_data.csv`.
- Simulating BUY, SELL and HOLD actions in a custom environment.
- Tracking cash, positions, equity and transaction fees.
- Applying a transparent moving-average decision policy.
- Monitoring reward drift with River ADWIN (monitoring only; it does not train the strategy).
- Visualizing the price series, simulated equity and action ledger.

## Run locally
```bash
git clone https://github.com/sharau09/autonomous-trading-ai.git
cd autonomous-trading-ai
python -m venv .venv
```
Activate the environment, then:
```bash
pip install -r requirements.txt
streamlit run app.py
```
The app expects a positive numeric `price` column with at least two valid rows in `market_data.csv`.

## Modules
- `app.py` — Streamlit interface and simulation loop.
- `trading_env.py` — portfolio state, actions, rewards and transaction costs.
- `agent.py` / `policy.py` — decision policy components.
- `drift_detector.py` — reward-distribution drift monitoring.
- `meta_learner.py` — experimental learning component.

## Tech
Python · Pandas · NumPy · Streamlit · River

## Important limitations
Despite the repository name, this version is **not a trained reinforcement-learning agent** and does not connect to a broker or place real orders. The sample prices are not a verified live market feed. Credible strategy evaluation requires chronological holdout periods, realistic slippage and fees, benchmark strategies, drawdown metrics and safeguards against look-ahead bias. Results are educational only, not investment advice.

## Author
**Sharau Jagtap** · [GitHub](https://github.com/sharau09)
