from pathlib import Path
import time
import numpy as np
import pandas as pd
import streamlit as st
from trading_env import TradingEnv
from agent import TradingAgent

st.set_page_config(page_title='Trading Strategy Simulation', page_icon='📈', layout='wide')
st.title('📈 Trading Strategy Simulation')
st.warning('Educational simulation only. This is not a trained trading model, investment advice, or a real brokerage connection.')
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'market_data.csv'
if not DATA_PATH.exists():
    st.error('market_data.csv is missing from the repository root.')
    st.stop()
market_data = pd.read_csv(DATA_PATH)
if 'price' not in market_data or market_data.empty:
    st.error('Market data must contain a non-empty price column.')
    st.stop()
market_data['price'] = pd.to_numeric(market_data['price'], errors='coerce')
market_data = market_data.dropna(subset=['price'])
if market_data.empty or (market_data['price'] <= 0).any():
    st.error('Market prices must be positive numeric values.')
    st.stop()
st.subheader('Provided sample price series')
st.line_chart(market_data['price'])
step_delay = st.sidebar.slider('Delay per step (seconds)', 0.0, 0.5, 0.05, 0.05)
if st.button('Run simulation'):
    env = TradingEnv(data=market_data)
    agent = TradingAgent()
    state = env.reset()
    prices, equity, actions = [], [], []
    progress = st.progress(0)
    status = st.empty()
    while True:
        action = agent.act(state)
        state, reward, done = env.step(action)
        agent.learn(reward)
        prices.append(float(state[0]))
        equity.append(float(state[1] + state[2] * state[0]))
        actions.append(['BUY', 'SELL', 'HOLD'][action])
        progress.progress(min(1.0, len(prices) / max(1, len(market_data)-1)))
        status.write(f'Step {len(prices)} · Action: {actions[-1]} · Equity: ${equity[-1]:,.2f}')
        if done:
            break
        if step_delay:
            time.sleep(step_delay)
    left, right = st.columns(2)
    left.metric('Ending simulated equity', f'${equity[-1]:,.2f}')
    right.metric('Net simulated return', f'{(equity[-1]/10000-1)*100:.2f}%')
    st.line_chart(pd.DataFrame({'Equity': equity}))
    st.dataframe(pd.DataFrame({'step': range(1, len(actions)+1), 'action': actions, 'price': prices, 'equity': equity}), use_container_width=True)
