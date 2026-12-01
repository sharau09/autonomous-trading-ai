from pathlib import Path
import numpy as np
import pandas as pd

class TradingEnv:
    """Long-only, one-share-at-a-time toy simulator with no real orders."""
    def __init__(self, data=None, initial_balance=10000.0, fee_rate=0.001):
        path = Path(__file__).resolve().parent / 'market_data.csv'
        self.data = data.copy() if data is not None else pd.read_csv(path)
        if 'price' not in self.data or len(self.data) < 2:
            raise ValueError('At least two rows and a price column are required.')
        self.data['price'] = pd.to_numeric(self.data['price'], errors='raise')
        if (self.data['price'] <= 0).any():
            raise ValueError('Prices must be positive.')
        self.initial_balance = float(initial_balance)
        self.fee_rate = float(fee_rate)
        self.reset()

    def reset(self):
        self.step_index = 0
        self.balance = self.initial_balance
        self.shares = 0
        self.prev_value = self.initial_balance
        return self._get_state()

    def _get_state(self):
        price = float(self.data.iloc[self.step_index]['price'])
        return np.array([price, self.balance, self.shares], dtype=np.float32)

    def step(self, action):
        if action not in (0, 1, 2):
            raise ValueError('Action must be 0=buy, 1=sell, or 2=hold.')
        if self.step_index >= len(self.data) - 1:
            return self._get_state(), 0.0, True
        price = float(self.data.iloc[self.step_index]['price'])
        if action == 0 and self.balance >= price * (1 + self.fee_rate):
            cost = price * (1 + self.fee_rate)
            self.balance -= cost
            self.shares += 1
        elif action == 1 and self.shares > 0:
            self.balance += price * (1 - self.fee_rate)
            self.shares -= 1
        self.step_index += 1
        next_price = float(self.data.iloc[self.step_index]['price'])
        value = self.balance + self.shares * next_price
        reward = value - self.prev_value
        self.prev_value = value
        return self._get_state(), float(reward), self.step_index >= len(self.data) - 1
