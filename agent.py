from collections import deque
from drift_detector import DriftDetector

class TradingAgent:
    """Transparent moving-average baseline; not a trained reinforcement-learning agent."""
    def __init__(self, window=5):
        self.window = max(2, int(window))
        self.prices = deque(maxlen=self.window)
        self.drift = DriftDetector()

    def act(self, state):
        price = float(state[0])
        self.prices.append(price)
        if len(self.prices) < self.window:
            return 2
        average = sum(self.prices) / len(self.prices)
        if price > average * 1.002 and float(state[1]) >= price:
            return 0
        if price < average * 0.998 and float(state[2]) > 0:
            return 1
        return 2

    def learn(self, reward):
        """Update the drift monitor only; this does not train model weights."""
        return bool(self.drift.update(float(reward)))
