# agent.py

import random
from collections import defaultdict

class QLearningAgent:
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=0.2):
        self.Q = defaultdict(lambda: [0.0] * 9)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def choose_action(self, state, valid_actions):
        if random.random() < self.epsilon:
            return random.choice(valid_actions)

        q_values = self.Q[state]
        return max(valid_actions, key=lambda a: q_values[a])

    def update(self, state, action, reward, next_state, done):
        best_next_q = max(self.Q[next_state]) if not done else 0

        self.Q[state][action] += self.alpha * (
            reward + self.gamma * best_next_q - self.Q[state][action]
        )
