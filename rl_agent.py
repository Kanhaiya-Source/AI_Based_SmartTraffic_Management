

import numpy as np
import pickle
from collections import defaultdict


class QLearningAgent:
    def __init__(self, n_actions=4, alpha=0.2, gamma=0.9,
                 epsilon_start=1.0, epsilon_end=0.03, epsilon_decay=0.985,
                 seed=None):
        self.n_actions = n_actions
        self.alpha = alpha          # learning rate
        self.gamma = gamma          # discount factor
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)

        # Q-table: maps state tuple -> array of Q-values per action.
        # defaultdict avoids having to pre-enumerate every possible state.
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions))

    def act(self, state, explore=True):
        """Epsilon-greedy action selection."""
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        return int(np.argmax(self.q_table[state]))

    def learn(self, state, action, reward, next_state):
        best_next = np.max(self.q_table[next_state])
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.alpha * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(dict(self.q_table), f)

    def load(self, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions), data)

    @property
    def n_states_seen(self):
        return len(self.q_table)
