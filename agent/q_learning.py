import numpy as np

class QLearningAgent:
    def __init__(self, n_states, n_actions=4, alpha=.18, gamma=.95, epsilon=1., min_epsilon=.04, epsilon_decay=.992, seed=17, q_table=None):
        self.n_states, self.n_actions = int(n_states), int(n_actions)
        self.alpha, self.gamma = alpha, gamma
        self.epsilon, self.min_epsilon, self.epsilon_decay = epsilon, min_epsilon, epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((self.n_states, self.n_actions), dtype=np.float64) if q_table is None else np.asarray(q_table, dtype=np.float64)
        if self.q.shape != (self.n_states, self.n_actions): raise ValueError("Q-table shape does not match environment")

    def choose_action(self, state, explore=True):
        if explore and self.rng.random() < self.epsilon: return int(self.rng.integers(self.n_actions))
        best = np.flatnonzero(np.isclose(self.q[int(state)], self.q[int(state)].max()))
        return int(self.rng.choice(best))

    def update(self, state, action, reward, next_state, terminal=False):
        target = reward if terminal else reward + self.gamma * float(self.q[int(next_state)].max())
        old = self.q[int(state), int(action)]
        self.q[int(state), int(action)] = old + self.alpha * (target - old)
        return float(self.q[int(state), int(action)])

    def decay(self): self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
    def save(self, path):
        path = str(path)
        with open(path, "wb") as f: np.savez_compressed(f, q=self.q, epsilon=np.array(self.epsilon), alpha=np.array(self.alpha), gamma=np.array(self.gamma))
    @classmethod
    def load(cls, path, seed=17):
        with np.load(path) as data:
            return cls(data["q"].shape[0], data["q"].shape[1], float(data["alpha"]), float(data["gamma"]), float(data["epsilon"]), seed=seed, q_table=data["q"])
