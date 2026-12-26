"""Default, reproducible settings for Maze Runner."""
from dataclasses import dataclass

@dataclass
class Config:
    alpha: float = 0.18
    gamma: float = 0.95
    epsilon: float = 1.0
    min_epsilon: float = 0.04
    epsilon_decay: float = 0.992
    episodes: int = 1400
    max_steps: int = 180
    seed: int = 17
    revisit_penalty: float = -3.0
    goal_reward: float = 100.0
    invalid_penalty: float = -10.0
    step_penalty: float = -1.0
    timeout_penalty: float = -20.0

    def __post_init__(self):
        if not 0 < self.alpha <= 1 or not 0 <= self.gamma <= 1:
            raise ValueError("alpha must be in (0, 1] and gamma in [0, 1]")
        if not 0 <= self.min_epsilon <= self.epsilon <= 1:
            raise ValueError("epsilon values must satisfy 0 <= min <= initial <= 1")
        if not 0 < self.epsilon_decay <= 1 or self.episodes < 1 or self.max_steps < 1:
            raise ValueError("decay, episodes, and max_steps must be positive")
