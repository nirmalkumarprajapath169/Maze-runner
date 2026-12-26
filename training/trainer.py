from dataclasses import dataclass, asdict
import time

@dataclass
class Episode:
    episode: int
    reward: float
    steps: int
    success: bool
    epsilon: float

class Trainer:
    def __init__(self, env, agent): self.env, self.agent, self.history = env, agent, []
    def train(self, episodes, callback=None):
        started = time.perf_counter()
        for ep in range(1, episodes + 1):
            state, total, success = self.env.reset(), 0., False
            for _ in range(self.env.max_steps):
                action = self.agent.choose_action(state)
                nxt, reward, done, info = self.env.step(action)
                self.agent.update(state, action, reward, nxt, terminal=done)
                total += reward; state = nxt
                if done: success = info["success"]; break
            self.agent.decay()
            item = Episode(ep, total, self.env.steps, success, self.agent.epsilon)
            self.history.append(item)
            if callback: callback(item, self)
        self.elapsed = time.perf_counter() - started
        return self.history
    def records(self): return [asdict(x) for x in self.history]
