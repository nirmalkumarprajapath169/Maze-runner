from enum import IntEnum
from collections import deque
import random
from .rewards import Rewards

class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3

DELTAS = {Action.UP: (-1, 0), Action.DOWN: (1, 0), Action.LEFT: (0, -1), Action.RIGHT: (0, 1)}

class Maze:
    """Rows/columns are integer grid coordinates; walls is a set of blocked cells."""
    def __init__(self, rows=9, cols=11, start=(0, 0), goal=(8, 10), walls=(), rewards=None, max_steps=180):
        self.rows, self.cols = rows, cols
        self.start, self.goal = tuple(start), tuple(goal)
        self.walls = {tuple(p) for p in walls}
        self.rewards = rewards or Rewards()
        self.max_steps = max_steps
        if rows < 2 or cols < 2 or not self._inside(self.start) or not self._inside(self.goal):
            raise ValueError("maze dimensions and endpoints are invalid")
        if self.start == self.goal or self.start in self.walls or self.goal in self.walls:
            raise ValueError("start and goal must be distinct open cells")
        if any(not self._inside(p) for p in self.walls):
            raise ValueError("wall lies outside maze")
        if not self.reachable():
            raise ValueError("maze has no path from start to goal")
        self.reset()

    def _inside(self, p): return 0 <= p[0] < self.rows and 0 <= p[1] < self.cols
    @property
    def n_states(self): return self.rows * self.cols
    def state_id(self, pos): return pos[0] * self.cols + pos[1]
    def position(self, state): return divmod(int(state), self.cols)
    def reset(self):
        self.position_now = self.start
        self.visited = {self.start}
        self.steps = 0
        return self.state_id(self.position_now)

    def step(self, action):
        if self.position_now == self.goal: raise RuntimeError("episode is over; call reset()")
        try: action = Action(action)
        except ValueError as exc: raise ValueError("action must be an Action or integer 0..3") from exc
        dr, dc = DELTAS[action]
        nxt = (self.position_now[0] + dr, self.position_now[1] + dc)
        self.steps += 1
        invalid = not self._inside(nxt) or nxt in self.walls
        if not invalid: self.position_now = nxt
        done = self.position_now == self.goal
        reward = self.rewards.goal if done else self.rewards.invalid if invalid else self.rewards.revisit if self.position_now in self.visited else self.rewards.step
        if not invalid: self.visited.add(self.position_now)
        truncated = self.steps >= self.max_steps and not done
        if truncated: reward += self.rewards.timeout
        return self.state_id(self.position_now), reward, done or truncated, {"success": done, "truncated": truncated, "invalid": invalid, "position": self.position_now}

    def reachable(self):
        q, seen = deque([self.start]), {self.start}
        while q:
            p = q.popleft()
            if p == self.goal: return True
            for dr, dc in DELTAS.values():
                n = (p[0]+dr, p[1]+dc)
                if self._inside(n) and n not in self.walls and n not in seen: seen.add(n); q.append(n)
        return False

def make_maze(difficulty="medium", seed=17, rows=None, cols=None, wall_probability=None):
    presets = {"easy": (7, 9, .12), "medium": (9, 11, .20), "hard": (13, 15, .25)}
    if difficulty not in presets: raise ValueError(f"unknown difficulty: {difficulty}")
    r, c, prob = presets[difficulty]
    rows, cols = rows or r, cols or c
    if rows < 2 or cols < 2: raise ValueError("rows and cols must be at least 2")
    rng = random.Random(seed)
    start, goal = (0, 0), (rows-1, cols-1)
    # Retry random obstacle layouts until BFS confirms a valid route.
    for _ in range(500):
        walls = {(i, j) for i in range(rows) for j in range(cols) if (i, j) not in (start, goal) and rng.random() < (prob if wall_probability is None else wall_probability)}
        try: return Maze(rows, cols, start, goal, walls)
        except ValueError: pass
    return Maze(rows, cols, start, goal, ())
