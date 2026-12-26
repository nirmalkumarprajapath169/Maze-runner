from dataclasses import dataclass

@dataclass(frozen=True)
class Rewards:
    goal: float = 100.0
    invalid: float = -10.0
    step: float = -1.0
    revisit: float = -3.0
    timeout: float = -20.0
