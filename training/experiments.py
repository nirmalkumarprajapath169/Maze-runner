import csv, json
from pathlib import Path
from config import Config
from environment import make_maze, Rewards
from agent import QLearningAgent
from .trainer import Trainer
from evaluation import evaluate

def run_experiments(output="results/experiments.csv", seed=17):
    rows=[]
    cases = [
        ("hyperparameters", .10, .90, .995, Rewards()),
        ("hyperparameters", .18, .95, .992, Rewards()),
        ("hyperparameters", .30, .99, .985, Rewards()),
        ("reward structure: softer penalties", .18, .95, .992, Rewards(goal=100, invalid=-4, step=-.5, revisit=-1, timeout=-20)),
        ("reward structure: stronger penalties", .18, .95, .992, Rewards(goal=100, invalid=-20, step=-2, revisit=-6, timeout=-30)),
    ]
    for kind, alpha, gamma, decay, rewards in cases:
        cfg=Config(alpha=alpha,gamma=gamma,epsilon_decay=decay,episodes=1400,seed=seed)
        env=make_maze(seed=seed); env.max_steps=cfg.max_steps; env.rewards=rewards
        agent=QLearningAgent(env.n_states,alpha=alpha,gamma=gamma,epsilon_decay=decay,seed=seed,min_epsilon=cfg.min_epsilon)
        Trainer(env,agent).train(cfg.episodes)
        metrics=evaluate(env,agent,100)
        name=(f"alpha={alpha}, gamma={gamma}, decay={decay}" if kind=="hyperparameters" else kind)
        rows.append({"experiment":name,"learning_rate":alpha,"discount_factor":gamma,"epsilon_decay":decay,
                     "goal_reward":rewards.goal,"invalid_penalty":rewards.invalid,"step_penalty":rewards.step,
                     "revisit_penalty":rewards.revisit,**metrics})
    path=Path(output); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    return rows
