import csv, json
from pathlib import Path
from config import Config
from environment import make_maze
from agent import QLearningAgent
from .trainer import Trainer
from evaluation import evaluate

def run_experiments(output="results/experiments.csv", seed=17):
    rows=[]
    for alpha, gamma, decay in ((.1,.90,.995),(.18,.95,.992),(.3,.99,.985)):
        cfg=Config(alpha=alpha,gamma=gamma,epsilon_decay=decay,episodes=1400,seed=seed)
        env=make_maze(seed=seed); env.max_steps=cfg.max_steps
        agent=QLearningAgent(env.n_states,alpha=alpha,gamma=gamma,epsilon_decay=decay,seed=seed,min_epsilon=cfg.min_epsilon)
        Trainer(env,agent).train(cfg.episodes)
        metrics=evaluate(env,agent,100)
        rows.append({"experiment":f"alpha={alpha}, gamma={gamma}, decay={decay}","learning_rate":alpha,"discount_factor":gamma,"epsilon_decay":decay,**metrics})
    path=Path(output); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    return rows
