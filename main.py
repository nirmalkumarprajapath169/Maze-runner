import argparse, json, csv
from pathlib import Path
from dataclasses import asdict
from config import Config
from environment import make_maze
from agent import QLearningAgent
from training.trainer import Trainer
from training.experiments import run_experiments
from evaluation import evaluate
from evaluation.evaluator import run_episode
from visualization.plots import save_training_plots, save_q_visualization, save_comparison_plot
from visualization.dashboard import summarize

def save_history(history,path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with open(path,"w",newline="",encoding="utf-8") as f:
        rows=history.records(); w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description="Train and demonstrate a tabular Q-Learning maze agent")
    parser.add_argument("command",nargs="?",choices=("train","demo","evaluate","experiment"),default="demo")
    parser.add_argument("--difficulty",choices=("easy","medium","hard"),default="medium")
    parser.add_argument("--episodes",type=int,default=1400); parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--model",default="models/q_table.npz"); parser.add_argument("--tests",type=int,default=100)
    args=parser.parse_args(); cfg=Config(episodes=args.episodes,seed=args.seed)
    env=make_maze(args.difficulty,args.seed); env.max_steps=cfg.max_steps
    if args.command=="experiment": print(json.dumps(run_experiments(seed=args.seed),indent=2)); return
    agent=QLearningAgent(env.n_states,alpha=cfg.alpha,gamma=cfg.gamma,epsilon=cfg.epsilon,min_epsilon=cfg.min_epsilon,epsilon_decay=cfg.epsilon_decay,seed=args.seed)
    if args.command in ("demo","evaluate") and Path(args.model).exists(): agent=QLearningAgent.load(args.model,args.seed)
    trainer=None
    if args.command in ("train","demo"):
        trainer=Trainer(env,agent)
        def report(ep,_):
            if ep.episode==1 or ep.episode%200==0 or ep.episode==args.episodes:
                print(f"episode {ep.episode:4d}/{args.episodes}: reward={ep.reward:7.1f}, steps={ep.steps:3d}, success={ep.success}, epsilon={ep.epsilon:.3f}")
        trainer.train(args.episodes,report); Path(args.model).parent.mkdir(parents=True,exist_ok=True); agent.save(args.model)
        save_history(trainer,"results/training_history.csv"); save_training_plots(trainer.records()); save_q_visualization(env,agent)
        print("Training summary:",json.dumps(summarize(trainer),indent=2)); print("Saved model and plots under models/ and results/.")
    print("Evaluation:",json.dumps(evaluate(env,agent,args.tests),indent=2))
    if args.command=="demo":
        from visualization.pygame_visualizer import run_demo
        run_demo(env,agent,trainer)
    elif args.command=="evaluate":
        baseline=QLearningAgent(env.n_states,seed=args.seed); before=evaluate(env,baseline,args.tests)
        after=evaluate(env,agent,args.tests); Path("results").mkdir(exist_ok=True)
        Path("results/comparison.json").write_text(json.dumps({"untrained_before":before,"trained_after":after},indent=2),encoding="utf-8")
        save_comparison_plot(before,after)
        print("Before/after:",json.dumps({"before":before,"after":after},indent=2))

if __name__=="__main__": main()
