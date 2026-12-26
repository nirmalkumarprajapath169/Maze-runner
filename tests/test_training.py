from environment import make_maze
from agent import QLearningAgent
from training.trainer import Trainer
from evaluation import evaluate

def test_training_and_evaluation_learn_route():
    env=make_maze("easy",11); env.max_steps=100
    a=QLearningAgent(env.n_states,alpha=.2,gamma=.95,epsilon_decay=.995,seed=11)
    t=Trainer(env,a); t.train(1800)
    result=evaluate(env,a,30)
    assert len(t.history)==1800 and result["success_rate"]>=.9
    before=a.q.copy(); evaluate(env,a,4); assert (before==a.q).all()
