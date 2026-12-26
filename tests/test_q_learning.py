import numpy as np
from agent import QLearningAgent

def test_table_and_update_equation():
    a=QLearningAgent(3,alpha=.5,gamma=.9,epsilon=0,seed=1); assert a.q.shape==(3,4)
    a.q[1]=[2,4,1,0]; a.update(0,2,3,1); assert a.q[0,2]==3.3
    a.update(0,2,5,1,terminal=True); assert a.q[0,2]==4.15

def test_epsilon_greedy_and_decay():
    a=QLearningAgent(2,epsilon=0,seed=2); a.q[0,3]=5; assert a.choose_action(0)==3
    a.epsilon=1; assert 0<=a.choose_action(0)<4; a.decay(); assert a.epsilon<1

def test_model_round_trip(tmp_path):
    a=QLearningAgent(7,seed=8); a.q[2,1]=9; p=tmp_path/"model.npz"; a.save(p); b=QLearningAgent.load(p)
    assert np.array_equal(a.q,b.q) and b.q[2,1]==9
