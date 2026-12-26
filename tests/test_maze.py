import pytest
from environment import Maze, Action, make_maze

def test_reset_and_valid_move():
    e=Maze(3,3,(0,0),(2,2)); assert e.position(e.reset())==(0,0)
    _,r,done,_=e.step(Action.RIGHT); assert e.position_now==(0,1) and r==-1 and not done

def test_walls_and_boundaries_block():
    e=Maze(3,3,(0,0),(2,2),walls={(1,0)}); e.step(Action.LEFT); assert e.position_now==(0,0)
    _,r,_,info=e.step(Action.DOWN); assert e.position_now==(0,0) and r==-10 and info["invalid"]

def test_goal_and_connectivity():
    e=Maze(2,2,(0,0),(0,1)); _,r,d,i=e.step(Action.RIGHT); assert d and i["success"] and r==100
    assert make_maze("hard",3).reachable()

def test_no_path_rejected():
    with pytest.raises(ValueError): Maze(2,2,(0,0),(1,1),walls={(0,1),(1,0)})
