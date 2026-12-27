# Maze Runner: Training an AI Agent Using Q-Learning

## Introduction

This project studies tabular reinforcement learning in a grid maze. An agent learns by taking actions, observing rewards, and changing state-action value estimates. It uses no pre-trained model or hard-coded route.

## Problem statement and objectives

Given a start, goal, and blocked cells, learn a policy that reaches the goal with high reliability and low path cost. Objectives are to implement a configurable environment, Q-Learning from scratch, reproducible experiments, evaluation, visualization, and model persistence.

## Environment design

The environment is a rectangular grid. Coordinates `(row, column)` represent positions; the state ID is `row * columns + column`. The four discrete actions are up, down, left, and right. Boundary and wall moves leave the agent in place and receive an invalid-move penalty. Episodes end at the goal or step limit. The generator checks connectivity and retries layouts with no valid route.

## Reward system

| Event | Default reward |
|---|---:|
| Goal reached | +100 |
| Invalid boundary or wall move | -10 |
| Normal move | -1 |
| Revisit | -3 |
| Step limit reached | additional -20 |

The goal reward gives a clear learning signal. Small movement costs favor efficient routes; larger collision and revisit costs discourage unproductive behavior. These are configurable demonstration values, not empirically optimal constants.

## Q-Learning algorithm

The table has one row per grid cell and one column per action. It starts at zero. After transition `(s,a,r,s')`, the update is:

\[
Q(s,a) \leftarrow Q(s,a) + \alpha\left[r + \gamma\max_{a'}Q(s',a') - Q(s,a)\right]
\]

For a terminal transition the target is `r`; no value is bootstrapped past termination. Here `alpha` is the learning rate and `gamma` discounts future return.

## Exploration and exploitation

With probability `epsilon`, the agent samples an action uniformly; otherwise it chooses a maximum-Q action. Epsilon is multiplied by its decay factor after every episode and bounded below by a minimum value. Random exploration causes early mistakes; later exploitation uses accumulated value estimates. Greedy evaluation disables exploration and leaves the Q-table unchanged.

## Hyperparameter selection

The default learning rate is 0.18 and discount is 0.95. They allow meaningful updates while valuing the eventual goal reward. Exploration starts at 1.0 and decays by 0.992 to a floor of 0.04, so the agent samples broadly early and retains some exploration. The episode and step limits bound runtime. These settings are reproducible starting points; the experiment command measures alternatives rather than asserting they are best.

## Implementation and training methodology

`environment/` owns transition rules and layouts, `agent/` owns the NumPy Q-table and policy, `training/` collects per-episode records, and `evaluation/` runs greedy rollouts. `visualization/` provides Pygame and Matplotlib outputs. The default seed is 17. Run `python main.py train` to create the model and history. Run `python main.py experiment` to train three configurations and save measured rows in `results/experiments.csv`.

## Visualization

The Pygame window displays walls, endpoints, visited positions, current position, and live episode metrics. Space launches random exploration, Enter launches the learned policy, N steps once, and P pauses. The optional local Flask browser interface (`python web_app.py`) provides live training progress, a reward curve, a maze animation, random and learned policy playback, and a Q-value map. Matplotlib writes reward and moving-average, step-count, cumulative-success, and epsilon curves. The Q heatmap displays maximum state values and greedy action arrows.

## Before-and-after comparison

The evaluation command compares a fresh zero-table agent (random tie-breaking among equally valued actions) with the saved trained agent across the same maze. Evaluation uses 100 episodes per policy and does not update either Q-table. Results are saved in `results/comparison.json` and `results/before_after.png`.

| Policy | Success rate | Average successful steps | Average reward |
|---|---:|---:|---:|
| Untrained baseline | 7% | 132.29 | -734.49 |
| Trained greedy policy | 100% | 18.00 | 83.00 |

## Experimental results

Measurements below were produced by `python main.py experiment` with seed 17, 1,400 training episodes per configuration, and 100 greedy evaluation episodes. All rows used the same default maze.

| Experiment | Learning rate | Discount factor | Epsilon decay | Success rate | Average steps |
|---|---:|---:|---:|---:|---:|
| Hyperparameters: alpha .10, gamma .90 | 0.10 | 0.90 | 0.995 | 100% | 18 |
| Default hyperparameters | 0.18 | 0.95 | 0.992 | 100% | 18 |
| Hyperparameters: alpha .30, gamma .99 | 0.30 | 0.99 | 0.985 | 100% | 18 |
| Softer reward penalties | 0.18 | 0.95 | 0.992 | 100% | 18 |
| Stronger reward penalties | 0.18 | 0.95 | 0.992 | 100% | 18 |

The first three configurations had average reward 83.0. Softer penalties yielded 91.5; stronger penalties yielded 66.0. Success and route length stayed unchanged in this fixed maze. That shows reward values affect returns while this small environment still allowed every tested schedule to learn the shortest path. It does not show that these settings are equivalent on harder mazes. Full values are in `results/experiments.csv`.

![Training reward, steps, success rate, and epsilon](../results/training.png)

![Before and after evaluation comparison](../results/before_after.png)

![Learned state values and greedy action arrows](../results/q_values.png)

## Observations, limitations, and future scope

On the default maze, the seeded training run had 97.7% episode success over 1,400 episodes; all 100 final greedy evaluations succeeded in 18 steps. The zero-table baseline succeeded in 7 of 100 runs. These observations apply to the included seed, maze, and settings. Tabular Q-Learning is interpretable and suitable for this small discrete environment, but scales poorly as the state space grows. The state omits history and the maze is static. Future work could add larger maps, richer state, and statistical comparisons over multiple seeds.

## Conclusion

Maze Runner provides a complete Q-Learning workflow from environment interaction through training, visualization, and greedy evaluation. Its value estimates and policy arise from the update rule and observed reward signal; the route is not prescribed.
