# Maze Runner: Q-Learning

Maze Runner is a small, reproducible reinforcement learning project. A tabular Q-Learning agent discovers a route through a configurable grid by interacting with the maze and receiving rewards and penalties. The movement policy is learned from its Q-table; no route is built into the agent.

## Problem and objectives

The agent observes its current grid cell and chooses up, down, left, or right. It must reach the goal while avoiding obstacles and learning to reduce unnecessary movement. The project demonstrates environment design, exploration and exploitation, training metrics, greedy evaluation, and model persistence.

## Technologies

Python 3.10+, NumPy, Matplotlib, Pygame, and pytest. Matplotlib uses a non-interactive backend to create PNG artifacts, so training works without opening a window.

## Q-Learning

For state `s`, action `a`, reward `r`, next state `s'`, learning rate `alpha`, and discount `gamma`, the update is:

`Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))`

Terminal transitions omit the future-value term. Epsilon-greedy selection chooses a random action with probability epsilon and otherwise selects a highest-valued action. Epsilon decays toward a configurable floor after each episode.

The default rewards are +100 for the goal, -10 for an invalid move, -1 for a new step, -3 for a revisit, and an additional -20 on a step-limit timeout. They encourage reaching the goal efficiently while making collisions and loops costly. Defaults are in `config.py`; reward values are represented by `environment/rewards.py`.

## Structure

```text
agent/             Q-table, policy, model persistence
environment/       Maze dynamics, layouts, and rewards
training/          Episode trainer and hyperparameter experiments
evaluation/        Greedy, non-learning evaluation
visualization/     Pygame demo, plots, and dashboard summary
tests/             Environment, learner, and integration tests
models/            Saved Q-table (created at runtime)
results/           CSV, JSON, and PNG outputs (created at runtime)
docs/              Academic technical report
```

## Install and run

```bash
python -m pip install -r requirements.txt
python main.py demo
```

`demo` trains first, prints progress, saves the model and graphs, then opens the Pygame window. In the window, press **Space** for random exploration, **Enter** for the learned greedy policy, **N** to step once, **P** to pause, **R** to restart the current mode, **+/-** to adjust speed, and **Esc** to close.

Other commands:

```bash
python main.py train --episodes 1400 --difficulty medium
python main.py evaluate --tests 100
python main.py experiment
pytest -q
```

## Browser frontend

Install the requirements, then start the local dashboard:

```bash
python web_app.py
```

Open `http://127.0.0.1:5000`. Choose a maze difficulty and episode count, then select **Train agent** to watch episode progress and the reward curve update. **Random explore** and **Run learned policy** animate the agent in the maze; **Step** advances the current learned run one action. The state-value map visualizes the best learned Q-value for each cell. The browser interface uses the same Python environment and Q-table as the command-line and Pygame interfaces.

### Deploy to Render

The repository includes `render.yaml` for a Render web service. In Render, choose **New → Blueprint**, connect this GitHub repository, and apply the `maze-runner` service. Render builds the Python app and serves it over HTTPS. The included model is available at deploy time; training changes are written to the service's local filesystem and may be lost when a free instance restarts or is redeployed.

Difficulty can be `easy`, `medium`, or `hard`; `--seed` changes the reproducible layout and training seed. `evaluate` loads `models/q_table.npz` when available and writes a before/after summary to `results/comparison.json` plus `results/before_after.png`. `experiment` trains three hyperparameter combinations and two alternate reward schedules, then saves actual measured values to `results/experiments.csv`.

Training creates `models/q_table.npz`, `results/training_history.csv`, `results/training.png`, and `results/q_values.png`. Evaluation creates `results/before_after.png`. The Q visualization overlays greedy-action arrows on state-value colors. The graphs show episode reward and moving average, steps, cumulative success rate, and epsilon.

## Hyperparameters

`alpha` controls update size; `gamma` controls the value of future rewards; `epsilon` controls initial random exploration; `min_epsilon` preserves a small exploration chance; `epsilon_decay` controls the decay speed; `episodes` and `max_steps` bound training. The defaults use a moderate update rate and high future-reward weight, with gradual exploration decay to allow route discovery and later refinement. These are demonstration starting points, not universal optima.

## Results and limitations

The evaluator reports success rate, average steps among successful runs, average cumulative reward, and min/max successful steps. It acts greedily and does not update the table. Random-policy baseline and trained results are available via the evaluation command. Experiments are seeded, but exploration still means outcomes depend on the chosen seed. The state is only the agent position and the project uses a small discrete maze; larger or dynamic environments need richer state representations and potentially function approximation.

## Learning insights

Early mistakes are expected because actions are mostly random. Positive terminal reward makes actions that lead to the goal valuable through repeated Bellman updates. Step and revisit costs favor shorter routes. A Q-value is the learned estimate of long-term return after taking an action in a state; arrows show which action currently has the highest estimate.

See [the technical report](docs/technical_report.md) for the academic description and result templates.
