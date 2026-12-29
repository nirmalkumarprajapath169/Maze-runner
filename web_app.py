"""Local browser frontend for Maze Runner. Run with: python web_app.py"""
from pathlib import Path
from threading import RLock, Thread
from flask import Flask, jsonify, render_template, request

from agent import QLearningAgent
from config import Config
from environment import make_maze
from training.trainer import Trainer
from visualization.plots import save_q_visualization, save_training_plots

app = Flask(__name__, template_folder="frontend/templates", static_folder="frontend/static")
guard = RLock()
state = {"difficulty": "medium", "seed": 17, "env": None, "agent": None,
         "training": False, "episode": 0, "episodes": 0, "latest": None,
         "history": [], "run": None}


def configure(difficulty="medium", seed=17, load_model=True):
    cfg = Config(seed=seed)
    env = make_maze(difficulty, seed)
    env.max_steps = cfg.max_steps
    model_path = Path("models/q_table.npz")
    if load_model and model_path.exists():
        try:
            agent = QLearningAgent.load(model_path, seed)
            if agent.n_states != env.n_states:
                raise ValueError("saved model belongs to a maze with different dimensions")
        except (ValueError, KeyError, OSError):
            agent = QLearningAgent(env.n_states, alpha=cfg.alpha, gamma=cfg.gamma,
                                   epsilon=cfg.epsilon, min_epsilon=cfg.min_epsilon,
                                   epsilon_decay=cfg.epsilon_decay, seed=seed)
    else:
        agent = QLearningAgent(env.n_states, alpha=cfg.alpha, gamma=cfg.gamma,
                               epsilon=cfg.epsilon, min_epsilon=cfg.min_epsilon,
                               epsilon_decay=cfg.epsilon_decay, seed=seed)
    return env, agent


def serializable_state():
    with guard:
        if state["env"] is None:
            state["env"], state["agent"] = configure()
        env, agent = state["env"], state["agent"]
        q_values = agent.q.max(axis=1).reshape(env.rows, env.cols).tolist()
        return {"rows": env.rows, "cols": env.cols, "start": env.start, "goal": env.goal,
                "walls": list(env.walls), "training": state["training"],
                "episode": state["episode"], "episodes": state["episodes"],
                "latest": state["latest"], "history": state["history"][-250:],
                "epsilon": float(agent.epsilon), "has_model": bool(agent.q.any()),
                "q_values": q_values, "run": state["run"]}


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/healthz")
def healthcheck():
    return jsonify(status="ok")


@app.get("/api/state")
def api_state():
    return jsonify(serializable_state())


def train_worker(difficulty, seed, episodes):
    cfg = Config(episodes=episodes, seed=seed)
    env, agent = configure(difficulty, seed, load_model=False)
    trainer = Trainer(env, agent)
    with guard:
        state.update(difficulty=difficulty, seed=seed, episode=0, episodes=episodes,
                     latest=None, history=[], run=None)

    def report(item, _trainer):
        record = {"episode": item.episode, "reward": item.reward, "steps": item.steps,
                  "success": item.success, "epsilon": item.epsilon}
        with guard:
            state["episode"] = item.episode
            state["latest"] = record
            state["history"].append(record)

    try:
        trainer.train(episodes, report)
        Path("models").mkdir(exist_ok=True)
        agent.save("models/q_table.npz")
        save_training_plots(trainer.records())
        save_q_visualization(env, agent)
        with guard:
            state["env"], state["agent"] = env, agent
    except Exception as exc:  # surface background errors through the dashboard state
        with guard:
            state["latest"] = {"error": str(exc)}
    finally:
        with guard:
            state["training"] = False


@app.post("/api/train")
def api_train():
    payload = request.get_json(silent=True) or {}
    difficulty = payload.get("difficulty", "medium")
    if difficulty not in ("easy", "medium", "hard"):
        return jsonify(error="difficulty must be easy, medium, or hard"), 400
    try:
        episodes = int(payload.get("episodes", 1400))
        seed = int(payload.get("seed", 17))
    except (TypeError, ValueError):
        return jsonify(error="episodes and seed must be integers"), 400
    if not 1 <= episodes <= 100_000:
        return jsonify(error="episodes must be between 1 and 100000"), 400
    with guard:
        if state["training"]:
            return jsonify(error="training is already running"), 409
        state["training"] = True
    Thread(target=train_worker, args=(difficulty, seed, episodes), daemon=True).start()
    return jsonify(started=True, episodes=episodes)


@app.post("/api/run/start")
def api_run_start():
    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "trained")
    if mode not in ("random", "trained"):
        return jsonify(error="mode must be random or trained"), 400
    with guard:
        if state["training"]:
            return jsonify(error="wait for training to finish"), 409
        if state["env"] is None:
            state["env"], state["agent"] = configure()
        env = state["env"]
        env.reset()
        state["run"] = {"mode": mode, "position": env.start, "path": [env.start],
                        "steps": 0, "reward": 0.0, "done": False, "success": False,
                        "last_action": "Ready", "last_reward": 0.0}
    return jsonify(serializable_state())


@app.post("/api/run/step")
def api_run_step():
    with guard:
        if state["training"]:
            return jsonify(error="wait for training to finish"), 409
        env, agent, run = state["env"], state["agent"], state["run"]
        if env is None or agent is None or run is None:
            return jsonify(error="start a demo first"), 400
        if run["done"]:
            return jsonify(serializable_state())
        if run["mode"] == "random":
            action = int(agent.rng.integers(agent.n_actions))
        else:
            action = agent.choose_action(env.state_id(env.position_now), explore=False)
        next_state, reward, done, info = env.step(action)
        labels = ("Up", "Down", "Left", "Right")
        run.update(position=env.position_now, steps=run["steps"] + 1,
                   reward=run["reward"] + reward, done=done,
                   success=bool(info["success"]), last_action=labels[action], last_reward=reward)
        run["path"].append(env.position_now)
        return jsonify(serializable_state())


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
