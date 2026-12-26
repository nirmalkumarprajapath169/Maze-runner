import numpy as np

def run_episode(env, agent, greedy=True):
    state = env.reset(); total = 0.; success = False
    for _ in range(env.max_steps):
        action = agent.choose_action(state, explore=not greedy)
        state, reward, done, info = env.step(action); total += reward
        if done: success = info["success"]; break
    return {"success": success, "steps": env.steps, "reward": total}

def evaluate(env, agent, episodes=100):
    rows = [run_episode(env, agent, True) for _ in range(episodes)]
    steps = [x["steps"] for x in rows if x["success"]]
    return {"episodes": episodes, "success_rate": sum(x["success"] for x in rows)/episodes,
            "average_steps": float(np.mean(steps)) if steps else None,
            "average_reward": float(np.mean([x["reward"] for x in rows])),
            "min_steps": min(steps) if steps else None, "max_steps": max(steps) if steps else None}
