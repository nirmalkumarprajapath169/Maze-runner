def summarize(history):
    rows=history.records() if hasattr(history,"records") else history
    if not rows:return {"episodes":0,"success_rate":0.,"average_reward":0.}
    return {"episodes":len(rows),"success_rate":sum(r["success"] for r in rows)/len(rows),"average_reward":sum(r["reward"] for r in rows)/len(rows)}
