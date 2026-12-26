from pathlib import Path
import numpy as np

def save_training_plots(history, output="results/training.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=history if isinstance(history,list) else history.records()
    if not rows: raise ValueError("training history is empty")
    x=np.arange(1,len(rows)+1); rewards=np.array([r["reward"] if isinstance(r,dict) else r.reward for r in rows]); steps=np.array([r["steps"] if isinstance(r,dict) else r.steps for r in rows]); eps=np.array([r["epsilon"] if isinstance(r,dict) else r.epsilon for r in rows]); success=np.array([r["success"] if isinstance(r,dict) else r.success for r in rows],dtype=float)
    window=max(1,min(50,len(rows))); avg=np.convolve(rewards,np.ones(window)/window,mode="same")
    fig,ax=plt.subplots(2,2,figsize=(12,8)); ax[0,0].plot(x,rewards,alpha=.35,label="episode"); ax[0,0].plot(x,avg,label=f"moving average ({window})"); ax[0,0].set(title="Episode reward",xlabel="Episode",ylabel="Reward"); ax[0,0].legend()
    ax[0,1].plot(x,steps); ax[0,1].set(title="Steps per episode",xlabel="Episode",ylabel="Steps")
    rate=np.cumsum(success)/x; ax[1,0].plot(x,rate); ax[1,0].set(title="Cumulative success rate",xlabel="Episode",ylabel="Rate",ylim=(0,1))
    ax[1,1].plot(x,eps); ax[1,1].set(title="Epsilon decay",xlabel="Episode",ylabel="Epsilon",ylim=(0,1.05))
    fig.tight_layout(); Path(output).parent.mkdir(parents=True,exist_ok=True); fig.savefig(output,dpi=150); plt.close(fig); return str(output)

def save_q_visualization(env, agent, output="results/q_values.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    values=agent.q.max(axis=1).reshape(env.rows,env.cols).copy()
    for p in env.walls: values[p]=np.nan
    fig,ax=plt.subplots(figsize=(env.cols*.65,env.rows*.65)); im=ax.imshow(values,cmap="viridis"); fig.colorbar(im,ax=ax,label="max Q(s,a)")
    arrows={0:(0,-.28),1:(0,.28),2:(-.28,0),3:(.28,0)}
    for r in range(env.rows):
        for c in range(env.cols):
            p=(r,c)
            if p in env.walls: ax.text(c,r,"■",ha="center",va="center",color="white"); continue
            if p==env.goal: ax.text(c,r,"G",ha="center",va="center",color="white",weight="bold"); continue
            a=int(np.argmax(agent.q[env.state_id(p)])); dx,dy=arrows[a]; ax.arrow(c-dx*.4,r-dy*.4,dx,dy,color="white",head_width=.15,length_includes_head=True)
    ax.set_title("State values and greedy actions"); ax.set_xticks(range(env.cols)); ax.set_yticks(range(env.rows)); fig.tight_layout(); Path(output).parent.mkdir(parents=True,exist_ok=True); fig.savefig(output,dpi=160); plt.close(fig); return str(output)

def save_comparison_plot(before, after, output="results/before_after.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    fig, axes=plt.subplots(1,3,figsize=(11,3.7))
    metrics=(("success_rate","Success rate"),("average_steps","Average successful steps"),("average_reward","Average reward"))
    for ax,(key,title) in zip(axes,metrics):
        vals=[before.get(key),after.get(key)]
        vals=[0 if v is None else v for v in vals]
        bars=ax.bar(("Before","After"),vals,color=("#e9a23b","#3978d4")); ax.set_title(title); ax.grid(axis="y",alpha=.25)
        for bar,value in zip(bars,vals): ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f"{value:.2f}",ha="center",va="bottom")
    fig.suptitle("Untrained and trained greedy policy comparison"); fig.tight_layout(); fig.savefig(output,dpi=150); plt.close(fig); return str(output)
