"""Interactive Pygame demonstration; importing this module does not open a window."""
from environment.maze import Action

def run_demo(env, agent, history, speed=8):
    try: import pygame
    except ImportError as exc: raise RuntimeError("Install pygame to use the interactive demo") from exc
    pygame.init(); cell=48; panel=300
    screen=pygame.display.set_mode((env.cols*cell+panel,env.rows*cell)); pygame.display.set_caption("Maze Runner — Q-Learning")
    clock=pygame.time.Clock(); font=pygame.font.SysFont("segoeui",18); big=pygame.font.SysFont("segoeui",23,True)
    mode="menu"; paused=False; pos=env.start; path=[pos]; steps=0; reward=0.; done=False; outcome=""; history_items=history.records() if hasattr(history,"records") else history
    colors={"floor":(245,246,250),"wall":(45,52,70),"start":(72,187,120),"goal":(240,92,92),"agent":(65,105,225),"visited":(198,218,255),"route":(255,207,92)}
    def draw():
        screen.fill((24,29,43))
        for r in range(env.rows):
            for c in range(env.cols):
                p=(r,c); rect=pygame.Rect(c*cell,r*cell,cell-2,cell-2)
                color=colors["wall"] if p in env.walls else colors["start"] if p==env.start else colors["goal"] if p==env.goal else colors["visited"] if p in path else colors["floor"]
                pygame.draw.rect(screen,color,rect,border_radius=5)
                if p==pos: pygame.draw.circle(screen,colors["agent"],rect.center,cell//4)
        x=env.cols*cell+18; screen.blit(big.render("MAZE RUNNER",True,(255,255,255)),(x,18))
        labels=["SPACE  Random exploration", "ENTER  Learned policy", "N  Step once", "P  Pause / resume", "R  Reset episode", "+ / -  Speed", "ESC  Quit", "",f"Mode: {mode}",f"Position: {pos}",f"Steps: {steps}",f"Reward: {reward:.0f}",f"Result: {outcome}"]
        if history_items: labels += ["",f"Training episodes: {len(history_items)}",f"Final epsilon: {getattr(agent,'epsilon',0):.3f}"]
        for i,line in enumerate(labels): screen.blit(font.render(line,True,(220,225,235)),(x,58+i*25))
        pygame.display.flip()
    def reset(which):
        nonlocal mode,pos,path,steps,reward,done,outcome
        mode=which; env.reset(); pos=env.start; path=[pos]; steps=0; reward=0.; done=False; outcome=""
    def advance():
        nonlocal pos,steps,reward,done,outcome
        if done:return
        state=env.state_id(pos)
        # The baseline demo is genuinely random even when the trained model is loaded.
        action=agent.rng.integers(agent.n_actions) if mode=="random" else agent.choose_action(state,explore=False)
        _,got,done,info=env.step(int(action)); pos=env.position_now; path.append(pos); steps+=1; reward+=got
        if done: outcome="Goal reached!" if info["success"] else "Step limit reached"
    running=True
    while running:
        for event in pygame.event.get():
            if event.type==pygame.QUIT: running=False
            if event.type==pygame.KEYDOWN:
                if event.key==pygame.K_ESCAPE: running=False
                elif event.key==pygame.K_SPACE: reset("random")
                elif event.key==pygame.K_RETURN: reset("trained")
                elif event.key==pygame.K_n and mode!="menu": advance()
                elif event.key==pygame.K_p: paused=not paused
                elif event.key==pygame.K_r and mode!="menu": reset(mode)
                elif event.key in (pygame.K_PLUS,pygame.K_EQUALS): speed=min(30,speed+2)
                elif event.key==pygame.K_MINUS: speed=max(1,speed-2)
        if mode!="menu" and not paused and not done: advance()
        draw(); clock.tick(speed)
    pygame.quit()
