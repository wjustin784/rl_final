"""Pictures of real game moments for the slides, drawn with Overcooked-AI's own StateVisualizer (MIT licence). python frame.py out_dir"""
import os, sys
os.environ["SDL_VIDEODRIVER"] = "dummy"; sys.dont_write_bytecode = True
import numpy as np, torch, pygame
import sim, harness as h
from zsceval.envs.overcooked.overcooked_ai_py.visualization.state_visualizer import StateVisualizer
torch.set_num_threads(1); out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for layout, ego, k, steps in (("unident_s", ("hsp", 1), "bias10_final", range(40, 130, 6)), ("random3", ("hsp", 1), "bias3_final", range(40, 130, 6)), ("random1", ("hsp", 1), "bias3_final", range(40, 130, 6))):
    env = h.make_env(layout, seed=0); env.reset(); b = sim.BatchEnv(layout, 1); gen = torch.Generator().manual_seed(2)
    nets = [sim.net(sim.ego_path(layout, *ego)), sim.net(sim.R_pool(layout)[k])]; hs = [torch.zeros(1, 64), torch.zeros(1, 64)]; V = StateVisualizer(tile_size=150, is_rendering_hud=False)
    for t in range(max(steps) + 1):
        if t in steps: pygame.image.save(V.render_state(env.base_env.state, env.base_mdp.terrain_mtx if hasattr(env, "base_mdp") else env.base_env.mdp.terrain_mtx), f"{out}/{layout}-{t:03d}.png")
        a = []
        for p in (0, 1): o, u = b.obs(p); lp, hs[p] = nets[p](torch.from_numpy(o), torch.from_numpy(u), hs[p]); a.append(int(sim.sample(lp, gen)[0]))
        env.step([[a[0]], [a[1]]]); b.step(np.array([a]))
    print(layout, "ok")
