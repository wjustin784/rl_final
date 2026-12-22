"""Step-by-step comparison of sim.py with ZSC-Eval's own Python environment and actors."""
import random, sys, numpy as np, torch
import sim
import harness as h
torch.set_num_threads(4)
EV = {"pickup_onion_from_O": sim.E_ONION, "PLACEMENT_IN_POT": sim.E_POT, "pickup_dish_from_D": sim.E_DISH,
      "SOUP_PICKUP": sim.E_SOUP, "delivery": sim.E_DELIVER, "STAY": sim.E_STAY, "MOVEMENT": sim.E_MOVE}
tot = dict(steps=0, reward=0.0, events=0, maxdiff=0.0)
for layout in sim.LAYOUTS:
    R = list(sim.R_pool(layout).values())
    pairs = [("rand", None), ("net", (sim.ego_path(layout, "fcp", 1), R[1])), ("net", (R[7], sim.ego_path(layout, "mep", 2))),
             ("net", (sim.ego_path(layout, "cole", 3), sim.ego_path(layout, "traj", 1))), ("mix", (sim.ego_path(layout, "hsp", 3), R[13]))]
    for kind, paths in pairs:
        env = h.make_env(layout, seed=0)
        obs, _, avail = env.reset()
        b = sim.BatchEnv(layout, 1)
        gen = torch.Generator().manual_seed(1)
        nets, hs, ref = [], [], []
        if paths:
            nets = [sim.net(p) for p in paths]; hs = [torch.zeros(1, 64), torch.zeros(1, 64)]
            for p, n in zip(paths, nets):
                cfg = f"{layout}/policy_config/{'rnn' if n.memory else 'mlp'}_policy_config.pkl"
                ref.append([h._frozen_actor(cfg, p)[1].actor, np.zeros((1, 1, 64), np.float32)])
        rng = random.Random(3)
        for t in range(sim.T):
            acts = []
            for p in (0, 1):
                o, u = b.obs(p)
                want = np.asarray(obs[p]).transpose(2, 0, 1)[None] / 255.0
                assert np.abs(o - want).max() < 1e-6, (layout, kind, t, p)
                assert (u[0] == np.asarray(avail[p])).all(), (layout, kind, t, p, u, avail[p])
                if nets:
                    lp, hs[p] = nets[p](torch.from_numpy(o), torch.from_numpy(u), hs[p])
                    a0, st = ref[p]
                    with torch.no_grad():
                        x = a0.base(torch.from_numpy(np.asarray(obs[p])[None].astype(np.float32)))
                        if nets[p].memory:
                            x, s2 = a0.rnn(x, torch.from_numpy(st), torch.ones(1, 1)); ref[p][1] = s2.numpy()
                        lp0 = a0.act.action_out(x, torch.from_numpy(np.asarray(avail[p])[None])).logits
                    d = (lp0.exp() - lp.exp()).abs().max().item(); tot["maxdiff"] = max(tot["maxdiff"], d)
                    assert d < 1e-4, d
                    a = int(sim.sample(lp, gen)[0])
                if not nets or (kind == "mix" and rng.random() < .3):
                    a = rng.choice([0, 1, 2, 3, 4, 5, 5, 5])
                acts.append(a)
            obs, _, rew, done, info, avail = env.step([[acts[0]], [acts[1]]])
            r, ev = b.step(np.array([acts]))
            assert float(sum(info["sparse_r_by_agent"])) == float(r[0]), (layout, kind, t)
            for p in (0, 1):
                si = info["shaped_info_by_agent"][p]
                for k, bit in EV.items():
                    assert bool(si[k]) == bool(ev[0, p] & bit), (layout, kind, t, p, k)
                    tot["events"] += int(bool(si[k]) and k not in ("STAY", "MOVEMENT"))
            tot["steps"] += 1; tot["reward"] += float(r[0])
        print(layout, kind, "ok, score", info["episode"]["ep_sparse_r"], flush=True)
print("ALL IDENTICAL", tot)
