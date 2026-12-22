"""Clones of individual people from the 2019 human-human games (hh2019.csv.gz, no pickle).

A pooled behaviour clone is trained on all people of a layout, then fine-tuned on each person's own games.
The clones form a pool of human-like partners that differ the way real people differ."""
import ast, csv, gzip, json, os, sys, time
from collections import defaultdict
import numpy as np, torch
from torch import nn
import sim
from s5_bc import DATA, LAYOUTS as HL, features, model, parse_state

OUT = os.path.join(sim.HERE, "results", "humans")


def load(layout):
    """list of dict(person, trial, seat, x, y) with one entry per person and game"""
    f = os.path.join(OUT, f"{layout}-data.npz")
    if os.path.exists(f):
        d = np.load(f); return [dict(person=int(p), trial=int(t), seat=int(s), x=d[f"x{i}"], y=d[f"y{i}"]) for i, (p, t, s) in enumerate(d["meta"])]
    from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action
    from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    mdp = OvercookedGridworld.from_layout_name(layout); trials = defaultdict(list)
    with gzip.open(DATA, "rt") as fh:
        for r in csv.DictReader(fh):
            if r["player_0_is_human"] == "True" == r["player_1_is_human"] and HL.get(r["layout_name"]) == layout:
                trials[int(r["trial_id"]), int(r["player_0_id"]), int(r["player_1_id"])].append((int(float(r["cur_gameloop"])), r["state"], r["joint_action"]))
    meta, arr = [], {}
    for (trial, p0, p1), rows in sorted(trials.items()):
        obs, act = [[], []], [[], []]
        for t, st, a in sorted(rows):
            a = [tuple(v) if isinstance(v, list) else v.lower() for v in ast.literal_eval(a)]
            e = mdp.lossless_state_encoding(parse_state(json.loads(st), t))
            for k in (0, 1):
                obs[k].append(e[k]); act[k].append(Action.ACTION_TO_INDEX[a[k]])
        for k, p in enumerate((p0, p1)):
            i = len(meta); meta.append((p, trial, k)); arr[f"x{i}"] = features(np.array(obs[k])).astype(np.float32); arr[f"y{i}"] = np.array(act[k])
    os.makedirs(OUT, exist_ok=True); np.savez_compressed(f, meta=np.array(meta), **arr)
    return load(layout)


class Clone(nn.Module):
    """one person's clone with the interface of sim.Net"""
    memory = False
    def __init__(self, layout, person):
        super().__init__(); d = torch.load(f"{OUT}/{layout}-people.pt", weights_only=True) if person != "pooled" else None
        if d is None: d = torch.load(f"{OUT}/{layout}-pooled.pt", weights_only=True); w = d["w"]
        else: w = d["w"][str(person)]
        self.net = model(d["dim"]); self.net.load_state_dict(w); self.requires_grad_(False)
    def forward(self, o, u, h=None):
        # same features as s5_bc.features, for (n, 20, W, H) input
        x = o.permute(0, 2, 3, 1).clone(); x[..., 15] /= 3; x[..., 16] /= 20
        held = torch.einsum("nxyi,nxyj->nij", x[..., :2], x[..., 17:20])
        f = torch.cat((x[..., :10].reshape(len(x), -1), x[..., 15:].reshape(len(x), -1), held.reshape(len(x), 6)), 1)
        return nn.functional.log_softmax(self.net(f).masked_fill(u == 0, -1e10), 1), h


def pool(layout, k=12, seed=0):
    """k randomly drawn people (fixed draw) as partner specs"""
    w = torch.load(f"{OUT}/{layout}-people.pt", weights_only=True)["w"]
    ids = sorted(np.random.default_rng(seed).choice(sorted(map(int, w)), k, replace=False)); return {f"human{i}": f"clone:{layout}:{i}" for i in ids}


def train(net, x, y, epochs, lr, seed, bs=256):
    torch.manual_seed(seed); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(bs):
            opt.zero_grad(); nn.functional.cross_entropy(net(x[i]), y[i]).backward(); opt.step()
    return net


def main(layout):
    torch.set_num_threads(1); t0 = time.time(); D = load(layout); people = sorted({d["person"] for d in D})
    cat = lambda ds: (torch.from_numpy(np.concatenate([d["x"] for d in ds])), torch.from_numpy(np.concatenate([d["y"] for d in ds])))
    x, y = cat(D); dim = x.shape[1]
    torch.manual_seed(0); base = train(model(dim), x, y, 15, 1e-3, 0); torch.save(dict(dim=dim, w=base.state_dict()), f"{OUT}/{layout}-pooled.pt")
    out = {}
    for p in people:
        n = model(dim); n.load_state_dict(base.state_dict()); a, b = cat([d for d in D if d["person"] == p]); out[str(p)] = train(n, a, b, 10, 5e-4, p, 64).state_dict()
    torch.save(dict(dim=dim, w=out), f"{OUT}/{layout}-people.pt")
    # does personalising help on a person's unseen half game? (first half train, second half test, base never saw the person)
    gain = []
    for p in people[::2]:
        mine = [d for d in D if d["person"] == p]; n = train(model(dim), *cat([d for d in D if d["person"] != p]), 8, 1e-3, 1)
        X, Y = cat(mine); h = len(X) // 2; ev = lambda m: nn.functional.cross_entropy(m(X[h:]), Y[h:]).item(); b0 = ev(n); train(n, X[:h], Y[:h], 10, 5e-4, p, 64); gain.append(b0 - ev(n))
    print(f"{layout} people {len(people)} games/person {len(D)/len(people):.1f} steps {len(x)} NLL gain from knowing the person {np.mean(gain):.3f} (better for {np.mean(np.array(gain)>0):.0%}) {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); main(sys.argv[1])
