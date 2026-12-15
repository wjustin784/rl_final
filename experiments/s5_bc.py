"""Frozen S5 human behavior clones. Train using external/venv/bin/python s5_bc.py."""
import ast
from collections import defaultdict
import csv
from datetime import datetime
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/hh2019.csv.gz'
OUT = ROOT / 'results/step4_20261214/s5'
LAYOUTS = {'coordination_ring': 'random1', 'random3': 'random3', 'asymmetric_advantages': 'unident_s'}
SEED = 2019
EPOCHS = 15


def partner_spec(layout):
    if layout not in LAYOUTS.values():
        raise ValueError(layout)
    return {'bc_layout': layout}


def features(obs):
    # obs is unscaled lossless_state_encoding, shape (N,W,H,20), player-relative.
    # Each layout has a separate policy. Its five static terrain channels are constant.
    x = np.array(obs, dtype=np.float32, copy=True)
    x[..., 15] /= 3
    x[..., 16] /= 20
    held = np.einsum('nxyi,nxyj->nij', x[..., :2], x[..., 17:20])
    return np.concatenate((x[..., :10].reshape(len(x), -1), x[..., 15:].reshape(len(x), -1),
                           held.reshape(len(x), 6)), axis=1)


def model(dim):
    return nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 6))


class HumanClone:
    def __init__(self, net):
        self.net = net

    def reset(self, *args):
        pass

    def register_control_agent(self, *args):
        pass

    @torch.inference_mode()
    def step(self, obs, agents, deterministic=False, available_actions=None):
        logits = self.net(torch.from_numpy(features(obs / 255.0)))
        if available_actions is not None:
            logits = logits.masked_fill(torch.as_tensor(available_actions) == 0, -torch.inf)
        actions = logits.argmax(1, keepdim=True) if deterministic else torch.multinomial(logits.softmax(1), 1)
        return actions.numpy()


@lru_cache(maxsize=3)
def load(layout):
    d = torch.load(OUT / f'{layout}.pt', map_location='cpu', weights_only=True)
    with torch.random.fork_rng(devices=[]):
        net = model(d['input_dim'])
    net.load_state_dict(d['weights'])
    return HumanClone(net.eval().requires_grad_(False))


def old_object(obj):
    from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import ObjectState
    if not obj:
        return None
    state = None
    if obj['name'] == 'soup':
        ingredients = obj['_ingredients']
        if not all(i['name'] == 'onion' for i in ingredients):
            raise ValueError('Unexpected soup recipe')
        state = ('onion', len(ingredients), max(0, obj['cooking_tick']))
    return ObjectState(obj['name'], tuple(obj['position']), state)


def parse_state(raw, t):
    from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedState, PlayerState
    people = [PlayerState(p['position'], p['orientation'], old_object(p['held_object'])) for p in raw['players']]
    items = [old_object(o) for o in raw['objects']]
    return OvercookedState(people, {o.position: o for o in items}, None, t)


def get_examples():
    from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action
    from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    mdps = {l: OvercookedGridworld.from_layout_name(l) for l in LAYOUTS.values()}
    trials = defaultdict(list)
    checked = set()
    with gzip.open(DATA, 'rt') as f:
        for row in csv.DictReader(f):
            if row['player_0_is_human'] != 'True' or row['player_1_is_human'] != 'True':
                continue
            layout = LAYOUTS.get(row['layout_name'])
            if layout is None:
                continue
            grid = row['layout']
            if (layout, grid) not in checked:
                human = [r.replace('1', ' ').replace('2', ' ') for r in ast.literal_eval(grid)]
                if human != [''.join(r) for r in mdps[layout].terrain_mtx]:
                    raise ValueError(f'Human terrain mismatch on {layout}')
                checked.add((layout, grid))
            pair = tuple(sorted((int(row['player_0_id']), int(row['player_1_id']))))
            trials[layout, pair, int(row['trial_id'])].append(
                (int(float(row['cur_gameloop'])), row['state'], row['joint_action']))

    data = defaultdict(list)
    for (layout, pair, trial), rows in sorted(trials.items()):
        before = None
        xx, yy = [], []
        turns = 0
        for t, encoded, acts in sorted(rows):
            state = parse_state(json.loads(encoded), t)
            a = [tuple(v) if isinstance(v, list) else v.lower() for v in ast.literal_eval(acts)]
            if before is not None:
                prev_t, prev_orientation, prev_act = before
                if t == prev_t + 1:
                    for p, orientation in enumerate(state.player_orientations):
                        if orientation != prev_orientation[p]:
                            if prev_act[p] != orientation:
                                raise ValueError(f'Human action lag mismatch in {trial} at {t}')
                            turns += 1
            before = t, state.player_orientations, a
            xx.extend(mdps[layout].lossless_state_encoding(state))
            yy.extend(Action.ACTION_TO_INDEX[v] for v in a)
        data[layout].append((pair, trial, features(xx), np.asarray(yy), turns))
    return data


def fit(layout, trials, heldout):
    from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action
    train = [r for r in trials if r[0] not in heldout]
    test = [r for r in trials if r[0] in heldout]
    def tensors(rows):
        return (torch.from_numpy(np.concatenate([r[2] for r in rows])),
                torch.from_numpy(np.concatenate([r[3] for r in rows])))
    x, y = tensors(train)
    xt, yt = tensors(test)
    stay = Action.ACTION_TO_INDEX[Action.STAY]
    torch.manual_seed(SEED)
    net = model(x.size(1))
    optim = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(x)).split(256):
            optim.zero_grad()
            nn.functional.cross_entropy(net(x[idx]), y[idx]).backward()
            optim.step()
    net.eval()
    with torch.inference_mode():
        logits = net(xt)
        mode = logits.argmax(1)
        active = yt != stay
        freq = torch.bincount(y, minlength=6).float() / len(y)
        active_freq = freq.clone()
        active_freq[stay] = 0
        active_logits = logits.clone()
        active_logits[:, stay] = -torch.inf
        stats = dict(train_trials=len(train), test_trials=len(test), train_players=len({p for r in train for p in r[0]}),
                     test_players=len({p for r in test for p in r[0]}), train_actions=len(y), test_actions=len(yt),
                     test_active_actions=int(active.sum()), verified_orientation_changes=sum(r[4] for r in trials),
                     train_trial_ids=sorted(r[1] for r in train), test_trial_ids=sorted(r[1] for r in test),
                     top1=(mode == yt).float().mean().item(), stay_baseline=(~active).float().mean().item(),
                     active_top1=(mode[active] == yt[active]).float().mean().item(),
                     conditional_active_top1=(active_logits[active].argmax(1) == yt[active]).float().mean().item(),
                     conditional_active_frequency_baseline=(yt[active] == active_freq.argmax()).float().mean().item(),
                     nll=nn.functional.cross_entropy(logits, yt).item(), frequency_nll=-freq[yt].log().mean().item())
    checkpoint = OUT / f'{layout}.pt'
    tmp = checkpoint.with_suffix('.tmp')
    torch.save(dict(input_dim=x.size(1), weights=net.state_dict()), tmp)
    tmp.replace(checkpoint)
    stats['sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return stats


def main():
    import harness
    from pools import ego_spec
    torch.set_num_threads(1)
    data = get_examples()
    # Draw four dyads with data on all three layouts, keep both players entirely held out.
    common = sorted(set.intersection(*[{r[0] for r in rows} for rows in data.values()]))
    heldout = {common[i] for i in np.random.default_rng(SEED).permutation(len(common))[:4]}
    test_people = {p for pair in heldout for p in pair}
    train_people = {p for rows in data.values() for pair, *_ in rows if pair not in heldout for p in pair}
    assert not train_people.intersection(test_people)
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(seed=SEED, epochs=EPOCHS, input_file='hh2019.csv.gz',
                  human_csv_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                  heldout_pairs=sorted(heldout), layouts={})
    for layout, trials in data.items():
        metrics = fit(layout, trials, heldout)
        sanity = []
        for pos in (0, 1):
            for rep in range(4):
                r = harness.run_pair(layout, ego_spec(layout, 'sp', 1), partner_spec(layout),
                                     pos, 1, seed=100 + rep, paired_seed=True, log=True)[0]
                assert len(r['acts_partner']) == 400
                sanity.append(dict(ego_seat=pos, seed=100+rep, reward=r['reward'],
                                   soups=r['partner_delivery'] + r['ego_delivery'],
                                   bc_idle=r['acts_partner'].count('s')/400))
        metrics['SP_seed1_sanity'] = sanity
        report['layouts'][layout] = metrics
        print(layout, {k:round(metrics[k],3) for k in ('top1','stay_baseline','active_top1','nll')},
              'sanity soups', [r['soups'] for r in sanity], flush=True)
    report['completed_at'] = datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')
    (OUT / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
