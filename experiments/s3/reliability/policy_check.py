"""Check whether the complete B factorial exposes a reliability-specific state signal."""
import argparse
import json
from pathlib import Path
import shlex
import sys

import pandas as pd

from experiments import harness
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedState
from ..human import action_pair, sha256_file
from ..metrics import STAY
from ..research.effects import traces


def plain(value):
    """Normalize simulator tuples to the JSON representation in the archived trace."""
    return json.loads(json.dumps(value))


def check(source, out):
    raw=pd.read_csv(source/"episodes.csv")
    b=raw[raw.partner=="b_recovery"]
    raw=raw[raw.partner.isin(("base","b_recovery"))]
    config=json.loads((source/"config.json").read_text())
    env=harness.make_env(config["layout"],seed=0)
    mdp=env.base_env.mdp
    results=[]
    for row, steps in traces(source,b):
        taps=0
        for step in steps:
            reason=step["partner_manipulation"]
            if reason not in ("initial_tap","repeated_tap"):
                continue
            actions=list(action_pair(step["executed_joint_action"]))
            actions[1-row.seat]=STAY
            initial=OvercookedState.from_dict(step["state"])
            next_state, info=mdp.get_state_transition(initial,tuple(actions))
            if (plain(next_state.to_dict())!=step["next_state"]
                    or sum(info["sparse_reward_by_agent"])!=step["sparse_reward"]):
                raise ValueError(f"Rollout diverged at {row.trace}:{row.seed}:{step['step']}")
            taps+=1
        results.append(dict(ego=row.ego,seat=row.seat,seed=row.seed,steps=len(steps),
                            replaced_interactions=taps,indistinguishable=True))
    env.close()
    out.mkdir(parents=True,exist_ok=False)
    data=pd.DataFrame(results)
    data.to_csv(out/"replayed_episodes.csv",index=False)
    mask=(raw.ego.isin(["contingent","yoked"]))
    raw=raw[mask]
    stats=raw.groupby(["ego","partner"]).agg(
        episodes=("reward","size"),reward=("reward","mean"),completed_backup=("prep_join","mean"),
        own_service=("ego_serve_events","mean"),ego_collision=("ego_collisions","mean"),
        partner_collision=("partner_collisions","mean"),
    ).reset_index()
    stats.to_csv(out/"old_factorial_cells.csv",index=False)
    contrasts=pd.read_csv(source/"effects.csv").query('partner=="b_recovery" and control=="yoked"')
    contrasts.to_csv(out/"old_factorial_effects.csv",index=False)
    record=dict(
        source_config_sha256=sha256_file(source/"config.json"),episodes=len(data),seeds=data.seed.nunique(),
        steps=int(data.steps.sum()),changed_steps_replayed=int(data.replaced_interactions.sum()),
        action_observability="For a policy with observation/state history and own actions, the B remap is indistinguishable.",
        command=shlex.join([sys.executable,"-m",__spec__.name,*sys.argv[1:]]))
    (out/"manifest.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    check(a.source,a.out)


if __name__=="__main__":
    main()
