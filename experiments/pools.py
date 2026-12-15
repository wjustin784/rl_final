"""Ego agents and partner pools for pilot v1.

Every agent is a dict: NN -> {config, actor}; scripted -> {script}.
"""
import os
import re

from harness import POOL

METHODS = ["sp", "e3t", "fcp", "mep", "hsp", "cole"]
SEEDS = [1, 2, 3, 4, 5]


def ego_spec(layout, method, seed):
    mlp = f"{layout}/policy_config/mlp_policy_config.pkl"
    rnn = f"{layout}/policy_config/rnn_policy_config.pkl"
    if method == "sp":
        return dict(config=mlp, actor=f"{layout}/fcp/s1/sp/sp{seed}_final_actor.pt")
    if method == "e3t":
        return dict(config=mlp, actor=f"{layout}/e3t/s1/e3t/{seed}.pt")
    exp = {"fcp": "fcp-S2-s36", "mep": "mep-S2-s36", "hsp": "hsp-S2-s36", "cole": "cole-S2-s75",
           "traj": "traj-S2-s36"}[method]
    return dict(config=rnn, actor=f"{layout}/{method}/s2/{exp}/{seed}.pt")


def reference_pool(layout):
    """R: ZSC-Eval's own 20 evaluation partners (10 selected bias agents x {mid, final})."""
    yml = open(os.path.join(POOL, layout, "hsp/s1/hsp/benchmarks-s20.yml")).read()
    out = {}
    for name, actor in re.findall(r"^(bias\d+_(?:mid|final)):\n(?:.*\n)*?\s+actor: (\S+)", yml, re.M):
        out[name] = dict(config=f"{layout}/policy_config/mlp_policy_config.pkl", actor=actor)
    assert len(out) == 20, len(out)
    return out


def partner_pools(layout, ego_method, ego_seed):
    """All pools for one ego. Returns {pool_name: {partner_id: spec}}."""
    pools = {"R": reference_pool(layout)}
    pools["SELF"] = {f"{ego_method}{ego_seed}": ego_spec(layout, ego_method, ego_seed)}
    pools["S0_seed"] = {f"{ego_method}{s}": ego_spec(layout, ego_method, s) for s in SEEDS if s != ego_seed}
    pools["S1_algo"] = {f"{m}{s}": ego_spec(layout, m, s) for m in METHODS if m != ego_method for s in (1, 2)}
    pools["S2_conv"] = {k: dict(script=k) for k in ("bot_p0.1", "bot_p0.5", "bot_p0.9")}
    # Added after the manipulation check showed soft p barely changes roles:
    # ZSC-Eval's single-task bots = hard roles (onion->pot only / dish->soup->serve only).
    pools["S2_role"] = {k: dict(script=k) for k in ("place_onion_in_pot", "deliver_soup")}
    # S2 v2 (after Step 1): hard roles that switch at 50-step boundaries; q=0.45 = human switch rate
    pools["S2v2_fluid"] = {k: dict(script=k) for k in ("fluid_q0.45", "fluid_q0.1")}
    pools["S3_eps"] = {k: dict(script=k) for k in ("bot_p0.5_eps0.1", "bot_p0.5_eps0.2", "bot_p0.5_eps0.4")}
    # SP mid-training checkpoints from seeds 6-10 (not the SP egos). NOTE: FCP trained with these.
    pools["S3_spmid"] = {
        f"spmid{s}": dict(config=f"{layout}/policy_config/mlp_policy_config.pkl",
                          actor=f"{layout}/fcp/s1/sp/sp{s}_mid_actor.pt")
        for s in range(6, 11)
    }
    pools["S4_switch"] = {k: dict(script=k) for k in ("bot_switch_0.1to0.9", "bot_switch_0.9to0.1")}
    pools["S4_role"] = {k: dict(script=k) for k in ("role_switch_onion2deliver", "role_switch_deliver2onion")}
    return pools
