"""Packs all raw data into <repo>/data_package: one CSV per experiment (one row = one game) and one README with purpose, design, rule, result and columns.
python make_package.py        run it again after new simulations: stages that have finished (logs/rerun2.log) are added
The text of the README is in package_text.py. Main numbers are computed again from the CSV files and compared with the reported ones (check)."""
import glob, os, re, shutil, sys, zipfile
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); RES, TEAM, PK = f"{HERE}/results", f"{ROOT}/experiments/results", f"{ROOT}/data_package"
L3 = ["random1", "random3", "unident_s"]; NAME = dict(sp="SP", e3t="E3T", fcp="FCP", mep="MEP", traj="TrajeDi", hsp="HSP", cole="COLE", gru="GRU", bayes="Bayesian", neg="GRU_no_partner_info", rl="GRU_PPO", rl0="GRU_PPO_memory_off")
MEM = ["FCP", "MEP", "TrajeDi", "HSP", "COLE"]; D = {}


def files(p): return sorted(glob.glob(f"{RES}/{p}.npz"))
def stem(f): return os.path.basename(f)[:-4]
def table(f, **first):
    """every per-game array of one file as a column"""
    a = np.load(f, allow_pickle=False); n = len(a["score"]); d = pd.DataFrame({**first, **{k: a[k] for k in a.files if a[k].shape == (n,)}}, index=range(n))
    for k, w in (("quarter", "score_q"), ("score", "score_part")):
        if k in a.files and a[k].ndim == 2:
            for i in range(a[k].shape[1]): d[f"{w}{i + 1}"] = a[k][:, i]
    return d
def released(folder, who="checkpoint"):
    out = []
    for f in files(folder + "/*"): l, _, m, s, p = stem(f).split("-"); out.append(table(f, map=l, agent=NAME[m], **{who: int(s)}, part=int(p)))
    return pd.concat(out, ignore_index=True)
def cube(m, **dims):
    """an array with named axes as a long table"""
    g = np.meshgrid(*[np.arange(n) for n in m.shape], indexing="ij"); return pd.DataFrame({**{k: np.asarray(v)[i.ravel()] for (k, v), i in zip(dims.items(), g)}, "score": m.ravel()})
def ints(d):
    for c in d.columns:
        if d[c].dtype.kind == "f" and np.isfinite(d[c]).all() and (d[c] == d[c].round()).all(): d[c] = d[c].astype(int)
    return d


# ---------------------------------------------------------------- A: S2, made by the team
def a_s2():
    D["A1_s2_ranking"] = pd.read_csv(f"{TEAM}/analysis/filtered_20261215/ranking/episodes.csv")
    v = pd.read_csv(f"{TEAM}/s2_20261214/validate.csv"); v = pd.concat([v[~((v.layout == "random1") & (v.group == "Stochastic"))], pd.read_csv(f"{TEAM}/s2_20261214/validate_recovery.csv")], ignore_index=True)
    D["A2_s2_validation"] = v.drop(columns=["events", "acts_ego", "acts_partner", "trigger_log", "settings"]).assign(switches=v.switches.map(lambda s: "" if pd.isna(s) else s)); D["A2_s2_validation_with_events.gz"] = v
    D["A2_human_segments"] = pd.read_csv(f"{TEAM}/s2_20261214/human_metrics.csv")


# ---------------------------------------------------------------- B: the deck of 12/22 (C5, C6 and C3 added runs to B2, B11 and B6)
def b_deck():
    D["B1_memory_transplant"] = released("transplant")
    d = released("late"); d.insert(0, "batch", np.where(d.agent == "HSP", "deck_1222", "rerun_1223")); D["B2_C5_late_memory"] = d
    D["B3_start_agent_screen"] = pd.concat([cube((a := np.load(f))["m"], candidate=a["cands"], partner=a["parts"], seat=[0, 1], game=range(3)).assign(map=stem(f).split("-")[0]) for f in files("payoff/*-R-screen")], ignore_index=True)
    out = []
    for f in files("specialist/matrix-*-R"):
        a = np.load(f); d = cube(a["m"], policy=a["rows"], partner=a["cols"], game=range(40)); d["kind"] = np.where(d.policy == d.partner, "right_specialist", np.where(d.policy == "generalist", "PPO_generalist", np.where(d.policy == "init", "start_E3T", "wrong_specialist"))); d.insert(0, "map", stem(f).split("-")[1]); out.append(d)
    D["B4_specialist_matrix_run1"] = pd.concat(out, ignore_index=True)
    a = np.load(files("longer/random1")[0]); w = dict(short=("specialist", "normal"), long=("specialist", "twice"), merged_short=("Merge", "normal"), merged_long=("Merge", "twice"))
    D["B5_twice_as_long"] = pd.concat([cube(a[k], partner=a["cols"], game=range(160)).assign(map="random1", network=n, training=t) for k, (n, t) in w.items()], ignore_index=True)
    out = []; nm = {"generalist": "PPO_generalist", "w0": "Merge", "w400": "GRU"}
    for f in files("distill/*-R-*"):
        l, _, k, r, p = stem(f).split("-"); r = int(r) or 1; out.append(table(f, batch="rerun_1223" if k == "w400" and r > 1 else "deck_1222", map=l, agent=nm[k], run=r, part=int(p)))
    D["B6_C3_gru_and_merge"] = pd.concat(out, ignore_index=True)
    out, bel = [], []
    for f in files("adaptive/*-R-*"):
        l, _, _, _, p = stem(f).split("-"); out.append(table(f, map=l, agent="Bayesian", part=int(p)).drop(columns="right", errors="ignore")); r = np.load(f)["right"]; bel.append(pd.DataFrame(dict(map=l, part=int(p), step=np.arange(1, 401), share_right_partner=r[:, 0], share_confident=r[:, 1])))
    D["B6_bayesian"] = pd.concat(out, ignore_index=True); D["B6_bayesian_belief_by_step"] = pd.concat(bel, ignore_index=True).round(4)
    D["B7_minimal_game"] = pd.read_csv(f"{RES}/tables/minimal_runs.csv").round(4)
    out = []
    for f in files("switching/*"):
        l, _, k, p = stem(f).split("-"); a = np.load(f); out.append(table(f, map=l, group=k, part=int(p), partner_changes_per_game=round(float(a["changes"]), 1)))
    D["B8_s2_headroom_old"] = pd.concat(out, ignore_index=True)
    out = []
    for f in files("mid/*"):
        a = np.load(f); d = cube(a["m"], policy=a["cols"], partner=a["cols"], game=range(80)); d["kind"] = np.where(d.policy == d.partner, "right_specialist", "wrong_specialist"); m = cube(a["merged"], partner=a["cols"], game=range(80)).assign(policy="Merge", kind="Merge"); out.append(pd.concat([d, m]).assign(map=stem(f)))
    D["B9_half_trained_partners_run1"] = pd.concat(out, ignore_index=True)
    out = []
    for f in files("people/*"):
        a = np.load(f); d = cube(a["m"], policy=a["rows"], partner=a["cols"], game=range(40)); d["kind"] = np.where(d.policy == d.partner, "right_specialist", np.where(d.policy == "merged", "Merge", np.where(d.policy == "start", "start_E3T", "wrong_specialist"))); out.append(d.assign(map=stem(f)))
    D["B10_people_clones"] = pd.concat(out, ignore_index=True)
    d = released("change").rename(columns=dict(a="partner_A", b="partner_B", first="score_with_A")).rename(columns={f"score_part{i}": f"score_with_B_{(i - 1) * 50 + 1}_{i * 50}" for i in range(1, 5)}); d.insert(0, "batch", np.where(d.agent == "HSP", "deck_1222", "rerun_1223"))
    P = {l: np.load(files(f"transplant/{l}-R-sp-1-0")[0])["partner"] for l in L3}; order = {l: list(dict.fromkeys(P[l])) for l in L3}
    for c in ("partner_A", "partner_B"): d[c] = [order[l][i] for l, i in zip(d["map"], d[c])]
    D["B11_C6_partner_change"] = d


# ---------------------------------------------------------------- C: the re-runs after the meeting
def policy(d):
    """'oracle:2' -> oracle, run 2; 'hsp3' -> HSP, checkpoint 3"""
    p = d.pop("policy").astype(str); k = p.str.extract(r"^([a-zA-Z0-9_]*?):?(\d+)$"); d.insert(1, "agent", k[0].map(lambda x: NAME.get(x, {"oracle": "right_specialist", "family": "same_preference_specialist", "generalist": "PPO_generalist", "generalist_RM": "PPO_generalist_20_partners"}.get(x, x)))); d.insert(2, "run_or_checkpoint", k[1].astype(int)); return d
SPEED = {"0": "never", "1": "1/200", "2": "1/50", "3": "1/20", "4": "S2_Reactive"}
def c_rerun():
    out = []
    for f in files("rerun/eval-*"):
        _, l, pool, r, k = stem(f).split("-", 4); a = np.load(f); P = [p for p in dict.fromkeys(np.load(files(f"transplant/{l}-R-sp-1-0")[0])["partner"]) if p.endswith("final" if pool == "R" else "mid")]; own = k in P
        out.append(pd.DataFrame(dict(pool={"R": "fully_trained", "M": "half_trained"}[pool], map=l, run=int(r), policy=k, partner=P, kind=["right_specialist" if p == k else "wrong_specialist" if own else "PPO_generalist" for p in P], games=[80 if p == k or not own else 4 for p in P], mean_score=[float(a["own"]) if p == k else float(s) for p, s in zip(P, a["row"])])))
    D["C1_C9_headroom_3_runs"] = pd.concat(out, ignore_index=True).round(3)
    D["C2_s2_oracle_by_speed"] = pd.concat([policy(table(f, map=stem(f).split("-")[1], partners={"final": "10_fully_trained", "all": "all_20"}[(m := re.match(r"s2(final|all)(\d)", stem(f)))[1]], change_chance_per_step=SPEED[m[2]], partner_changes_per_game=round(float(np.load(f)["changes"]), 1))) for f in files("rerun/s2*") if "s2rm" not in f], ignore_index=True)
    D["C4_ghost_split"] = released("rerun_view")
    D["C7_switching_x_headroom"] = pd.concat([policy(table(f, map=stem(f).split("-")[1], headroom=(m := re.match(r"cross_(high|low)_(fixed|s2)", stem(f)))[1], partner_changes={"fixed": "never", "s2": "S2_Reactive"}[m[2]])) for f in files("rerun/cross_*")], ignore_index=True)
    D["C8_two_games"] = released("rerun_warm")
    out, tv = [], []
    for f in files("probe/*"):
        l, _, m, s = stem(f).split("-"); a = np.load(f)
        out += [dict(map=l, agent=NAME[m], checkpoint=int(s), step=int(t), read_from=w, accuracy=round(float(a["acc"][i, j]), 4)) for i, w in enumerate(("memory", "current_frame")) for j, t in enumerate(a["times"])]
        tv.append(pd.DataFrame(dict(map=l, agent=NAME[m], checkpoint=int(s), partner_index=a["partner"], seat=a["seat"], action_change_same=a["tv"][0], action_change_other=a["tv"][1], action_change_wipe=a["tv"][2])).round(5))
    D["C10_guess_partner_accuracy"] = pd.DataFrame(out); D["C10_action_change_by_game"] = pd.concat(tv, ignore_index=True)


# ---------------------------------------------------------------- D: the five open questions (rerun2.py), only stages that have finished
def d_open():
    log = open(f"{HERE}/logs/rerun2.log").read() if os.path.exists(f"{HERE}/logs/rerun2.log") else ""; done = {s for s in ("self", "warm2", "why", "train2", "s2rm", "test2") if re.search(rf"end   {s} \(exit 0, failed 0\)", log)}
    if "warm2" in done: D["D1_two_games_sensitive"] = pd.concat([table(f, map=(p := stem(f).split("-"))[1], agent=NAME[p[2]], run_or_checkpoint=int(p[3])).rename(columns={f"score_part{i}": f"score_step_{(i - 1) * 50 + 1}_{i * 50}" for i in range(1, 9)}) for f in files("rerun2/warm2-*")], ignore_index=True); D["D1_two_games_sensitive"]["score"] = D["D1_two_games_sensitive"].filter(like="score_step_").sum(axis=1)
    if "self" in done: D["D2_self_play"] = pd.concat([table(f, map=(p := stem(f).split("-"))[1], agent=NAME[p[2]], checkpoint=int(p[3])) for f in files("rerun2/self-*")], ignore_index=True)
    if "test2" in done: D["D3_memory_transplant_new_agents"] = released("rerun2_transplant", "run")
    if "why" in done:
        out = []
        for f in files("rerun2/why*"):
            k, l, p = stem(f).split("-"); a = np.load(f); d = table(f, map=l, change_chance_per_step=SPEED[k[3]], part=int(p)); e = a["events"]
            for i, w in enumerate(("agent", "partner")):
                for j, v in enumerate(("take_onion", "fill_pot", "take_dish", "take_soup", "deliver")): d[f"{w}_{v}"] = e[:, i, j]
            out.append(d)
        d = pd.concat(out, ignore_index=True); d["method"] = d.method.map(NAME); d = d.rename(columns={f"score_part{i}": f"score_q{i}" for i in range(1, 5)}); d["score"] = d.filter(like="score_q").sum(axis=1); D["D5_why_hsp_drops"] = d.rename(columns=dict(method="agent", seed="checkpoint", reset="memory_erased_at_change", still="steps_standing_still", same_side="steps_on_same_job", both_have_side="steps_both_have_a_job", longest_pause="longest_time_without_work")).drop(columns="bumps", errors="ignore")
    if "s2rm" in done: D["D6_s2_oracle_20_partners"] = pd.concat([policy(table(f, map=stem(f).split("-")[1], partners="all_20", change_chance_per_step=SPEED[stem(f)[4]], partner_changes_per_game=round(float(np.load(f)["changes"]), 1))) for f in files("rerun/s2rm*")], ignore_index=True)
    log = open(f"{HERE}/logs/budget.log").read() if os.path.exists(f"{HERE}/logs/budget.log") else ""
    if all(re.search(rf"end   (again_)?{s} \(exit 0, failed 0\)", log) for s in ("eval", "eval4")):
        done.add("budget"); out = []
        for f in files("budget/eval-*") + files("budget/wrong-*"):
            _, l, k, x, r = stem(f).split("-"); a = np.load(f); out.append(cube(a["score"], partner=a["partner"], game=range(a["score"].shape[1])).assign(map=l, agent="PPO_generalist" if k == "generalist" else "right_specialist" if stem(f).startswith("eval") else "wrong_specialist", trained_with="all 10" if k == "generalist" else k, training={"1x": "normal", "2x": "twice", "4x": "four_times"}[x], run=int(r)))
        D["D7_training_length"] = pd.concat(out, ignore_index=True)
        if re.search(r"end   (again_)?s2 \(exit 0, failed 0\)", log):
            d = pd.concat([table(f, map=stem(f).split("-")[1], change_chance_per_step=SPEED[stem(f)[8]], partner_changes_per_game=round(float(np.load(f)["changes"]), 1)) for f in files("budget/s2budget*")], ignore_index=True); p = d.pop("policy").astype(str).str.extract(r"^(\w+?):?(\d+)$"); c = p[1].astype(int)
            d.insert(1, "agent", p[0].map({"oracle": "right_specialist", "generalist": "PPO_generalist"})); d.insert(2, "training", (c // 10).map({0: "normal", 2: "twice", 4: "four_times"})); d.insert(3, "run", c % 10); D["D7_s2_oracle_longer_training"] = d
    return done


def curves():
    out = []; add = lambda f, net, run, l, k: out.append(pd.DataFrame(dict(map=l, network=net, partner=k, run=run, iteration=np.arange(1, len(c := torch.load(f, weights_only=True)["curve"]) + 1), mean_training_score=np.round(c, 2))))
    for r in (1, 2, 3):
        for f in sorted(glob.glob(f"{RES}/specialist/{'' if r == 1 else f'run{r}/'}*.pt")):
            l, k = os.path.basename(f)[:-3].split("-"); g = k.startswith("generalist"); add(f, "PPO_generalist" if g else "specialist", r, l, {"generalist": "10 fully trained", "generalist_M": "10 half trained", "generalist_RM": "all 20", "generalist_H": "6 people clones"}.get(k, k))
    for f in sorted(glob.glob(f"{RES}/distill/*.pt")):
        l, w, r = os.path.basename(f)[:-3].split("-")[:3]
        if w in ("w0", "w400"): add(f, {"w0": "Merge", "w400": "GRU"}[w], int(r), l, "10 fully trained")
    for f in sorted(glob.glob(f"{RES}/rerun2/*.pt")): l, k, r = os.path.basename(f)[:-3].split("-"); add(f, NAME[k], int(r), l, "10 fully trained")
    if "D7_training_length" in D:
        for f in sorted(glob.glob(f"{RES}/budget/*.pt")): l, k, x, r = os.path.basename(f)[:-3].split("-"); add(f, ("PPO_generalist" if k == "generalist" else "specialist") + {"2x": "_twice", "4x": "_four_times"}[x], int(r), l, "10 fully trained" if k == "generalist" else k)
    D["training_curves"] = pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- the main numbers again, from the CSV files only
def mean(d, by, v="score"): return d.groupby(["map"] + by)[v].mean().groupby(by).mean() if by else d.groupby("map")[v].mean().mean()          # first within a map, then over the maps
def check():
    R = {k: pd.read_csv(f"{PK}/data/{k}.csv") for k in D if not k.endswith(".gz")}; C = []; add = lambda n, what, new, old: C.append((n, what, round(float(new), 1), old))
    a = R["A1_s2_ranking"].rename(columns=dict(layout="map")); q = mean(a, ["pool", "method"], "reward"); add("A1", "MEP，官方隊友", q["R", "mep"], 184.7); add("A1", "E3T，S2 Reactive", q["Reactive", "e3t"], 169.1); add("A1", "HSP，S2 Reactive", q["Reactive", "hsp"], 140.2)
    add("A2", "真人換主要工作的比例，random1（%）", 100 * R["A2_human_segments"].groupby("layout").SR.mean()["random1"], 47.8)
    t = mean(R["B1_memory_transplant"], ["agent", "cond"]).unstack(); m = t.loc[MEM].mean(); add("B1", "Same − Other，五種平均", m.same - m.other, 4.8); add("B1", "Same − Other，HSP", t.same["HSP"] - t.other["HSP"], 13.7); add("B1", "Own − Ghost，五種平均", m.own - m.ghost, 45.1)
    t = mean(R["B2_C5_late_memory"], ["agent", "cond"]).unstack(); g = t.same_late - t.other_late; add("B2", "舊記憶的 Same − Other，HSP", g["HSP"], 9.5); add("C5", "舊記憶的 Same − Other，其他四種平均", g.drop("HSP").mean(), 2.2)
    t = mean(R["B4_specialist_matrix_run1"], ["kind"]); add("B4", "拿對的 Specialist", t["right_specialist"], 253.0); add("B4", "拿錯的 Specialist", t["wrong_specialist"], 106.0)
    f = R["B6_C3_gru_and_merge"]; f = f[f.partner.str.endswith("final")]; t = mean(f, ["agent", "run", "cond"]).unstack(); add("B4", "Merge，3 次平均", t.own["Merge"].mean(), 234.5); g = t.loc["GRU"]; add("B6", "GRU 的 Same − Other，第 1 次", (g.same - g.other)[1], 21.6); add("C3", "GRU 的 Same − Other，3 次平均", (g.same - g.other).mean(), 17.7)
    t = mean(R["B6_bayesian"], ["cond"]); add("B6", "Bayesian 的 Own − Other", t.own - t.other, 141.0)
    t = mean(R["B9_half_trained_partners_run1"], ["kind"]); add("B9", "拿對的 Specialist − Merge", t["right_specialist"] - t["Merge"], 12.8)
    t = mean(R["B10_people_clones"], ["kind"]); add("B10", "拿對的 Specialist − Merge", t["right_specialist"] - t["Merge"], 4.6)
    c = R["B11_C6_partner_change"]; c["after"] = c.filter(like="score_with_B").sum(axis=1); t = mean(c, ["agent", "cond"], "after").unstack(); g = t.new - t.old; add("B11", "記得對的人 − 記得舊的人，HSP", g["HSP"], -0.6); add("C6", "記得對的人 − 記得舊的人，其他四種平均", g.drop("HSP").mean(), -0.4)
    h = R["C1_C9_headroom_3_runs"]; t = h.groupby(["pool", "kind", "run", "map", "partner"]).mean_score.mean().groupby(["pool", "kind"]).mean(); add("C1", "拿對的 Specialist", t["fully_trained", "right_specialist"], 250.4); add("C1", "PPO Generalist", t["fully_trained", "PPO_generalist"], 230.6); add("C1", "Headroom", t["fully_trained", "right_specialist"] - t["fully_trained", "PPO_generalist"], 19.7); add("C9", "Headroom，練到一半的隊友", t["half_trained", "right_specialist"] - t["half_trained", "PPO_generalist"], 9.5)
    s = R["C2_s2_oracle_by_speed"]; t = mean(s[s.partners == "10_fully_trained"], ["agent", "change_chance_per_step"]).unstack(0); g = t["right_specialist"] - t["PPO_generalist"]
    for k, o in (("never", 18.1), ("1/200", 9.4), ("1/50", 9.5), ("1/20", -.3), ("S2_Reactive", -2.6)): add("C2", f"認識隊友值幾分，換人速度 {k}", g[k], o)
    t = mean(R["C4_ghost_split"], ["agent", "cond"]).unstack(); m = t.loc[MEM].mean(); add("C4", "只有眼前錯，五種平均", m.own - m.now, 36.9); add("C4", "只有記憶錯，五種平均", m.msame - m.mother, 4.9); add("C4", "只有記憶錯，HSP", t.msame["HSP"] - t.mother["HSP"], 11.1)
    t = mean(R["C7_switching_x_headroom"], ["agent", "headroom", "partner_changes"]).unstack(0); g = t.E3T - t.MEP; add("C7", "E3T − MEP，隊友會換的影響", (g.xs("S2_Reactive", level=1) - g.xs("never", level=1)).mean(), 32.7); add("C7", "E3T − MEP，值得認識的影響", (g["high"] - g["low"]).mean(), 8.2)
    t = mean(R["C8_two_games"], ["agent", "cond"]).unstack(); g = t.known - t.unknown; add("C8", "同一人 − 不同人，公開的五種平均", g[MEM].mean(), .3); add("C8", "同一人 − 不同人，GRU", g["GRU"], 2.3)
    p = R["C10_guess_partner_accuracy"]; t = 100 * p[p.step >= 100].groupby("read_from").accuracy.mean(); add("C10", "用記憶猜對（%）", t["memory"], 14.1); add("C10", "只看當下猜對（%）", t["current_frame"], 12.3)
    if "D1_two_games_sensitive" in R:
        d = R["D1_two_games_sensitive"]; t = mean(d, ["agent", "cond"]).unstack(); g = t.known - t.unknown; add("D1", "同一人 − 不同人，整局，Bayesian", g["Bayesian"], 2.0); add("D1", "同一人 − 不同人，整局，公開的五種平均", g[MEM].mean(), -.1)
    if "D2_self_play" in R: t = mean(R["D2_self_play"], ["agent"]); add("D2", "和自己玩，COLE", t["COLE"], 356.0); add("D2", "和自己玩，E3T", t["E3T"], 205.3)
    if "D3_memory_transplant_new_agents" in R:
        d = R["D3_memory_transplant_new_agents"]; t = mean(d[d.partner.str.endswith("final")], ["agent", "cond"]).unstack(); g = t.same - t.other; add("D3", "Same − Other，沒有東西可記的 GRU", g["GRU_no_partner_info"], -.6); add("D3", "Same − Other，用 PPO 練的 GRU", g["GRU_PPO"], -.7); add("D3", "用 PPO 練、關掉記憶的分數", t.own["GRU_PPO_memory_off"], 254.6)
    if "D5_why_hsp_drops" in R:
        d = R["D5_why_hsp_drops"]; d = d[d.memory_erased_at_change.astype(int) == 0]; t = mean(d, ["agent", "change_chance_per_step"]).unstack(); add("D5", "隊友從不換到 S2，HSP 掉幾分", t["never"]["HSP"] - t["S2_Reactive"]["HSP"], 39.4); add("D5", "隊友從不換到 S2，MEP 掉幾分", t["never"]["MEP"] - t["S2_Reactive"]["MEP"], 17.9)
    if "D6_s2_oracle_20_partners" in R:
        t = mean(R["D6_s2_oracle_20_partners"], ["agent", "change_chance_per_step"]).unstack(0); g = t["right_specialist"] - t["PPO_generalist_20_partners"]; add("D6", "認識隊友值幾分，不換人", g["never"], 12.4); add("D6", "認識隊友值幾分，S2 Reactive", g["S2_Reactive"], -5.5)
    if "D7_s2_oracle_longer_training" in R:
        t = mean(R["D7_training_length"], ["agent", "training"]); a, b = t["right_specialist", "twice"], t["PPO_generalist", "four_times"]; add("D7", "Specialist，兩倍", a, 265.5); add("D7", "PPO Generalist，四倍", b, 255.5); add("D7", "認識隊友值幾分，各玩 1,920 局", a - b, 10.0); add("D7", "拿錯 Specialist，兩倍", t["wrong_specialist", "twice"], 106.1); add("D7", "認識隊友值幾分，兩邊都兩倍", a - t["PPO_generalist", "twice"], 19.0)
        t = mean(R["D7_s2_oracle_longer_training"], ["agent", "training", "change_chance_per_step"]); g = t["right_specialist", "twice"] - t["PPO_generalist", "four_times"]; add("D7", "認識隊友值幾分，不換人", g["never"], 11.4); add("D7", "認識隊友值幾分，S2 Reactive", g["S2_Reactive"], 0.3)
    return pd.DataFrame(C, columns=["id", "what", "csv", "reported"])


if __name__ == "__main__":
    a_s2(); b_deck(); c_rerun(); done = d_open(); curves(); shutil.rmtree(PK, ignore_errors=True); os.makedirs(f"{PK}/data")
    for k, d in D.items():
        if k.endswith(".gz"): d.to_csv(f"{PK}/data/{k[:-3]}.csv.gz", index=False, compression=dict(method="gzip", mtime=0)); continue
        head = [c for c in ("batch", "pool", "map", "layout") if c in d]; ints(d)[head + [c for c in d if c not in head]].to_csv(f"{PK}/data/{k}.csv", index=False)
    C = check(); C["ok"] = (C.csv - C.reported).abs() < .55; print(C.to_string()); print("differences:", int((~C.ok).sum())); n = {k: len(d) for k, d in D.items()}; print(n, "finished stages:", sorted(done))
    q = D["B6_C3_gru_and_merge"]; late, sw, hd = D["B2_C5_late_memory"].batch, D["B11_C6_partner_change"].batch, D["C1_C9_headroom_3_runs"].pool          # rows that belong to one experiment when a file holds two
    n["rows"] = dict(B2=sum(late == "deck_1222"), C5=sum(late == "rerun_1223"), B11=sum(sw == "deck_1222"), C6=sum(sw == "rerun_1223"), C1=sum(hd == "fully_trained"), C9=sum(hd == "half_trained"), B4=n["B4_specialist_matrix_run1"] + sum(q.agent != "GRU"), B6=n["B6_bayesian"] + sum((q.agent == "GRU") & (q.batch == "deck_1222")), C3=sum((q.agent == "GRU") & (q.batch == "rerun_1223")))
    import package_text; open(f"{PK}/README.md", "w", encoding="utf-8").write(package_text.readme(n, C, done))
    z = f"{ROOT}/Group15_data_package.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as q:
        for f in sorted(glob.glob(PK + "/**", recursive=True)) + [f"{ROOT}/docs/claude/{x}" for x in ("TA_RERUN.pdf", "PREREG.md", "REPORT.md")]:          # the README links to these three
            if os.path.isfile(f): q.write(f, os.path.relpath(f, ROOT))
    print("csv MB", round(sum(os.path.getsize(f) for f in glob.glob(PK + "/data/*")) / 1e6, 1), "| zip MB", round(os.path.getsize(z) / 1e6, 1))
