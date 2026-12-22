"""Reliability estimates with fixed follow-up and dyad/family clustered uncertainty."""
import argparse
import json
from itertools import combinations
from pathlib import Path
import gzip

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RATIOS = {
    "invalid_per_interaction": ("invalid", "interactions"),
    "suspected_per_step": ("suspected", "steps"),
    "suspected_per_active": ("suspected", "active"),
    "suspected_per_interaction": ("suspected", "interactions"),
    "strict_per_interaction": ("strict", "interactions"),
    "suspect_context_per_active": ("suspected", "active"),
    "restricted_recovery_steps": ("latency30", "fixed"),
    "strict_opportunities_per_400": ("strict_opportunity", "steps"),
    "teammate_first_per_400": ("teammate_first", "steps"),
    "broad_candidate_per_400": ("opportunity_screen", "steps"),
}
JOIN = ["group", "layout", "actor", "unit", "anchor", "game", "seat", "window"]


def calc_rate(a, den, scale=1):
    return np.divide(a*scale, den, out=np.full_like(np.asarray(a), np.nan, dtype=float), where=den>0)


def summarize_block(d, rng, draws, prefix=None, only=None):
    results = []
    metrics = RATIOS if only is None else {k: RATIOS[k] for k in only}
    for k, (numerator, denominator) in metrics.items():
        scale = 400 if k.endswith("per_400") else 1
        units = d.groupby("unit")[[numerator, denominator]].sum()
        usable = units[denominator]>0
        num = units[numerator].to_numpy()
        den = units[denominator].to_numpy()
        picks = rng.integers(len(units), size=(draws, len(units)))
        dist = calc_rate(num[picks].sum(axis=1), den[picks].sum(axis=1), scale)
        point = calc_rate(num.sum(), den.sum(), scale).item()
        units_q = calc_rate(num[usable], den[usable], scale)
        if usable.any():
            lo, hi = np.nanquantile(dist, [.025,.975])
            q25, mid, q75 = np.quantile(units_q,[.25,.5,.75])
        else:
            lo,hi,q25,mid,q75 = (np.nan,)*5
        results.append((dict((prefix or {}) | dict(
            metric=k, numerator=int(num.sum()), denominator=int(den.sum()), valid_units=int(usable.sum()),
            windows=len(d), value=point, lo=lo, hi=hi, unit_q25=q25, unit_median=mid, unit_q75=q75,
        )), dist))
    return results


def group_profiles(w, rec):
    r = rec.copy()
    r["fixed"] = r.fixed_followup.astype(int)
    r["latency30"] = np.where(r.fixed_followup, r.latency.fillna(30), 0)
    r["strict_opportunity"] = r.strict_candidate.astype(int)
    r["teammate_first"] = r.observed_teammate_first.astype(int)
    r["opportunity_screen"] = (r.strict_candidate | r.observed_teammate_first | r.unknown_own_recovery).astype(int)
    r["linked"] = 1
    r["censored"] = r.status.eq("right_censored")
    cols=["fixed","latency30","strict_opportunity","teammate_first","opportunity_screen","linked","censored"]
    j = r.groupby(JOIN)[cols].sum().reset_index()
    return w.merge(j,on=JOIN,how="left",validate="one_to_one").fillna({k:0 for k in cols})


def standardized(c, rng, draws, required=("Human","R","B")):
    """Fix weights to human attempt exposures on strata with enough shared support."""
    groups={}
    for name,d in c.groupby("group"):
        groups[name]=d.pivot_table(index="unit",columns=["context","cargo"],values=["suspected","active"],aggfunc="sum",fill_value=0)
    if not all(g in groups for g in required):
        return [], []
    support = None
    for t in groups.values():
        yes = set(t["active"].columns[t["active"].sum()>=100])
        support = yes if support is None else support & yes
    keys=sorted(support)
    hw=groups["Human"]["active"][keys].sum()
    weights=(hw/hw.sum()).to_numpy()
    results=[]
    distributions={}
    for name,t in groups.items():
        raw=t["suspected"].reindex(columns=keys,fill_value=0).to_numpy()
        exposure=t["active"][keys].to_numpy()
        indices=rng.integers(len(t),size=(draws,len(t)))
        bnum=raw[indices].sum(axis=1)
        bden=exposure[indices].sum(axis=1)
        b=calc_rate(bnum,bden)@weights
        point=calc_rate(raw.sum(axis=0), exposure.sum(axis=0))@weights
        lo,hi=np.nanquantile(b,[.025,.975])
        results.append(dict(group=name,estimate=point,lo=lo,hi=hi,active_on_support=int(exposure.sum()),
                            errors_on_support=int(raw.sum()),units=len(t),strata=len(keys)))
        distributions[name]=(point,b)
    differences=[]
    for a,b in combinations(distributions,2):
        e,x=distributions[a]; f,y=distributions[b]
        lo,hi=np.nanquantile(x-y,[.025,.975])
        differences.append(dict(a=a,b=b,difference=e-f,lo=lo,hi=hi))
    return results,differences


def cases_review(src, out):
    rows=[]
    with gzip.open(src/"audit_cases.jsonl.gz","rt") as f:
        for line in f:
            x=json.loads(line)
            i=x["seat"]
            a,b=(x[k]["players"][i]["held_object"] for k in ("state","next_state"))
            obj=lambda z: "empty" if z is None else z["name"]
            before, after=obj(a),obj(b)
            coords=x["details"]["target"]
            at=lambda state: next((o for o in state["objects"] if o["position"]==coords), None)
            o0,o1=at(x["state"]),at(x["next_state"])
            other_interact=x["actions"][1-i]=="interact"
            check={"effective":"holder_changed" if before!=after else "target_state_changed" if o0!=o1 else "recheck",
                   "contested":"shared_target_requires_state_check","cooking_wait":"premature_plating_has_wait_explanation"}.get(
                x["code"],"incompatible_input_intent_unknown" if x["code"] in
                ("facing_floor","hands_full_at_dispenser","serving_without_soup","incompatible_pot_item")
                else "empty_or_occupied_target_may_change_later")
            rows.append({k:x[k] for k in JOIN+["step","context","code"]} | dict(
                target=coords, held_before=before, held_after=after, other_interact=other_interact,
                other_action=x["actions"][1-i], target_before=json.dumps(o0),target_after=json.dumps(o1),audit=check,
            ))
    pd.DataFrame(rows).to_csv(out/"case_review.csv",index=False)


def additional_checks(x, r, rng, draws, out):
    """Keep the mask ablation paired and recovery sensitivity observational."""
    ring=x[x.layout.eq("coordination_ring") & x.group.isin(("R","R no mask"))]
    if ring.group.nunique()==2:
        ids=["actor","unit","anchor","game","seat","window"]
        off=ring[ring.group.eq("R no mask")]
        on=ring[ring.group.eq("R")]
        paired=on.merge(off,on=ids,validate="one_to_one",suffixes=("_on","_off"))
        assert len(paired)==len(off)
        rows=[]
        for metric,(num,den) in RATIOS.items():
            if metric not in ("invalid_per_interaction","suspected_per_step","suspected_per_active",
                              "suspected_per_interaction","strict_per_interaction","restricted_recovery_steps"):
                continue
            keys=[num+"_on",den+"_on",num+"_off",den+"_off"]
            f=paired.groupby("unit")[keys].sum().to_numpy()
            b=f[rng.integers(len(f),size=(draws,len(f)))].sum(axis=1)
            dist=calc_rate(b[:,2],b[:,3])-calc_rate(b[:,0],b[:,1])
            lo,hi=np.nanquantile(dist,[.025,.975]) if np.isfinite(dist).any() else (np.nan,np.nan)
            n1,d1,n2,d2=f.sum(axis=0)
            rows.append(dict(metric=metric,on_num=n1,on_den=d1,off_num=n2,off_den=d2,
                             difference=calc_rate(n2,d2)-calc_rate(n1,d1),lo=lo,hi=hi,
                             clusters=len(f),windows_per_arm=len(paired)))
        pd.DataFrame(rows).to_csv(out/"paired_mask_ablation.csv",index=False)

    if "control_fixed" in r:
        matched=r[r.control_fixed & r.fixed_followup].copy()
        matched["difference"]=matched.latency.fillna(30)-matched.control_latency.fillna(30)
        records=[]
        for (layout,group),d in matched.groupby(["layout","group"]):
            t=d.groupby("unit").difference.agg(["sum","size"]).to_numpy()
            bs=t[rng.integers(len(t),size=(draws,len(t)))].sum(axis=1)
            lo,hi=np.quantile(bs[:,0]/bs[:,1],[.025,.975])
            records.append(dict(layout=layout,group=group,matched_groups=len(d),units=len(t),
                                difference=d.difference.mean(),lo=lo,hi=hi))
        pd.DataFrame(records).to_csv(out/"context_matched_recovery.csv",index=False)


def plot(summary,out):
    m=["suspected_per_step","suspected_per_interaction","restricted_recovery_steps","strict_opportunities_per_400"]
    t=summary[summary.layout.eq("coordination_ring") & summary.anchor.eq("all")].set_index(["metric","group"])
    fig,axs=plt.subplots(1,4,figsize=(13,3.4),layout="constrained")
    names=["Human","R","B"]
    labels=["Suspected inputs / step","Suspected inputs / interaction","30-step restricted recovery","Strict opportunities / 400 steps"]
    for a,k,title in zip(axs,m,labels):
        vals=t.loc[k].reindex(names)
        factor=100 if "suspected" in k else 1
        mean,lo,hi=vals.value*factor,vals.lo*factor,vals.hi*factor
        error=np.maximum(0,np.array([mean-lo,hi-mean]))
        a.errorbar(names,mean,yerr=error,fmt="o",capsize=4,color="#286071")
        a.set_title(title,fontsize=9)
        if factor==100:
            a.set_ylabel("%")
        a.grid(axis="y",alpha=.2)
    fig.savefig(out/"comparison.png",dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    w=pd.read_csv(a.source/"player_windows.csv",dtype={"actor":str,"unit":str})
    c=pd.read_csv(a.source/"context_exposure.csv",dtype={"actor":str,"unit":str})
    r=pd.read_csv(a.source/"task_recovery.csv",dtype={"actor":str,"unit":str})
    x=group_profiles(w,r)
    rng=np.random.default_rng(21645)
    draws=4000
    primary=["invalid_per_interaction","suspected_per_step","suspected_per_active","suspected_per_interaction",
             "strict_per_interaction","restricted_recovery_steps","strict_opportunities_per_400",
             "teammate_first_per_400","broad_candidate_per_400"]
    estimates=[]; boot={}
    for (layout,name),d in x.groupby(["layout","group"]):
        for anchor,z in [("all",d),*list(d.groupby("anchor"))]:
            for row, dist in summarize_block(z,rng,draws,dict(layout=layout,group=name,anchor=anchor),primary):
                estimates.append(row)
                if anchor=="all": boot[(layout,name,row["metric"])]=row["value"],dist
    summary=pd.DataFrame(estimates)
    summary.to_csv(a.out/"comparison.csv",index=False)
    delta=[]
    for layout in x.layout.unique():
        names=x[x.layout==layout].group.unique()
        for k in primary:
            for left,right in combinations(sorted(names),2):
                a0,d0=boot[layout,left,k]
                a1,d1=boot[layout,right,k]
                vals=d0-d1
                lo,hi=np.nanquantile(vals,[.025,.975]) if np.isfinite(vals).any() else (np.nan,np.nan)
                delta.append(dict(layout=layout,metric=k,left=left,right=right,difference=a0-a1,lo=lo,hi=hi,
                                  paired=False))
    pd.DataFrame(delta).to_csv(a.out/"differences.csv",index=False)
    ring=c[c.layout.eq("coordination_ring")]
    strata=[]
    for (group,ctx,item), z in ring.groupby(["group","context","cargo"]):
        for row,_ in summarize_block(z,rng,draws,dict(group=group,context=ctx,cargo=item),
                                     ["suspect_context_per_active","suspected_per_interaction"]):
            strata.append(row)
    pd.DataFrame(strata).to_csv(a.out/"context_rates.csv",index=False)
    st, st_diff=standardized(ring,rng,draws)
    pd.DataFrame(st).to_csv(a.out/"context_standardized.csv",index=False)
    pd.DataFrame(st_diff).to_csv(a.out/"context_standardized_differences.csv",index=False)
    # Apply the official pre-state INTERACT feasibility rules equally to all
    # groups, preserving early/full-pot taps while removing structural zeros.
    mask_bans={"facing_floor","hands_full_at_dispenser","serving_without_soup",
               "counter_no_transfer","incompatible_pot_item"}
    allowed=ring[~ring.context.isin(mask_bans)]
    common=[]
    for group, z in allowed.groupby("group"):
        for row,_ in summarize_block(z,rng,draws,dict(group=group),
                                      ["suspected_per_active","suspected_per_interaction"]):
            common.append(row)
    pd.DataFrame(common).to_csv(a.out/"mask_compatible_rates.csv",index=False)
    common, diff=standardized(allowed,rng,draws)
    pd.DataFrame(common).to_csv(a.out/"mask_compatible_standardized.csv",index=False)
    pd.DataFrame(diff).to_csv(a.out/"mask_compatible_differences.csv",index=False)
    common, diff=standardized(allowed[allowed.group.isin(("Human","R"))],rng,draws,("Human","R"))
    pd.DataFrame(common).to_csv(a.out/"human_r_common_support.csv",index=False)
    pd.DataFrame(diff).to_csv(a.out/"human_r_common_support_difference.csv",index=False)
    r.groupby(["layout","group","phase","status"]).agg(events=("step","size"),fixed=("fixed_followup","sum"),
        strict=("strict_candidate","sum"),teammate_first=("observed_teammate_first","sum"),
        conflict=("original_task_conflict","sum"),blocked=("path_blocked","sum"),
        completed_latency_median=("latency","median")).reset_index().to_csv(a.out/"recovery_outcomes.csv",index=False)
    x.to_csv(a.out/"analysis_windows.csv",index=False)
    additional_checks(x,r,rng,draws,a.out)
    k=[z for z in w if z.startswith("kind_")]
    w.groupby(["layout","group","anchor"])[k].sum().reset_index().to_csv(a.out/"taxonomy_counts.csv",index=False)
    cases_review(a.source,a.out)
    plot(summary,a.out)
    print(summary.query('layout=="coordination_ring" and anchor=="all"').round(5).to_string(index=False))


if __name__=="__main__":
    main()
