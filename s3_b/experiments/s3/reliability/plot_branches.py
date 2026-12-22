"""Plot paired B compensation and whole-rollout performance."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    d=pd.read_csv(a.root/"compensation/effects.csv")
    cells=pd.read_csv(a.root/"policy_check/old_factorial_cells.csv")
    fig,ax=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    for i,name in enumerate(("all","eligible_one_away")):
        t=d.query("subgroup==@name and metric=='reward'").set_index("contrast").loc[["normal","delay","B"]]
        ax[0].errorbar(np.arange(3)+(i-.5)*.15,t.estimate,
                      yerr=[t.estimate-t.lo,t.hi-t.estimate],fmt="o",capsize=3,
                      label="All onsets" if i==0 else "One ingredient short")
    ax[0].set(xticks=range(3),xticklabels=["Normal","Equal delay","B"],ylabel="Team points gained in 60 steps")
    ax[0].legend()
    for name,rows in cells.groupby("ego"):
        t=rows.set_index("partner").loc[["base","b_recovery"]]
        ax[1].plot([0,1],t.reward,marker="o",label=name)
    ax[1].set(xticks=[0,1],xticklabels=["Normal","B"],ylabel="Mean team reward per episode")
    ax[1].legend()
    for sub in ax:
        sub.grid(axis="y",alpha=.25)
    fig.savefig(a.root/"compensation_and_policy.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
