"""Audit the matched control, retain comparisons locally and package only filtered results."""
from zipfile import ZipFile, ZIP_DEFLATED
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from active_rank import OUT, BASE
from player_split import read
from s2_refine import digest
from s2_rank_analysis import score_grid
from s2_validate import atomic_csv


def verify(root):
    src = root/"ranking"
    assert read(src/"result.json")["episodes_sha256"]==digest(src/"episodes.csv")
    df = pd.read_csv(src/"episodes.csv")
    score_grid(df)
    keys = ["layout","method","ego_seed","ego_pos","rep","pool"]
    actual = df.set_index(keys).sort_index()
    original = pd.read_csv(BASE/"ranking/episodes.csv").set_index(keys).sort_index()
    assert original.episode_seed.equals(actual.episode_seed)
    assert actual.query("pool!='S5'").equals(original.query("pool!='S5'"))
    scores = pd.read_csv(src/"method_scores.csv")
    align = pd.read_csv(src/"alignment.csv")
    for l,table in scores.groupby("layout"):
        mean = table.pivot(index="method",columns="pool",values="score")
        observed = df if l=="all_equal" else df[df.layout==l]
        raw = observed.pivot_table(index="method",columns="pool",values="reward")
        np.testing.assert_allclose(mean[raw.columns],raw)
        np.testing.assert_allclose(mean.S2,(raw.Stochastic+raw.Reactive)/2)
        for row in align[align.layout.eq(l)].itertuples():
            for other,stat in [(mean.S5,row.tau_s5),(mean.R,row.tau_R)]:
                assert np.isclose(kendalltau(mean[row.pool],other)[0],stat)
            assert np.isclose(spearmanr(mean[row.pool],mean.S5)[0],row.rho_s5)
    return actual.query("pool=='S5'").reward


def report():
    current = verify(OUT)
    control = verify(OUT/"control")
    changes = current.ne(control).groupby(level="layout").sum()
    assert changes.random1==0 and changes.random3>0 and changes.unident_s>0
    print("Changed S5 rewards against matched control",changes.to_dict())
    roots = dict(original=BASE,complete=OUT/"control",filtered=OUT)
    comparison = OUT/"comparison"
    comparison.mkdir(exist_ok=True)
    for name in ("aggregation_sensitivity","alignment","method_scores"):
        rows = [pd.read_csv(root/f"ranking/{name}.csv").assign(version=label) for label,root in roots.items()]
        atomic_csv(pd.concat(rows,ignore_index=True),comparison/(name+".csv"))
    for filename in ("validation/core.csv","replication/core.csv","iff/error_rates.csv"):
        rows = [pd.read_csv(root/filename).assign(version=label) for label,root in roots.items() if label!="complete"]
        atomic_csv(pd.concat(rows,ignore_index=True),comparison/filename.replace('/','_'))
    seg = pd.read_csv(OUT/'segments.csv')
    audit = seg.groupby(['role','layout']).agg(complete=('keep','size'),kept=('keep','sum')).reset_index()
    audit['removed'] = audit.complete-audit.kept
    audit['tail_steps'] = pd.read_csv(OUT/'tails.csv').groupby(['role','layout']).tail_steps.sum().values
    assert len(seg)==156 and seg.keep.sum()==142 and audit.removed.sum()==14
    atomic_csv(audit, OUT/'filter_counts.csv')
    s5 = []
    for label,root in roots.items():
        for layout,stats in read(root/'s5/validation.json')['layouts'].items():
            s5.append(dict(version=label,layout=layout,**{k:v for k,v in stats.items() if 'trial_ids' not in k}))
    t = pd.DataFrame(s5)
    atomic_csv(t,comparison/'s5.csv')
    atomic_csv(t[t.version.eq('filtered')].drop(columns=['version','verified_orientation_changes'],errors='ignore'),OUT/'s5/metrics.csv')
    atomic_csv(pd.read_csv(OUT/'sensitivity/omission_ratios.csv').drop(columns='omitted_trials'),OUT/'sensitivity/omissions.csv')
    time = datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y-%m-%d %H:%M')
    summary = f"""# Group 15 | Inactive Player Filtering
{time} Asia/Taipei

This retrospective sensitivity analysis uses hh2019.csv.gz and the frozen player-disjoint split. The same participants have contributed to earlier analyses. No new independent human test was collected.

Both seats are excluded from any non-overlapping 400-step segment where either seat records STAY on every step. The filter leaves ordinary idling, slow actions and zero scores eligible. Of 156 complete segments, 142 remain. Incomplete tails are outside the analysis, including 1,059 training and 48 test steps for S5. The four retained counts are 36 calibration, 34 validation, 38 S5 training and 34 S5 test segments.

## Partner realism
SR-only calibration on seeds 1–2 returned the same settings. Validation used seeds 3–4. Each core ratio divides the median sampled Wasserstein distance by the 95th percentile of 500 human split halves. Combined S2 samples both components with equal probability. R passes 3/9, both components and Combined S2 pass 8/9. Combined S2 misses SI on unident_s at 1.050. Replication changes simulation seeds and reuses the human reference, passing 9/9. Omitting one validation pair at a time gives 7–9 passes. Diagnostic measures are descriptive.

## Capability shift
The S3 file summarizes the same 34 retained validation segments. Empty-handed interactions facing the serving tile and pickup-to-delivery steps on the most frequent matching route are descriptive only. The route key holds pickup pose, ordered non-STAY moves and delivery pose. No S3 agent rankings were evaluated here.

## Exploratory ranking
We fitted only the three S5 behavior clones for 15 epochs with seed 2019. Test actions measure prediction quality. S5 is a proxy for human collaboration. The ranking covers seven frozen methods, five seeds, three layouts, two seats, 20 repeats and four simulated pools. All 4,200 S5 episodes were regenerated. R and the two S2 components reuse 12,600 unchanged episodes. S2 averages its components. Score-first Kendall tau-b against S5 is 0.714 for both R and S2. Mean per-layout tau-b is 0.651 for R and 0.587 for S2. The paired difference is -0.063 with a 95% interval of [-0.222, 0.254]. The 5,000 paired bootstrap draws resample checkpoint seeds and repetitions with the proxy fixed. An alignment advantage is unproven.

## Adaptation probe
The filtered validation team-score 75th percentiles are 6, 5 and 10 soups on random1, random3 and unident_s. We rescored 1,440 unchanged probe episodes. Without added action noise, the random-role probe passes 65.0% and 70.8% of games with Stochastic and Reactive partners. A high score alone cannot establish adaptation.
"""
    (OUT/'REPORT.md').write_text(summary)
    paths = ['REPORT.md','filter_counts.csv','s5/metrics.csv','s3/validation.csv','sensitivity/omissions.csv',
             'validation/noise_ceiling.csv','calibration/noise_ceiling.csv','frozen.json','iff/result.json',
             'iff/error_rates.csv','iff/paired_effects.csv','iff/episodes.csv','ranking/alignment.csv',
             'ranking/aggregation_sensitivity.csv','ranking/method_scores.csv','ranking/episodes.csv','ranking/result.json']
    for stage in ['validation','replication']:
        paths.extend([f'{stage}/core.csv',f'{stage}/tiers.csv',f'{stage}/combined_{stage}.csv'])
    z = OUT/'Group15_Filtered_20261215.zip'
    with ZipFile(z,'w',compression=ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(OUT/path,path)
        archive.writestr('SHA256SUMS',''.join(f'{digest(OUT/path)}  {path}\n' for path in paths))
    with ZipFile(z) as archive:
        assert archive.testzip() is None
    print('Archive verified',time,z.stat().st_size,digest(z))


if __name__=='__main__':
    report()
