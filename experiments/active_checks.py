"""Recompute human references and adaptation probe thresholds after paired filtering."""
import shutil
import numpy as np
import pandas as pd
import player_split as s
import s2_combined as mix
import s2_validate as v
import s2_iff as probe
import player_split_sensitivity as sensitivity
from active_rank import OUT, BASE
from s2_refine import digest, record


def evaluate():
    s.OUT = OUT
    info = pd.read_csv(OUT/'split.csv')
    seg = pd.read_csv(OUT/'segments.csv')
    assert seg.loc[seg.role=='calibration','keep'].all()
    s.calibrate(info)
    assert s.read(OUT/'frozen.json')['settings']==s.read(BASE/'frozen.json')['settings']
    directory = s.reference(info,'validation',seg)
    mix.SOURCE = directory
    h = pd.read_csv(directory/'human_metrics.csv')
    assert not h.idle.eq(1).any()
    for stage,src,tag in [('validation','partners.csv','partners'),('replication','episodes.csv','episodes')]:
        d = OUT/stage
        d.mkdir(exist_ok=True)
        mix.OUT = d
        meta = s.read(BASE/stage/'result.json')
        assert digest(BASE/stage/src) == meta[tag]
        shutil.copyfile(BASE/stage/src,d/src)
        ep = pd.read_csv(d/src,keep_default_na=False)
        assert set(ep.ego_seed) == {3,4}
        mix.analyze(ep,stage)
        if stage=='validation':
            assert digest(s.OLD/'validate.csv') == meta['baseline']
            r = pd.read_csv(s.OLD/'validate.csv',keep_default_na=False).query("group=='R'")
            assert set(r.ego_seed)=={3,4}
            ep = pd.concat([r,ep],ignore_index=True)
        tbl = v.tier_table(directory,ep)
        v.atomic_csv(tbl,d/'tiers.csv')
        ratios = tbl[tbl.tier.eq(1)].pivot(index=['layout','metric'],columns='group',values='ratio')
        ratios['Combined'] = pd.read_csv(d/f'combined_{stage}.csv').set_index(['layout','metric']).ratio
        assert len(ratios)==9 and np.isfinite(ratios.values).all()
        audit = pd.read_csv(BASE/f'sensitivity/stay_audit/{stage}_ratios.csv').set_index(['layout','metric'])
        np.testing.assert_allclose(ratios, audit.loc[ratios.index, ratios.columns])
        v.atomic_csv(ratios.reset_index(),d/'core.csv')
        print(stage,ratios.round(3),ratios.le(1).sum().to_dict())
    d = OUT/'iff'
    d.mkdir(exist_ok=True)
    meta = s.read(BASE/'iff/result.json')
    assert meta['episodes']==digest(BASE/'iff/episodes.csv')
    shutil.copyfile(BASE/'iff/episodes.csv', d/'episodes.csv')
    thresholds = h.drop_duplicates(['unit','seg']).groupby('layout').soups.quantile(.75,interpolation='higher').astype(int).to_dict()
    episodes = pd.read_csv(d/'episodes.csv')
    rates,effects = probe.summarize(episodes,{'human_high_score_soups':thresholds})
    v.atomic_csv(rates,d/'error_rates.csv')
    v.atomic_csv(effects,d/'paired_effects.csv')
    record(d/'result.json',dict(thresholds=thresholds,labels=meta['labels'],n=len(episodes),
                              supports_iff=bool(rates.rate.eq(0).all()),episodes=digest(d/'episodes.csv')))
    sensitivity.omit_pair()


if __name__=='__main__':
    evaluate()
