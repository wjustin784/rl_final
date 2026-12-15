"""Post-hoc checks. No refitting or reselection for any omission."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

import player_split as s
import s2_combined as mix
import s2_validate as val


def omit_pair():
    root = s.OUT / "sensitivity"
    root.mkdir(exist_ok=True)
    ref = pd.read_csv(s.OUT / "validation/human_metrics.csv")
    info = pd.read_csv(s.OUT / "split.csv").query("role=='validation'")
    partners = pd.read_csv(s.OUT / "validation/partners.csv", keep_default_na=False)
    result = []
    for k, (_, group) in enumerate(info.groupby(["player_0_id", "player_1_id"]), 1):
        directory = root / f"omit_{k}"
        directory.mkdir(exist_ok=True)
        h = ref[~ref.unit.isin("h" + group.trial_id.astype(str))]
        assert h.unit.nunique() == 12 and len(group) == 3
        val.atomic_csv(h, directory / "human_metrics.csv")
        rows = []
        for l, m in product(s.LAYOUTS, val.CORE):
            ds = [
                wasserstein_distance(a, b)
                for a, b in val.human_halves(h, m, l, 500, "ceiling")
            ]
            rows.append(dict(layout=l, metric=m, ceiling_p95=np.percentile(ds, 95)))
        val.atomic_csv(pd.DataFrame(rows), directory / "noise_ceiling.csv")
        mix.SOURCE = mix.OUT = directory
        mix.analyze(partners, "omission")
        df = pd.read_csv(directory / "combined_omission.csv")
        assert len(df) == 9 and np.isfinite(df.ratio).all()
        result.append(
            df.assign(omission=k, omitted_trials=",".join(map(str, group.trial_id)))
        )
    data = pd.concat(result, ignore_index=True)
    val.atomic_csv(data, root / "omission_ratios.csv")
    print(
        "Keeping settings fixed, Combined S2 cells passing by omission",
        data.ratio.le(1).groupby(data.omission).sum().to_dict(),
    )


if __name__ == "__main__":
    omit_pair()
