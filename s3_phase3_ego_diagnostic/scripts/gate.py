from pathlib import Path
import json,sys
import pandas as pd
P=Path('s3_phase3_ego_diagnostic')
def verify():
    path=P/'manifests/selected_partners.json'
    if not path.exists():raise SystemExit('E6 missing')
    g=json.loads(path.read_text())
    if g['gate_1']!='Pass' or not g['proceed'] or not g['selected']:
        print('Gate 1 stopped',g['gate_1']);sys.exit(3)
    assert g==json.loads((P/'results/e6/selected_partners.json').read_text())
    z=pd.read_csv(P/'results/e6/candidate_pair_summary.csv').query("variant=='primary'")
    assert len(z)==513
    for v in g['selected']:
        x=z[(z.task==v['task']) & z.status.eq('Pass')]
        assert any((r.left,r.right)==((v['lower_B'],v['higher_B']) if r.balanced_delta_B>0 else (v['higher_B'],v['lower_B'])) for r in x.itertuples())
    return g['selected']
if __name__=='__main__':print(verify())
