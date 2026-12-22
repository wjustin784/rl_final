from shared import *
import sys,zipfile
gate=json.loads((M/'gate1.json').read_text())
idx=pd.read_csv(P/'figures/index.csv')
assert len(idx)==(12 if gate['pass'] else 8)
assert all((P/'figures'/r.figure).is_file() and (P/r.csv).is_file() for r in idx.itertuples())
assert sum(1 for _ in open(B2/'b2_post_invalid_events.csv'))==97129
z=pd.read_csv(B1/'b1_joint_coverage.csv')
a=z.query("profile=='full' and metric=='L2' and weight=='{}' and pool=='R+J'")
assert len(a)==26 and a.human.nunique()==26
lines=['# 執行核對',f"Gate 1 {gate['pass']}。原池 p90 L2 聯合覆蓋 {a.covered90.sum()}/26。圖表 {len(idx)} 張。"]
if gate['pass']:
    p=pd.read_csv(B3/'b3_pilot_validation.csv')
    assert len(p)==20 and p.episodes.eq(10).all() and p.checks.eq('pass').all()
    e=pd.read_csv(B3/'b3_episode_metrics.csv')
    assert e.episode_id.nunique()==len(e)==1112 and e.steps.eq(400).all()
    assert e.groupby('source').invalid.sum().to_dict()=={'BC':3019,'SP':1830}
    assert e.query("source=='SP'").eval("interactions == allowed_hits and invalid == allowed_invalid").all()
    for (name,ref),f in e.groupby(['policy_id','partner_id']):
        if name.startswith('BC'):
            assert sorted(f.episode_index)==list(range(64)) and f.player_index.eq(1).all()
        else:assert set(zip(f.seed,f.player_index))=={(s,i) for s in range(61500,61525) for i in [0,1]}
    v=pd.read_csv(B4/'b4_per_human_improvement.csv').query("pool=='Pall'")
    assert (v.gain>=-1e-12).all()
    c=v.groupby('profile').covered90.sum()
    assert c.full==1 and c.post==3
    lines.append('正式 1,112 局，另有 200 試跑。共享鍵、座位、事件數、距離單調性與圖表資料路徑通過。')
else:
    lines.append('不啟動額外來源。效用未檢驗，沿用 B1、B2 報告。')
(P/'reports/execution_check.md').write_text('\n\n'.join(lines)+'\n')
print(lines)
if '--zip' in sys.argv:
    manifest=M/'files.sha256'
    files=sorted(f for f in P.rglob('*') if f.is_file() and not {'external','__pycache__'}.intersection(f.parts) and f!=manifest)
    manifest.write_text(''.join(f'{digest(f)}  {f}\n' for f in files))
    dest=P.with_suffix('.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in files+[manifest]:z.write(f)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and len(z.namelist())==len(files)+1
        assert not any(f.endswith(('.pt','.pkl','.pdf')) for f in z.namelist())
    print(dest,dest.stat().st_size,len(files)+1,digest(dest))
