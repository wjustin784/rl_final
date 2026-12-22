"""Render the E1, E2 and E4 tables from the checked estimates."""
from pathlib import Path
import json,pandas as pd
p=Path('s3_phase2_existing_partners')
def read(name):return pd.read_csv(p/'results'/(name+'.csv'))
x=read('partner_metrics')
z=read('subtask_metrics')
q=read('group_summary')
j=json.loads((p/'manifests/jax_loaded.json').read_text())['entries']
names={a['policy_id']:a['name'] for a in j}
tasks={'onion':'洋蔥入鍋','plate':'取盤裝湯','soup':'端湯交付'}
def table(lines):return '\n'.join('| '+' | '.join(str(v) for v in r)+' |' for r in [lines[0],['---']*len(lines[0])]+lines[1:])+'\n\n'
def fmt(y,pct=False):
    if pd.isna(y):return '—'
    return f'{y:.2%}' if pct else f'{y:.2f}'.rstrip('0').rstrip('.')
def spread(r,ci=False,pct=False):
    if pd.isna(r['median']):return '—'
    f=lambda y:fmt(y,pct)
    c=f" [{f(r.ci_low)}, {f(r.ci_high)}]" if ci and pd.notna(r.ci_low) else ''
    return f"{f(r['median'])} ({f(r.q25)}–{f(r.q75)})"+c
def block(g):
    rows=[['任務','嘗試','完成','轉放','右設限','初始持物','有完成者','步數','實走','最短','路徑效率','完成率','轉放率']]
    for t,l in tasks.items():
        y=z[(z.group==g)&z.primary&(z.restriction=='in_scope')&(z.task==t)]
        a=q[(q.group==g)&(q.task==t)].set_index('metric')
        rows.append([l,*y[['attempts','completions','counter_exits','right_censored','left_censored']].sum().tolist(),f"{y.duration.count()}/{len(y)}"]+
                    [spread(a.loc[k],k=='duration',k.endswith('rate')) for k in ['duration','distance','shortest','path_efficiency','completion_rate','abandonment_rate']])
    b=[['B 指標','有效單位','中位數（IQR）與 95% CI']]
    for m,l in zip(['invalid_rate','invalid_per100','conditional_rate','stay_rate','blocked_rate','collision_rate','run_length','longest_run','interval'],
                 ['V/I','每百步 V','可按情境 V/I','STAY','方向無位移','玩家阻擋','連按長度','最長連按','間隔步數']):
        r=q[(q.group==g)&(q.metric==m)].iloc[0]
        b.append([l,f'{r.n}/{r.n+r.missing}',spread(r,True,m.endswith('rate'))])
    return '### '+g+'\n\n'+table(rows)+table(b)
def individual(s):
    rows=[['ID','設定或群組','洋蔥','盤','湯','洋蔥／盤／湯路徑效率','V/I 次數','V/I','每百步 V','STAY','方向無位移']]
    for _,r in x[x.source==s].iterrows():
        rows.append([r.policy_id+('†' if not r.primary else ''),names.get(r.policy_id,r.lineage)]+[fmt(r[t+'_duration']) for t in tasks]+[
            ' / '.join(fmt(r[t+'_path_efficiency']) for t in tasks),f'{int(r.invalid)}/{int(r.interactions)}',fmt(r.invalid_rate,True),fmt(r.invalid_per100),fmt(r.stay_rate,True),fmt(r.blocked_rate,True)])
    return '## 逐人或逐設定\n\n三個任務欄為完成步數中位數。— 表示無可估值，† 為保留供稽核且不納入主分析的重複設定。\n\n'+table(rows)
intro='''下表前五個數量欄合計任務事件，其餘以個人或設定為單位，報中位數（四分位範圍）及可估時的 [95% bootstrap CI]。完成率限結局已知的嘗試。轉放櫃台是放棄直接搬運的代理，也可能是在交棒。初始持物缺乏起點，另計且不進嘗試數。B 的 V 為無效互動，I 為所有 INTERACT，允許與否依 ZSC 規則事後分類。

'''
links='''[逐單位 B](../results/partner_metrics.csv) · [逐任務 A](../results/subtask_metrics.csv) · [所有分位與區間](../results/group_summary.csv) · [逐類計數](../results/invalid_types.csv) · [方法與限制](reproducibility_audit.md)
'''
def write(name,s):
    (p/'reports'/(name+'.md')).write_text(s)
write('human_characterization','''# E1　Carroll 2019 真人

18 組雙人對局，共 36 位匿名玩家。21,571 個有後態的聯合步全部匯出，按前期口徑取 51 個完整 400 步雙人窗，共 40,800 玩家步。末段 1,171 個聯合步留在匯出檔，18 個局末動作缺後態。每人只在一個配對中出現，無法區分玩家與固定搭檔的影響。

**兩種分母得到不同摘要。** 34 人可算 V/I，個人中位數 5.22%，合併按鍵為 207/2,477（8.36%）。H04a、H17a 沒按互動，V/I 缺值，每百步 V 仍可觀察。H17b 有 40/53，尾端受單一玩家影響。沒有獨立熟練度、按鍵意圖或失聯標記，所有人保留，不能用這些數字排技能高低。

真人最常見三類為持物與鍋不相容 67、持物按其他取物台 32、面向空地 30。30 人有無效事件，26 人可估同局間隔。同一人同任務、起點朝向、終點與耗時相同的 216 組重複情境中，15 組 V 數不同。H00a 兩次從 (1,3) 朝南取洋蔥到 (3,0)，各用 18 步，V 分別是 0 和 1。

'''+intro+block('H')+individual('H')+links)
write('r_characterization','''# E2　ZSC-Eval R

20 個官方設定各對 bot_p0.5、FCP1 兩個固定參照。先沿用 61500–61503 的 320 局，補 61504 的 80 局，每個設定與參照組合 10 局。驗證後新增 61505–61524 的 1,600 局，每組共 50 局，兩席各 25。全部固定開局、400 步，逐一核對連續狀態、雜湊、動作、遮罩與獎勵。所有設定的 800,000 目標步有 5,040/97,684 次無效互動。HSP134 兩份權重相同，主分析留 Final，得到 19 份權重、10 個家族及 760,000 目標步。

**設定間有可觀察差異。** bias2_final 的 V/I 為 1.19% [0.72%, 1.70%]，bias4_final 為 16.99% [11.58%, 22.65%]。兩者完成洋蔥任務的步數中位數為 6、7。換參照時 bias4_final 從 FCP1 的 6.42% 變成腳本的 25.39%。取兩個參照各自的策略中位數，裝湯為 11 與 14 步。這些條件性差距無法單獨歸給被測策略。

**櫃台交棒會改變 A。** 洋蔥直接搬運有 16,206 次轉放。加入櫃台重新取物後，洋蔥步數中位數從 12.5 變成 8，送湯從 11 變成 9。直接取盤的完成率中位數約 4%，多數轉放的意圖未知。B 集中在鍋已滿 2,538 和持盤對未滿鍋 2,255。嚴格排除這兩類後 V 為零，不能由此推斷完全沒有失誤。

'''+intro+block('R')+individual('R')+links+'''
[分參照與座位](../results/reference_sensitivity.csv) · [合併座位](../results/reference_pooled.csv) · [包含櫃台取物](../results/task_definition_sensitivity.csv)
''')
write('jaxaht_characterization','''# E4　JaxAHT 原生評估搭檔

固定版本的 18 個設定均成功執行。每個設定在 agent_1，對 agent_0 的 J00 和 J06 各 64 局，兩組參照分別代表已學得的 IPPO 與 Independent 腳本。每局 400 步，所有組合共享重設鍵。這是固定參照行為量測，沒有執行官方 Ego 排名。J00 與 J06 各有一組自配，請一併看分參照表。

IPPO 設定索引為 1、2、3，參數第一軸長度為 3。J02 的索引越界，實載參數摘要與 J01 相同，兩參照下所有原生陣列也逐項相同。保留原始輸出，主分析僅計 17 個設定。官方預期的第三份獨立 IPPO 權重仍為 Unverified。13 個 RL 策略來自 5 份訓練檔，腳本 3 個，BC 代理另列。

**高 V 集中在少數長串。** RL 組 V/I 合併為 77,137/99,028。空櫃台 17,412 次、面向被佔地格 16,110 次。腳本組有 8,125 次面向被佔地格，J07 另有 6,336 次對滿鍋。腳本組最長連按的設定中位數為 389 步，等長視窗卻常見整窗零次。故不能把總按鍵比例理解成獨立失誤機率。J07 只計洋蔥，J08 只計取盤與送湯。角色外未嘗試不計零分。

**搭檔敏感。** J00 自配的 V/I 為 44.78%，對 J06 為 90.33%。J06 自配為 24.38%，對 J00 為 93.20%。J17 對 J00 及 J06 的送湯中位數為 22 和 13 步，V/I 為 21.98% 和 11.03%。J17 的儲存資訊指向同名真人資料與 all 切分，訓練資料重疊未核實，不可視作獨立人類驗證。

'''+intro+''.join(block(g) for g in ['J learned','J scripted','J BC'])+individual('J')+links+'''
[實載設定](../manifests/jax_loaded.json) · [逐參照](../results/reference_pooled.csv) · [原生檔案清單](../data/raw/J_sources.csv)
''')
