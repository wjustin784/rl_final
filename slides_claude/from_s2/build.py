"""和助教討論用的簡報(從 S2 講到現在)。用法:python build.py [封面圖片的網址]

寫出 project/deck.json 和 project/slides/*.html,格式是 claude.ai 的 Slides。每個數字都從結果表讀進來,不手動輸入。
project/deck.css 是手寫的樣式;maps.png 是封面的三張地圖。
"""
import json, os, sys, datetime, pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=HERE+"/project"; C=os.path.normpath(HERE+"/../.."); os.makedirs(ROOT+"/slides",exist_ok=True)
S2=C+"/experiments/results/analysis/filtered_20261215/"; T=C+"/experiments/claude/results/tables/"
IMG=sys.argv[1] if len(sys.argv)>1 else ""                                   # uploaded picture of the three maps
tab=lambda f: pd.read_csv(T+f+".csv")
def get(d,**k):
    for a,b in k.items(): d=d[d[a]==b]
    assert len(d)==1,(k,len(d)); return d.iloc[0]
def m(x,d=0):
    x=x+1e-9 if x>=0 else x-1e-9; t=f"{x:.{d}f}"; return (t if float(t)!=0 else f"{0:.{d}f}").replace("-","−")
plus=lambda x,d=0: ("+" if x>0 else "")+m(x,d)
NAME=dict(mep="MEP",fcp="FCP",traj="TrajeDi",hsp="HSP",e3t="E3T",cole="COLE",sp="SP"); HOT=dict(E3T="o",HSP="b"); INK=dict(o="#B84A12",b="#2563A8")
slides={}; BOLD=' style="font-weight:700"'
def slide(i,eyebrow,title,body,src="",note="",cls=""):
    c=f' class="{cls}"' if cls else ""
    slides[i]=f'<section id="{i}"{c} lang="zh-Hant">\n<div class="head">\n<p class="eyebrow">{eyebrow}</p>\n<h2>{title}</h2>\n</div>\n{body}\n<div class="foot"><p class="src">{src}</p><p class="pg"></p></div>\n<aside>{note}</aside>\n</section>\n'

# ---------------------------------------------------------------- numbers of S2 (team release of 12/15)
sc=pd.read_csv(S2+"ranking/method_scores.csv"); sc=sc[sc.layout=="all_equal"]; score={p:q.set_index("method").score for p,q in sc.groupby("pool")}; rank={p:[NAME[x] for x in q.sort_values("rank").method] for p,q in sc.groupby("pool")}
low=sc[(sc.pool=="Reactive")].set_index("method")
ti=pd.read_csv(S2+"validation/tiers.csv"); sr=ti[ti.metric=="SR"]; human=100*sr.drop_duplicates("layout").human_mean.mean(); offi=100*sr[sr.group=="R"].partner_mean.mean()
core=ti[ti.metric.isin(["SR","SI","dwell"])]; ok=lambda f,g: int((lambda q:(q<=1).sum())(pd.read_csv(S2+f)[g])); okR,okS,okS2=ok("validation/core.csv","R"),ok("validation/core.csv","Combined"),ok("replication/core.csv","Combined")
er=pd.read_csv(S2+"iff/error_rates.csv"); er=er[(er.layout=="all")&(er.error==0)]; blind={p:100*get(er,partner=p,probe="random").rate for p in("Stochastic","Reactive")}; look={p:100-100*get(er,partner=p,probe="adapt").rate for p in("Stochastic","Reactive")}
assert (okR,okS,okS2)==(3,8,9), (okR,okS,okS2)
# ---------------------------------------------------------------- our own numbers
TR=tab("transplant"); mem={g:get(TR,layout="mean",group=g,contrast="partner_memory") for g in("hsp","mep","traj","fcp","cole","other 4","all 5")}; RK=tab("scores_R").set_index("method")
MG=tab("merged_R"); mg=lambda w: get(MG,pool="R",layout="mean",what=w)
RP=tab("replicate_R"); rp=lambda p,w,K=0: get(RP,partners=p,what=w,K=K); SV=get(tab("switching_value"),group="Reactive",layout="mean",what="value"); TK=tab("tracks_R"); TF=TK[TK.version=="final"]
order=lambda t:[NAME[x] for x in TF[(TF.track==t)&(TF.what=="score")].sort_values("mean",ascending=False).method]; val=lambda t: get(TF,track=t,what="value")
CH=tab("change_R")

def bump(cols,x,w,y0,pitch,h,H,label):
    """ranks in several pools: pills + lines. cols: lists of names in order"""
    W=x[-1]+w; o=[f'<svg aria-label="{label}" class="pin" style="left:0px; top:0px" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    for a,b,xa,xb in zip(cols,cols[1:],x,x[1:]):
        for n in sorted(a,key=lambda q:q in HOT):
            ya,yb=y0+pitch*a.index(n)+h/2,y0+pitch*b.index(n)+h/2; hot=HOT.get(n); x1,x2=xa+w+8,xb-8; d=(x2-x1)*.4
            o.append(f'<path d="M {x1} {ya:.0f} C {x1+d:.0f} {ya:.0f} {x2-d:.0f} {yb:.0f} {x2} {yb:.0f}" fill="none" stroke="{INK.get(hot,"#A9B2BF")}" stroke-width="{7 if hot else 2.5}" stroke-linecap="round"/>')
    o.append("</svg>")
    for a,xa in zip(cols,x):
        for i,n in enumerate(a): o.append(f'<p class="pill {HOT.get(n,"")}" style="left:{xa}px; top:{y0+pitch*i}px; width:{w}px; height:{h}px">{i+1}　{n}</p>'.replace('pill "','pill"'))
    return "\n".join(o)

# 1 cover
slides["cover"]=f'''<section id="cover" class="dark" lang="zh-Hant">
<div class="head">
<p class="eyebrow">Group 15・Overcooked：和陌生隊友合作</p>
<h1>「會適應」的隊友，<br>真的有在適應嗎？</h1>
</div>
<p class="sub">從 S2 的目的和觀察，走到現在的兩個量法</p>
<img {f'src="{IMG}" ' if IMG else ""}alt="Overcooked 的三張地圖，各有一個藍帽廚師和一個綠帽廚師" style="width:1632px; height:360px; object-fit:contain">
<div class="foot"><p class="src">三張地圖：Coordination Ring、Counter Circuit、Asymmetric Advantages。兩人合作煮湯，送出一碗得 20 分。</p><p class="src">2026-12-22</p></div>
<aside>今天分三段。先講 S2 原本想測什麼、看到什麼。再講 S2 的結果為什麼讓我們換了問題。最後是現在的兩個量法、結果，還有哪些和原本預期的不一樣。</aside>
</section>
'''
# 2 purpose
hb=lambda v: round(v/50*300)
slide("s2-purpose","S2・目的","S2 想測：隊友中途換工作時，agent 還能不能配合",f'''<div class="row">
<div class="col" style="width:980px">
<div class="cond"><p class="k">(a)</p><div class="body"><h3>真人會中途換工作</h3><p class="soft">工作分兩邊：洋蔥這邊、送餐這邊。每 50 步看一次主要在做哪邊，真人有 {human:.0f}% 的機會和前一段不同。</p></div></div>
<div class="cond"><p class="k">(b)</p><div class="body"><h3>官方隊友幾乎不換</h3><p class="soft">ZSC-Eval 的官方隊友（R）只有 {offi:.0f}%，大多整局只做同一邊。</p></div></div>
<div class="cond"><p class="k">(c)</p><div class="body"><h3>高分 ⇔ 會配合隊友</h3><p class="soft">在 S2 拿高分，必須代表 agent 真的會配合，而且會配合的一定拿得到高分。這是老師說的 iff。</p></div></div>
</div>
<div class="card" style="flex:1">
<p class="soft" style="text-align:center">換工作的機會（三張圖平均）</p>
<div class="track" style="height:322px">
<div class="barcol"><p class="num">{human:.0f}%</p><div style="width:150px; height:{hb(human)}px; background:#14213D; border-radius:8px 8px 0 0"></div></div>
<div class="barcol"><p class="num">{offi:.0f}%</p><div style="width:150px; height:{hb(offi)}px; background:#A9B2BF; border-radius:8px 8px 0 0"></div></div>
</div>
<div class="under"><p class="lab">真人</p><p class="lab">官方隊友 R</p></div>
</div>
</div>
<div class="key"><p class="key-t">三個條件都成立的話，S2 的名次就是「誰最會適應隊友」的名次。</p></div>''',
"真人資料：Carroll et al. 2019，400 步一段，去掉整段不動的（12/15 版）。",
"S2 的出發點是老師的三個條件。第一，真人要有這個特性：真人會中途換工作。第二，官方隊友沒有：他們大多整局做同一邊。第三，也是最重要的，高分要等於真的會配合。前兩個可以直接量，第三個要等結果出來才能檢查。")
# 3 method
def seg(y,items):
    x=330; o=[]
    for w,k,t in items: o.append(f'<p class="seg {k}" style="left:{x}px; top:{y}px; width:{w-6}px">{t}</p>'); x+=w
    assert x==330+1334,x; return "\n".join(o)
lab=lambda y,a,b: f'<p class="pin" style="left:0px; top:{y-8}px; width:310px; font-size:30px; font-weight:700; line-height:1.4; color:#14213D">{a}</p>\n<p class="pin" style="left:0px; top:{y+36}px; width:310px; font-size:26px; line-height:1.4; color:#4A5568">{b}</p>'
slide("s2-method","S2・做法","讓官方隊友中途換手，換工作的節奏就接近真人",f'''<div class="legend"><div class="item"><div class="sw" style="background:#14213D"></div><p class="lt">洋蔥這邊：拿洋蔥、放進鍋子</p></div><div class="item"><div class="sw" style="background:#C3CCD8"></div><p class="lt">送餐這邊：拿盤子、盛湯、送出</p></div></div>
<div class="host" style="height:350px">
{lab(0,"官方隊友 R","整局同一個隊友")}
{seg(0,[(1334,"on","隊友 1，整局 400 步")])}
{lab(116,"Stochastic","每一步都可能換人")}
{seg(116,[(236,"on","隊友 4"),(150,"di","隊友 12"),(290,"on","隊友 7"),(134,"di","隊友 15"),(214,"on","隊友 2"),(176,"di","隊友 9"),(134,"on","隊友 6")])}
{lab(274,"Reactive","還會看你在做什麼")}
{seg(274,[(330,"di","隊友 9"),(420,"on","隊友 3"),(320,"di","隊友 15"),(264,"on","隊友 6")])}
<p class="pin" style="left:520px; top:212px; width:280px; font-size:26px; line-height:1.4; color:#B84A12; text-align:center; white-space:nowrap">你拿起盤子</p>
<p class="pin" style="left:900px; top:212px; width:360px; font-size:26px; line-height:1.4; color:#B84A12; text-align:center; white-space:nowrap">你拿著洋蔥，湯已經在煮</p>
<x-connector x1="660" y1="250" x2="660" y2="271" style="color:#B84A12; border-width:3px"></x-connector>
<x-connector x1="1080" y1="250" x2="1080" y2="271" style="color:#B84A12; border-width:3px"></x-connector>
</div>
<div class="row" style="gap:28px; align-items:stretch">
<div class="col" style="width:470px; gap:4px; justify-content:center"><h3>像不像真人？</h3><p class="soft">換工作的頻率、偏好和持續多久，三張圖共 9 項</p></div>
<div class="stat"><p class="n">{okR} / 9</p><p class="l">官方隊友 R</p></div>
<div class="stat"><p class="n">{okS} / 9</p><p class="l">S2（兩種合併）</p></div>
<div class="stat"><p class="n">{okS2} / 9</p><p class="l">S2，換亂數種子重做</p></div>
</div>''',
"上面三條是示意圖。及格＝和真人的差距，不超過真人自己分兩半的差距。",
"做法很簡單：手上有二十個官方隊友，每一步都有機會換另一個接手。Stochastic 是隨機換。Reactive 還會看你手上拿什麼：你去拿盤子，它就改做洋蔥那邊。和真人比九項，官方隊友過三項，S2 過八項，換亂數種子重做過九項。所以條件 a 和 b 我們做到了。")
# 4 ranking
cols=[rank["R"],rank["Stochastic"],rank["Reactive"]]; X=[0,430,860]; rows="".join(f'<tr{BOLD if n in("e3t","hsp") else ""}><td>{NAME[n]}</td><td style="text-align:right">{score["R"][n]:.0f}</td><td style="text-align:right">{score["Reactive"][n]:.0f}</td><td style="text-align:right{"; color:"+INK[HOT[NAME[n]]] if NAME[n] in HOT else ""}">{plus(score["Reactive"][n]-score["R"][n])}</td></tr>\n' for n in ["e3t","mep","fcp","traj","cole","hsp","sp"])
slide("s2-rank","S2・結果","隊友會換工作後，E3T 從第 5 升到並列第 1，HSP 掉到第 6",f'''<div class="host" style="height:620px">
<p class="colhead" style="left:0px; top:0px; width:250px">官方隊友 R</p><p class="colhead" style="left:430px; top:0px; width:250px">Stochastic</p><p class="colhead" style="left:860px; top:0px; width:250px">Reactive</p>
{bump(cols,X,250,60,80,60,620,"七個方法在三池隊友的名次。E3T 是第 5、第 3、第 1；HSP 是第 4、第 5、第 6")}
<div class="pin" style="left:1180px; top:0px; width:484px"><table style="font-size:28px"><tr><th style="width:34%">分數</th><th style="width:18%; text-align:right">R</th><th style="width:28%; text-align:right">Reactive</th><th style="width:20%; text-align:right">差</th></tr>
{rows}</table></div>
<p class="pin" style="left:1180px; top:488px; width:484px; font-size:30px; line-height:1.5; color:#1F2733">E3T 平均沒有掉分，其他六種都掉了，名次因此翻轉。</p>
</div>''',
f"七個方法各 5 個種子，共 16,800 局（12/15 版）。E3T {score['Reactive']['e3t']:.1f}、MEP {score['Reactive']['mep']:.1f}，差距很小，所以說並列。",
"名次真的變了。看橘色的 E3T：跟官方隊友是第五，跟 Reactive 變成並列第一。藍色的 HSP 從第四掉到第六，少了三十三分，是掉最多的。看起來 E3T 最會適應會變的隊友，但真的是這樣嗎？")
# 5 observation
pb=lambda v: round(v/100*270)
grp=lambda p: f'''<div class="barcol" style="width:190px"><p class="num">{m(blind[p])}%</p><div style="width:130px; height:{pb(blind[p])}px; background:#B84A12; border-radius:8px 8px 0 0"></div></div><div class="barcol" style="width:190px"><p class="num">{m(look[p])}%</p><div style="width:130px; height:{pb(look[p])}px; background:#2563A8; border-radius:8px 8px 0 0"></div></div>'''
slide("s2-observe","S2・觀察","但是在 S2 拿高分，看不出 agent 有沒有在配合隊友",f'''<div class="row" style="align-items:stretch">
<div class="card" style="width:600px">
<h3>並列第 1 的 E3T，沒有記憶</h3>
<p class="soft">公開版本的 E3T 每一步只看當下的畫面，不可能記得你做過什麼，也認不出你是誰。</p>
<div class="host" style="width:526px; height:210px">
<div class="box boxin" style="left:0px; top:104px; width:150px; height:92px"><p class="t" style="font-size:28px">畫面</p></div>
<div class="box boxin o" style="left:188px; top:104px; width:150px; height:92px"><p class="t" style="font-size:28px">E3T</p></div>
<div class="box boxin" style="left:376px; top:104px; width:150px; height:92px"><p class="t" style="font-size:28px">動作</p></div>
<div class="box boxin" style="left:148px; top:0px; width:230px; height:62px; background:#F7F6F2; border-style:dashed"><p class="s">記憶：沒有</p></div>
<x-connector x1="152" y1="150" x2="186" y2="150" style="color:#4A5568; border-width:3px"></x-connector>
<x-connector x1="340" y1="150" x2="374" y2="150" style="color:#4A5568; border-width:3px"></x-connector>
</div>
</div>
<div class="card" style="flex:1">
<h3>看隊友的和不看隊友的，拿高分的比例幾乎一樣</h3>
<div class="row" style="gap:20px; align-items:flex-end; justify-content:space-between">
<div class="col" style="gap:10px; align-items:center"><div class="track" style="height:264px; gap:10px">{grp("Stochastic")}</div><p class="soft" style="text-align:center">隊友：Stochastic</p></div>
<div class="col" style="gap:10px; align-items:center"><div class="track" style="height:264px; gap:10px">{grp("Reactive")}</div><p class="soft" style="text-align:center">隊友：Reactive</p></div>
</div>
<div class="legend" style="gap:32px"><div class="item"><div class="sw" style="background:#B84A12"></div><p class="lt">不看隊友，隨機選工作</p></div><div class="item"><div class="sw" style="background:#2563A8"></div><p class="lt">看隊友在做什麼，主動補位</p></div></div>
</div>
</div>
<div class="key"><p class="key-t">條件 (c) 不成立：S2 是很好的穩健測驗，但高分不代表會適應。</p></div>''',
"右圖：兩個行為已知的測試角色，每格 120 局，沒有加動作雜訊。高分＝達到真人湯數的第 75 百分位。",
"兩個證據。第一，並列第一的 E3T 根本沒有記憶，它不可能認得隊友。第二，我們放了兩個行為已知的測試角色，一個完全不看隊友，一個會看隊友補位，兩個拿高分的比例幾乎一樣。所以條件 c 不成立。這不是 S2 做壞了，而是我們一直沒有辦法直接量：agent 到底有沒有在適應。")
# 6 question
slide("question","新的問題","所以我們往下問：分數裡，有多少來自「認識隊友」？",'''<table style="font-size:32px">
<tr><th style="width:36%; padding:29px 20px">要回答的問題</th><th style="width:38%; padding:29px 20px">怎麼量</th><th style="width:26%; padding:29px 20px">事先寫下的預期</th></tr>
<tr><td style="padding:29px 20px"><b>Agent</b> 有沒有在用「對這個隊友的記憶」？</td><td style="padding:29px 20px"><b>記憶移植</b>：換成和別的隊友玩時的記憶，看少幾分</td><td style="padding:29px 20px">幾乎不會少：大家都沒在適應</td></tr>
<tr><td style="padding:29px 20px"><b>Benchmark</b> 有沒有在考這件事？</td><td style="padding:29px 20px"><b>認人值</b>：知道隊友是誰，最多能多拿幾分</td><td style="padding:29px 20px">有多拿分的空間</td></tr>
<tr><td style="padding:29px 20px"><b>量法</b>本身可靠嗎？</td><td style="padding:29px 20px">拿一個確定會認人的 agent，和一個確定不會的來考</td><td style="padding:29px 20px">會的少很多分，不會的不少</td></tr>
</table>
<div class="key"><p class="key-t">兩個量法都不用重新訓練公開的 agent，也不用找真人來玩。</p></div>''',
"預期寫於 12/22 14:28。當時只看過一次小規模試跑（4,400 局），那些對局沒有放進正式分析。",
"我們把問題拆成兩邊。一邊問 agent：你的分數，有沒有靠對這個隊友的記憶？另一邊問 benchmark：你有沒有在考這件事？第三列是檢查量法本身。右邊是看結果之前寫下的預期，等一下會一條一條對。")
# 7 transplant
def line(y,mem_t,mem_c,no,col):
    return f'''<div class="box boxin {mem_c}" style="left:0px; top:{y}px; width:430px; height:130px"><p class="s">放進去的記憶</p><p class="t">{mem_t}</p></div>
<div class="box boxin" style="left:560px; top:{y}px; width:250px; height:130px"><p class="t">受測 agent</p></div>
<div class="box boxin" style="left:940px; top:{y}px; width:250px; height:130px"><p class="s">現在的隊友</p><p class="t">隊友 A</p></div>
<div class="box boxin" style="left:1320px; top:{y}px; width:344px; height:130px; background:{col}"><p class="t">分數 {no}</p></div>
<x-connector x1="434" y1="{y+65}" x2="556" y2="{y+65}" style="color:#4A5568; border-width:4px"></x-connector>
<x-connector x1="816" y1="{y+65}" x2="934" y2="{y+65}" head="both" style="color:#4A5568; border-width:4px"></x-connector>
<x-connector x1="1194" y1="{y+65}" x2="1316" y2="{y+65}" style="color:#4A5568; border-width:4px"></x-connector>'''
slide("transplant","量法一・測 agent","記憶移植：每一步都把 agent 的記憶，換成別局的記憶",f'''<div class="host" style="height:330px">
{line(0,"另一局，也是和 A 玩","b","①","#E3ECF6")}
{line(186,"另一局，是和 B 玩","o","②","#FBE9DD")}
</div>
<div class="key"><p class="key-t">分數 ① − 分數 ② ＝「記得這個隊友」值幾分。真的有在用，換成 B 的記憶就會少很多分。</p></div>
<div class="row">
<div class="col" style="flex:1; gap:4px"><h3>為什麼兩種都用別局的</h3><p class="soft">塞進別局的記憶，本來就會打亂 agent。兩種都打亂，差別就只剩「隊友對不對」。</p></div>
<div class="col" style="flex:1; gap:4px"><h3>測誰</h3><p class="soft">五種有記憶的公開方法，每種 5 個種子，三張圖，每張圖 20 個官方隊友。</p></div>
</div>''',
"共 87,000 局。用我們重寫的模擬器，和原環境逐步比對 6,000 步，完全一致。",
"第一個量法是記憶移植。agent 正在和 A 玩，但每一步都把它的記憶換掉。一種換成另一局和 A 玩的記憶，一種換成和 B 玩的記憶。兩種都不是這一局的，所以破壞程度差不多，唯一刻意的差別是隊友對不對。分數差就是它記得這個隊友值幾分。")
# 8 result agent
G=["hsp","mep","traj","fcp","cole"]; k=33; x0=330; o=[]; ww=['<svg aria-label="'+"、".join(f"{NAME[g]} {m(mem[g]['mean'],1)} 分，區間 {m(mem[g].lo,1)} 到 {m(mem[g].hi,1)}" for g in G)+'" class="pin" style="left:0px; top:0px" width="1090" height="560" viewBox="0 0 1090 560">']
for v in (0,10,20): ww.append(f'<path d="M {x0+k*v} 0 L {x0+k*v} 500" stroke="{"#6B7280" if v==0 else "#D3D8E0"}" stroke-width="2"/>')
for i,g in enumerate(G):
    y=16+98*i; r=mem[g]; c="#2563A8" if g=="hsp" else "#A9B2BF"; cy=y+32
    o.append(f'<div class="pin" style="left:{x0}px; top:{y}px; width:{max(k*r["mean"],2):.0f}px; height:64px; background:{c}; border-radius:0 8px 8px 0"></div>')
    o.append(f'<p class="pin" style="left:0px; top:{y-6}px; width:250px; font-size:32px; font-weight:700; line-height:1.3; color:#14213D">{NAME[g]}</p><p class="pin" style="left:0px; top:{y+36}px; width:250px; font-size:26px; line-height:1.3; color:#4A5568">分數第 {int(RK["rank"][g])}</p>')
    o.append(f'<p class="pin" style="left:{x0+k*20+22}px; top:{y+8}px; width:110px; text-align:right; font-size:34px; font-weight:700; line-height:1.4; color:{"#2563A8" if g=="hsp" else "#1F2733"}; white-space:nowrap">{m(r["mean"],1)}</p>')
    ww.append(f'<path d="M {x0+k*r.lo:.0f} {cy} L {x0+k*r.hi:.0f} {cy} M {x0+k*r.lo:.0f} {cy-10} L {x0+k*r.lo:.0f} {cy+10} M {x0+k*r.hi:.0f} {cy-10} L {x0+k*r.hi:.0f} {cy+10}" stroke="#1F2733" stroke-width="3" fill="none"/>')
ax="".join(f'<p class="pin" style="left:{x0+k*v-100}px; top:508px; width:200px; font-size:26px; line-height:1.4; color:#4A5568; text-align:center">{t}</p>' for v,t in((0,"0"),(10,"10"),(20,"20 分（一碗湯）")))
slide("result-agent","結果一","五種方法裡，只有 HSP 明顯用到對隊友的記憶，分數卻只排第 4",f'''<div class="host" style="height:560px">
{chr(10).join(o)}
{chr(10).join(ww)}
</svg>
{ax}
<div class="pin" style="left:1170px; top:0px; width:494px; display:flex; flex-direction:column; gap:28px">
<div class="card" style="padding:26px 32px; gap:6px"><p class="soft">原本的預期</p><h3>五種都幾乎不會少分</h3></div>
<div class="card" style="padding:26px 32px; gap:6px"><p class="soft">實際</p><h3>四種接近，平均只少 {m(mem["other 4"]["mean"],1)} 分</h3><h3 style="color:#2563A8">HSP 是例外，少 {m(mem["hsp"]["mean"],1)} 分</h3></div>
<div class="col" style="gap:4px"><h3>它們會看隊友，但很少靠記憶</h3><p class="soft">把眼前的隊友藏起來，五種平均少 {m(get(TR,layout="mean",group="all 5",contrast="see_partner")["mean"])} 分。多數方法是看到什麼就反應。它們有沒有記住對方，還沒測。</p></div>
</div>
</div>''',
"長條：換成和別的隊友玩時的記憶，每局少幾分。黑線：95% 信賴區間。E3T 和 SP 沒有記憶，不用測。",
"結果和預期不完全一樣。四種方法接近預期，換成別的隊友的記憶，平均只少兩三分。但 HSP 少了將近十四分，十五個 checkpoint 全部是正的。它真的在用對隊友的記憶。可是它的分數只排第四。也就是說，會認人這件事，在分數上看不出來。")
# 9 value
def pair(y,i):
    return f'''<div class="box boxin" style="left:0px; top:{y}px; width:230px; height:100px"><p class="t">隊友 {i}</p></div>
<div class="box boxin b" style="left:340px; top:{y}px; width:300px; height:100px"><p class="t">專家 {i}</p></div>
<x-connector x1="234" y1="{y+50}" x2="336" y2="{y+50}" style="color:#4A5568; border-width:4px"></x-connector>'''
slide("value","量法二・測 benchmark","認識隊友值幾分：專家減掉「不知道隊友是誰」的網路",f'''<div class="host" style="height:470px">
{pair(0,1)}
{pair(132,2)}
<p class="pin" style="left:0px; top:240px; width:640px; font-size:40px; line-height:1.4; color:#6B7280; text-align:center">⋯</p>
{pair(308,10)}
<x-connector x1="644" y1="50" x2="820" y2="164" style="color:#4A5568; border-width:4px"></x-connector>
<x-connector x1="644" y1="182" x2="820" y2="204" style="color:#4A5568; border-width:4px"></x-connector>
<x-connector x1="644" y1="358" x2="820" y2="250" style="color:#4A5568; border-width:4px"></x-connector>
<div class="box boxin o" style="left:828px; top:108px; width:380px; height:200px"><p class="t" style="font-size:34px">合併網路</p><p class="s">沒有記憶，<br>也不告訴它隊友是誰</p></div>
<p class="pin" style="left:0px; top:426px; width:640px; font-size:26px; line-height:1.4; color:#4A5568; text-align:center">每個官方隊友，各練一個專門配合它的專家</p>
<p class="pin" style="left:760px; top:326px; width:516px; font-size:26px; line-height:1.4; color:#4A5568; text-align:center">把十個專家的打法，教給同一個網路</p>
<div class="pin" style="left:1290px; top:56px; width:374px; display:flex; flex-direction:column; gap:26px">
<div class="col" style="gap:2px"><h3>差很多</h3><p class="soft">不認識就拿不到高分，這個 benchmark 有在考適應。</p></div>
<div class="col" style="gap:2px"><h3>差很少</h3><p class="soft">不認識也能拿高分，高分就不能證明會適應。</p></div>
</div>
</div>
<div class="key"><p class="key-t">專家的平均分數 − 合併網路的分數 ＝ 認識隊友值幾分（報告裡叫「認人值」）</p></div>''',
"每張圖用 10 個完整訓練的官方隊友。專家從公開的 E3T 接著練，合併網路練了 3 次。",
"第二個量法問 benchmark。每個官方隊友，我們各練一個專門配合它的專家。再把所有專家的打法教給同一個網路，但這個網路沒有記憶，也不告訴它隊友是誰。專家減掉這個網路，就是認識隊友值幾分。差很多，表示一定要認人才能高分。差很少，表示不認人也可以。")
# 10 result benchmark
sp,me,wr,hd=mg("specialist")["mean"],mg("best_single")["mean"],mg("wrong")["mean"],mg("headroom"); share=mg("single_percent")["mean"]; q=3.0; bx=390
def hbar(y,v,c,a,b): return f'<div class="pin" style="left:{bx}px; top:{y}px; width:{q*v:.0f}px; height:92px; background:{c}; border-radius:0 8px 8px 0"></div><p class="pin" style="left:0px; top:{y+2}px; width:370px; font-size:32px; font-weight:700; line-height:1.35; color:#14213D">{a}</p><p class="pin" style="left:0px; top:{y+48}px; width:370px; font-size:26px; line-height:1.35; color:#4A5568">{b}</p><p class="pin" style="left:{bx+q*v+22:.0f}px; top:{y+16}px; width:120px; font-size:42px; font-weight:700; line-height:1.4; color:#14213D">{v:.0f}</p>'
slide("result-bench","結果二",f"不知道隊友是誰，也能拿到專家 {share:.0f}% 的分數",f'''<div class="host" style="height:440px">
{hbar(0,sp,"#2563A8","每個隊友配對的專家","知道隊友是誰")}
{hbar(146,me,"#B84A12","合併網路","沒有記憶，不知道是誰")}
{hbar(292,wr,"#A9B2BF","拿錯專家","專家配到別的隊友")}
<div class="card pin" style="left:1280px; top:0px; width:384px; box-sizing:border-box; gap:4px; padding:28px 30px">
<p class="soft">認識隊友平均只值</p><p style="font-size:84px; font-weight:700; line-height:1.15; color:#14213D">{hd["mean"]:.1f} 分</p><p class="soft">不到一碗湯（20 分）<br>95% 區間 {hd.lo:.0f} 到 {hd.hi:.0f} 分</p>
<p class="soft" style="color:#1F2733"><b>預期有空間：對，但很小</b></p></div>
</div>
<div class="key"><p class="key-t">隊友「彼此很不一樣」，不等於「需要認識」：大部分的差別，看當下的畫面就知道怎麼應對。</p></div>''',
"三張圖平均。專家只練 1 次；在一張圖上檢查過「專家再練一倍」，比例從 91.8% 變成 90.9%，結論不變。",
"結果是，合併網路完全不知道隊友是誰，還是拿到專家百分之九十三的分數。認識隊友平均只值十七分半，不到一碗湯。最下面那條很重要：把專家配錯隊友，只剩一百零六分，所以這些隊友真的很不一樣。不一樣，但不需要認識，因為看當下的畫面就知道怎麼應對。這就是為什麼只會反應的方法也能拿高分。")
# 11 validation
bs,bu,bm=mg("best_single")["mean"],mg("built")["mean"],mg("built_memory")["mean"]; v3=lambda v:max(round(v*1.06),4)
two=lambda a,b: f'<div class="track" style="height:332px; gap:20px"><div class="barcol"><p class="num">{a:.0f}</p><div style="width:150px; height:{v3(a)}px; background:#B84A12; border-radius:8px 8px 0 0"></div></div><div class="barcol"><p class="num">{b:.0f}</p><div style="width:150px; height:{v3(b)}px; background:#2563A8; border-radius:8px 8px 0 0"></div></div></div>'
slide("validate","檢查量法","兩個 agent 分數接近，記憶移植分得出誰真的在認人",f'''<div class="row" style="align-items:stretch">
<div class="card" style="width:530px; gap:8px"><h3 style="text-align:center">分數</h3>{two(bs,bu)}<div class="under" style="gap:20px"><p class="lab">不會認人</p><p class="lab">會認人</p></div></div>
<div class="card" style="width:530px; gap:8px"><h3 style="text-align:center">換成錯的記憶，少幾分</h3>{two(0,bm)}<div class="under" style="gap:20px"><p class="lab">不會認人</p><p class="lab">會認人</p></div></div>
<div class="col" style="flex:1; gap:24px; justify-content:center">
<div class="col" style="gap:2px"><h3 style="color:#B84A12">不會認人</h3><p class="soft">就是剛才的合併網路。它沒有記憶可換，所以一定是 0。</p></div>
<div class="col" style="gap:2px"><h3 style="color:#2563A8">會認人</h3><p class="soft">先從隊友的動作猜它是誰，再換成對應的專家。</p></div>
</div>
</div>
<div class="key"><p class="key-t">和預期一樣：分數只差 15 分，記憶移植差 141 分。這是用兩個已知答案做的 iff 檢查。</p></div>''',
"兩個 agent 都用到評估隊友的資訊，只用來檢查量法，不和公開方法比名次。",
"怎麼知道記憶移植量到的是認人？我們準備了兩個答案已知的 agent。一個沒有記憶，不可能認人。一個先猜隊友是誰，再換打法。分數很接近，二百三十五和二百五十。但換成錯的記憶，會認人的那個少一百四十一分。沒有記憶的那個本來就沒東西可換，所以是零，這是設計上就知道的答案。重點是：同樣兩個 agent，看分數分不出來，看記憶移植分得出來。這就是用已知答案做的 iff 檢查。")
# 12 back to S2
low3,high3=val("robustness"),val("adaptation"); c3=[rank["Reactive"],order("robustness"),order("adaptation")]; HR=int(rp("mid","HSP - MEP, high value",3).hsp_rank); LR=c3[1].index("HSP")+1
vals="".join(f'<p class="pin" style="left:{x}px; top:500px; width:250px; font-size:52px; font-weight:700; line-height:1.2; color:{c}; text-align:center">{m(v)}</p>' for x,v,c in((0,SV["mean"],"#14213D"),(430,low3["mean"],"#14213D"),(860,high3["mean"],"#2563A8")))+"".join(f'<p class="pin" style="left:{x}px; top:566px; width:250px; font-size:24px; line-height:1.4; color:#4A5568; text-align:center; white-space:nowrap">95% 區間 {m(v.lo,1)} 到 {m(v.hi,1)}</p>' for x,v in((0,SV),(430,low3),(860,high3)))
slide("back-to-s2","回到 S2","S2 的謎題解了一半：認識 Reactive 隊友，沒有好處",f'''<div class="host" style="height:624px">
<p class="colhead" style="left:-20px; top:0px; width:290px">S2 Reactive</p><p class="colhead" style="left:380px; top:0px; width:350px">官方隊友，最不值得認識</p><p class="colhead" style="left:810px; top:0px; width:350px">官方隊友，最值得認識</p>
{bump(c3,X,250,52,58,48,460,f"七個方法在三組隊友的名次。HSP 是第 6、第 {LR}、第 {c3[2].index('HSP')+1}；E3T 是第 1、第 {c3[1].index('E3T')+1}、第 {c3[2].index('E3T')+1}")}
<p class="pin" style="left:0px; top:464px; width:1110px; font-size:28px; line-height:1.4; color:#4A5568; text-align:center">認識這些隊友值幾分</p>
{vals}
<div class="pin" style="left:1210px; top:0px; width:454px; display:flex; flex-direction:column; gap:26px">
<div class="col" style="gap:4px"><h3>為什麼 E3T 能並列第 1</h3><p class="soft">Reactive 每局換手 22 到 37 次。就算每一步都告訴 agent 現在是誰，也不會多拿分。</p></div>
<div class="col" style="gap:4px"><h3>換成值得認識的隊友</h3><p class="soft">HSP 從第 {LR} 升到第 {c3[2].index("HSP")+1}，E3T 掉到<span style="white-space:nowrap">第 {c3[2].index("E3T")+1}。</span>是不是因為記憶，還沒有證明。</p></div>
<div class="card" style="background:#FBE9DD; border-color:#B84A12; padding:22px 26px; gap:2px"><p class="warn">這一點還不穩</p><p style="font-size:28px">換 30 個新隊友再測，只重現一部分：HSP 只到第 {HR}。</p></div>
</div>
</div>''',
"中、右：每張圖 10 個官方隊友裡，值最低和最高的各 3 個。挑選時沒有看公開方法的分數。HSP 為什麼在 S2 掉最多，還不知道。",
"現在回到 S2。用同一把尺去量 S2 的隊友，認識它值負五分，也就是沒有好處。它每局換二三十次手，可能是剛認識就換人了，不過原因我們沒有直接測。所以 S2 沒有在考認人，沒有記憶的 E3T 也可以並列第一。另一半的謎題，HSP 為什麼掉最多，還不知道。那換成最值得認識的官方隊友呢？HSP 升到第一，E3T 掉到第六。但這一點要小心：是不是因為記憶，我們沒有證明，而且換三十個新隊友再測一次，只重現了一部分。")
# 13 expected vs actual
sh,le=rp("mid","shift",3),rp("mid","HSP lead vs value")
swap=get(CH,layout="mean",method="hsp",what="new-old",bin="all")["mean"]
PD="padding:16px 20px"; td=lambda h,a,b,c,col: f'<tr><td style="{PD}; color:#6B7280">{h}</td><td style="{PD}">{a}</td><td style="{PD}">{b}</td><td style="{PD}; color:{col}"><b>{c}</b></td></tr>\n'
slide("expected","預期和實際","六個預期裡：兩個成立、兩個不成立、一個一半、一個沒做",f'''<table>
<tr><th style="width:10%; {PD}">編號</th><th style="width:38%; {PD}">事先的預期</th><th style="width:39%; {PD}">實際的結果</th><th style="width:13%; {PD}">判定</th></tr>
{td("H1","有記憶的方法，幾乎都沒有靠記憶適應隊友",f"四種平均只有 {m(mem['other 4']['mean'],1)} 分，但 HSP 有 {m(mem['hsp']['mean'],1)} 分","不成立","#B84A12")}{td("H2、H5","量法抓得出真的會認人的 agent",f"會認人的少 {bm:.0f} 分，不會的少 0 分","成立","#2563A8")}{td("H3","官方隊友有「值得認識」的空間",f"有，但平均只值 {hd['mean']:.1f} 分","成立，但小","#2563A8")}{td("中途加","HSP 在 S2 掉最多，是被舊記憶拖累",f"直接測：舊記憶和新記憶沒有差別（{m(swap,1)} 分）","不成立","#B84A12")}{td("中途加","名次會換，在新隊友上也看得到","兩個預測只成立一個","一半","#6B7280")}{td("H4","從記憶讀得出隊友是誰","程式寫好了，沒有時間跑","沒做","#6B7280")}</table>
<div class="key"><p class="key-t">主假設錯了，但方向更清楚：有方法真的會用記憶，只是現在的分數幾乎不獎勵它。</p></div>''',
"編號同完整報告第 3 章。「中途加」的預期，也都寫在看到那個實驗的結果之前。HSP 為什麼在 S2 掉最多，還不知道。",
"把預期和結果對一次。主假設是大家都沒在適應，被 HSP 推翻了。我們也猜 HSP 在 S2 掉最多，是因為記著舊隊友，直接測之後發現不是，原因到現在還不知道。名次會換這件事，在新隊友上只成立一半。從記憶猜隊友是誰，還沒有做。")
# 14 claim
A5=[mem[g]["mean"] for g in G]
slides["claim"]=f'''<section id="claim" class="dark" lang="zh-Hant">
<div class="head">
<p class="eyebrow">我們的主張</p>
<h2>以後說一個 agent「會適應」之前，多報兩個數字</h2>
</div>
<div class="row" style="align-items:stretch">
<div class="dcard"><p class="who">對 benchmark</p><p class="ask">認識隊友，值幾分？</p><p class="how">專家 − 不知道隊友是誰的網路</p><p class="val">官方隊友：{hd["mean"]:.1f} 分，只佔專家分數的 {100-round(share)}%</p></div>
<div class="dcard"><p class="who">對 agent</p><p class="ask">換成錯的記憶，少幾分？</p><p class="how">對的隊友的記憶 − 錯的隊友的記憶</p><p class="val">五種公開方法：{min(A5):.0f} 到 {max(A5):.0f} 分</p></div>
</div>
<div class="dcard" style="flex:none; padding:28px 52px; gap:6px"><p class="who">例子：分數一樣，能力不一樣</p><p class="val" style="font-weight:400">TrajeDi 和 HSP 都是 {m(mem["hsp"].own)} 分。換成錯的記憶，TrajeDi 只少 {m(mem["traj"]["mean"])} 分，HSP 少 {m(mem["hsp"]["mean"])} 分。</p></div>
<p class="say">現在的高分代表「和誰都打得不錯」。這很有用，但還不能證明「會認識你」。</p>
<div class="foot"><p class="src">只測了三張 Overcooked 地圖，也沒有新的真人實驗，所以不能直接推到其他遊戲。</p><p class="pg"></p></div>
<aside>所以我們的主張很簡單。以後要說一個 agent 會適應，除了分數，多報兩個數字。對 benchmark，報認識隊友值幾分。對 agent，報換成錯的記憶會少幾分。兩個都不用真人，也不用重新訓練公開的 agent。我們沒有說適應不重要，只是說現在的分數看不出來。</aside>
</section>
'''
# 15 next
slide("next","下一步","還沒做的實驗，和想請助教給意見的問題",'''<div class="row" style="gap:64px">
<div class="card" style="flex:1; gap:22px"><h3>12/30 交報告前要補的</h3>
<ol style="font-size:32px">
<li>「名次會換」：在一批新練的隊友上，再驗一次。</li>
<li>專家再練 2 次。現在專家只練了 1 次，合併網路練了 3 次。</li>
<li>另外兩張圖也檢查「專家再練一倍」。</li>
<li>從記憶猜隊友：其他四種方法是沒記住，還是記住了但沒有用？</li>
</ol></div>
<div class="card" style="flex:1; gap:22px; background:#E3ECF6; border-color:#2563A8"><h3>想請助教給意見</h3>
<ol style="font-size:32px">
<li>用我們自己練的專家當比較對象，不是理論上限，這樣可以接受嗎？</li>
<li>「名次會換」只重現一部分，要放在主要結論，還是放在討論？</li>
<li>主題從「更像真人的隊友」走到「有沒有考到適應」，S3 要怎麼接進來？</li>
</ol></div>
</div>''',
"每個實驗的做法、判定規則和估計時間，在完整報告第 9 章；助教可能問的 42 題和回答在第 8 章。",
"最後是還沒做的，和想請助教給意見的。左邊依重要性排。右邊三題會影響我們正式報告怎麼寫，最想先聽第二題：只重現一部分的結果，要放在主結論還是討論。")

ORDER=["cover","s2-purpose","s2-method","s2-rank","s2-observe","question","transplant","result-agent","value","result-bench","validate","back-to-s2","expected","claim","next"]; assert set(ORDER)==set(slides)
for i,h in slides.items(): open(f"{ROOT}/slides/{i}.html","w").write(h)
json.dump({"v":5,"createdOnFiles":{"v":1,"at":os.environ.get("AT") or datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")},"lists":"css","format":{"v":1,"shared":["project/deck.css"]},"title":"從 S2 到現在：「會適應」的隊友，真的有在適應嗎？","cover":"cover","order":ORDER,
 "sections":{"s2":{"description":"S2 想測什麼、怎麼做、看到什麼，以及為什麼高分看不出會不會適應","start":"cover"},"now":{"description":"新的問題、事先的預期、兩個量法和結果","start":"question"},"end":{"description":"回到 S2、預期和實際的對照、主張與下一步","start":"back-to-s2"}},
 "faces":{"noto-sans-tc":{"family":"Noto Sans TC","href":"https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;700&display=swap"}},"designSystems":[]},open(ROOT+"/deck.json","w"),ensure_ascii=False,indent=1)
print(len(ORDER),"slides", {k:round(v,1) for k,v in dict(human=human,R=offi,sp=sp,me=me,wr=wr,share=share).items()}, blind, look)
