"""v2 deck: follows docs/plan/S2_REPORT_1213.md (S2+S4 merged, only results that shape next steps)."""
import json, os
D = os.path.dirname(os.path.abspath(__file__))
R = D + "/project"
BLUE, ORANGE, GRAY, NAVY, INK, SOFT, GRID = "#257de0", "#f47230", "#8a94a3", "#14213D", "#3F4A5C", "#5A6474", "#E3E6EB"
exec(open(D + "/helpers_part.py").read())
exec(open(D + "/hbars_part.py").read())

ORDER = ["cover", "summary", "roles", "metrics", "method", "phaseb", "spells", "bswdesign", "valid", "reward", "gaps", "next"]
deck = json.load(open(R + "/deck.json"))
deck["title"] = "Non-stationary Partner 進度 12/13"
deck["order"] = ORDER
deck["sections"] = {"s1": {"description": "開場與摘要", "start": "cover"},
                    "s2": {"description": "名詞、指標、怎麼量、R 哪裡不像人", "start": "roles"},
                    "s3": {"description": "新的 non-stationary 隊友與驗證", "start": "spells"},
                    "s4": {"description": "缺口、要請助教決定的事、下一步", "start": "gaps"}}
json.dump(deck, open(R + "/deck.json", "w"), ensure_ascii=False, indent=1)
for f in os.listdir(R + "/slides"):
    os.remove(R + "/slides/" + f)

# 1 cover
slide("cover", """<p class="eyebrow">GROUP 15 · NON-STATIONARY PARTNER · 12/13</p>
<h1>做一個像人的、會改變行為的測試隊友</h1>
<p class="lead">先證明隊友像人，再拿它評估 6 個方法</p>
<div style="flex:1"></div>
<p class="note">S2 和 S4 已合併。這次還沒跑 6 個方法的排名：隊友全部及格之後才跑。</p>""",
      "開場：上次和助教的結論是先證明隊友像人再跑排名。這兩週我用真人資料定了一把尺，量出 R 不會換工作；"
      "做了一個讓 R 的成員在隨機時間互相切換的新隊友，驗證後及格項目是 R 的兩倍，核心分工指標全部及格。"
      "還有幾個缺口，補完、請助教確認標準後才跑排名。", "dark")

# 2 summary
slide("summary", """<p class="eyebrow">摘要</p>
<h2>這次完成的四件事</h2>
<div class="grid2">
<div class="card"><p class="tag">① 量出問題</p><h3>R 不會換工作</h3><p>換邊率、分工程度、持續度都和真人差約 2 倍。</p></div>
<div class="card"><p class="tag">② 新隊友</p><h3>R 的成員在隨機時間互相切換</h3><p>和 R 唯一的差別是「會換」；只有一個參數。</p></div>
<div class="card hl"><p class="tag">③ 驗證</p><h3>及格 12/18，R 只有 6/18</h3><p>核心分工指標（SI、dwell）全部及格，R 全部不及格。</p></div>
<div class="card"><p class="tag">④ 有考驗到 AI</p><h3>隊友會變，合作分數最多掉 22%</h3><p>證明 non-stationary 確實是 AI 的弱點，值得測。</p></div>
</div>""",
      "還沒完成：有幾個指標沒及格，所以還沒跑排名。缺口和補法在後面。", "alt")


# roles
slide("roles", """<p class="eyebrow">名詞</p>
<h2>誰是誰：受測 AI、測試隊友、陪玩 AI</h2>
<div class="row">
<div class="col"><div class="card"><p class="tag">受測 AI（ego）</p><h3>最終要評估的 AI 方法</h3><p>SP、E3T、FCP、MEP、HSP、COLE，各有 5 個版本（seed 1–5）。</p></div></div>
<div class="col"><div class="card hl"><p class="tag">測試隊友（partner）</p><h3>拿來考受測 AI 的隊友</h3><p><b>我們要設計的東西。</b>例如官方的 R、這次新做的 bias-switching partner。</p></div></div>
<div class="col"><div class="card warn"><p class="tagw">陪玩 AI（這次才有）</p><h3>被借來陪測試隊友玩的受測 AI</h3><p>只看測試隊友的行為，不看分數 → <b>沒有在比較方法</b>。</p></div></div>
</div>
<div class="take" style="margin-top:40px"><p>類比：要做「模擬顧客」考客服。正式考試前，先讓模擬顧客和幾位客服對話，錄下<b>模擬顧客</b>說的話和真顧客比。這時客服只是陪聊。</p></div>
<p class="note" style="margin-top:24px">陪玩 AI：量隊友、調參數用 seed 1–2；驗證換成 seed 3–4。表格裡的「AI 方法本身」是把 seed 5 當成測試隊友來量的對照。</p>""",
      "最終實驗（還沒跑）：受測 AI 和測試隊友一起玩，看分數排名。這次的步驟是先確認測試隊友像人；"
      "因為是兩人遊戲，測試隊友一定要有人陪它玩，所以借受測 AI 來陪玩。", "alt")

# metrics
mt = [("分工與換工作（核心）", [("SR 換邊率", "每 50 步看主要做哪邊，前後不同算換一次", "多常換？", "0.38–0.49", "調參數"),
                              ("SI 分工程度", "0 = 兩邊各半，1 = 只做一邊", "整體偏不偏？", "0.42–0.49", "驗證"),
                              ("dwell 持續度", "連續做同一邊幾件才換", "一次做多久？", "6–13 件", "驗證")]),
      ("和隊友的互動", [("react、sw_same、sw_diff", "和隊友是否互補；隊友同邊 / 不同邊時換邊的機率", "換工作是在回應隊友嗎？", "", "驗證")]),
      ("能力", [("soups 湯數", "一局兩人做了幾碗湯", "能力差太多會混淆結果", "3.5–8", "驗證")]),
      ("細部動作", [("idle、interact", "站著不動、按互動鍵的比例", "統計對了但動作很怪？", "", "驗證")])]
tb = '<table class="tbl"><tr><th class="l">面向</th><th class="l">指標</th><th class="l">意思</th><th class="l">回答的問題</th><th>真人</th><th>用途</th></tr>'
for grp, ms in mt:
    for i, (n, mean, q, hv, use) in enumerate(ms):
        g = f'<td class="l" rowspan="{len(ms)}"><b>{esc(grp)}</b></td>' if i == 0 else ""
        u = f'<td class="ok">{use}</td>' if use == "調參數" else f"<td>{use}</td>"
        tb += f'<tr>{g}<td class="l"><b>{esc(n)}</b></td><td class="l">{esc(mean)}</td><td class="l">{esc(q)}</td><td>{hv}</td>{u}</tr>'
tb += "</table>"
slide("metrics", f"""<p class="eyebrow">指標</p>
<h2>量什麼、為什麼選這些</h2>
{tb}
<p class="note" style="margin-top:16px">洋蔥邊 = 拿洋蔥、放進鍋；送餐邊 = 拿盤、盛湯、送出。每人每局（400 步）算一次。只用 SR 調參數；SI、dwell 調好後<b>自動</b>也像人，才算真的像。</p>""",
      "為什麼 SR 調參數：新隊友唯一的參數是換工作的機率，最直接控制「多常換」。互動類有限制（缺口頁）。"
      "soups：隊友能力差太多，之後分數變了就分不出原因。idle、interact：抓動作怪的隊友，但和真人資料直接比有時間尺度問題（缺口頁）。")

# 3 method
slide("method", """<p class="eyebrow">方法</p>
<h2>怎麼判斷「像不像人」</h2>
<div class="flow">
<div class="step"><p class="k">1. 陪玩</p><p>測試隊友和 12 個陪玩 AI 各玩一局，兩個位置都玩</p></div>
<x-shape kind="arrow-right" class="arrow"></x-shape>
<div class="step"><p class="k">2. 逐步記錄</p><p>每一步做了什麼：拿洋蔥、送餐、不動、互動…</p></div>
<x-shape kind="arrow-right" class="arrow"></x-shape>
<div class="step"><p class="k">3. 同一支程式</p><p>和真人資料用完全相同的計算方式</p></div>
<x-shape kind="arrow-right" class="arrow"></x-shape>
<div class="step"><p class="k">4. 打分</p><p><b>ratio</b> = 和真人的差距 ÷ 人和人之間的正常差距</p></div>
</div>
<div class="row" style="margin-top:48px">
<div class="col"><div class="card hl"><p class="tag">及格標準（事先定好）</p><h3>ratio ≤ 1 → 和真人分不出來</h3><p>把真人資料隨機分兩半 500 次，兩半之間差距的第 95 百分位就是「正常差距」。</p></div></div>
<div class="col"><div class="card"><p class="tag">不用練習題當考題</p><p><b>調參數：</b>只看換邊率 SR</p><p><b>驗證：</b>SI、dwell、react、sw_same、sw_diff、soups，不參與調整；並換一批沒用過的陪玩 AI、玩新的對局</p></div></div>
</div>""",
      "SR = 每 50 步看主要做哪邊，前後不同算換一次（真人 0.38–0.49）。SI = 分工程度，0 兩邊各半、1 只做一邊。"
      "dwell = 連續做同一邊幾件才換（真人 6–13 件）。陪玩的 AI 只是讓遊戲能進行，看的是被量的隊友自己的行為。")

# 4 phase B
rows = [("R（官方 20 個測試隊友）", [1.96, 2.02, 2.23, 1.19]),
        ("AI 方法本身（對照）", [1.66, 0.72, 1.20, 3.61]),
        ("固定時間換一次（第 200 步）", [2.30, "0.86–1.15", 2.74, 1.96])]
cols = ["SR 換邊率", "SI 分工", "dwell 持續度", "soups 湯數"]
tb = '<table class="tbl"><tr><th class="l">隊友</th>' + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"
for name, v in rows:
    tb += f'<tr><td class="l">{esc(name)}</td>' + "".join(
        f'<td>{x}</td>' if isinstance(x, str) else f'<td class="ok">{x:.2f} ✓</td>' if x <= 1 else f'<td class="bad">{x:.2f}</td>' for x in v) + "</tr>"
tb += "</table>"
slide("phaseb", f"""<p class="eyebrow">現有的隊友</p>
<h2>R 正好缺「會換工作」</h2>
{tb}
<p class="note" style="margin-top:16px">數字 = ratio（三張地圖平均）。藍底 ✓ = ≤ 1，和真人分不出來；其他 = 差了幾倍。</p>
<div class="row" style="margin-top:32px">
<div class="col"><div class="card"><p class="tag">R</p><p>成員大多從頭到尾只做一邊，真人會換。換邊、分工、持續度都差約 2 倍。</p></div></div>
<div class="col"><div class="card hl"><p class="tag">影響設計</p><p>「固定時間換一次」也不像人：換前換後都做太久同一邊。要<b>在隨機時間、多次地換</b>。</p></div></div>
</div>""",
      "R 的差距就是 project 要的「R 缺少這個面向」的量化版本。固定時間換的那列是兩個方向（洋蔥→送餐、送餐→洋蔥）的平均。")

# 5 spells
ch = grouped_bars("真人連續做同一邊的平均步數（洋蔥邊、送餐邊）", ["random1", "random3", "unident_s"],
                  [("洋蔥邊", BLUE, [94, 120, 56]), ("送餐邊", ORANGE, [46, 58, 47])],
                  w=900, h=520, ymin=0, ymax=140, ticks=(0, 40, 80, 120), fmt="{:.0f}")
slide("spells", f"""<p class="eyebrow">設計依據</p>
<h2>真人換工作的時機接近隨機</h2>
<div class="row">
<div style="width:900px"><h3>連續做同一邊的平均步數</h3>{legend([("洋蔥邊", BLUE), ("送餐邊", ORANGE)])}{ch}</div>
<div class="col">
<div class="card"><p class="num">接近隨機</p><p>統計上接近「每一步有固定機率換」→ 新隊友採用這個設計，只有一個參數 h。</p></div>
<div class="card"><p class="num">每步 1–2%</p><p>真人換工作的機率，給了 h 合理的範圍。</p></div>
<div class="card"><p class="num">洋蔥邊 ≈ 2 倍久</p><p>random1、random3 的洋蔥邊做得比送餐邊久 → 下一步的改進方向。</p></div>
</div></div>""",
      "平均多久換一次：random1 71 步、random3 90 步、unident_s 52 步。CV 0.83–0.96，接近指數分布的 1。")

# 6 bsw design
sw = [(0, 1), (36, 0), (102, 1), (168, 0), (184, 1), (204, 0), (222, 1), (350, 0), (366, 1), (393, 0)]
W, x0, x1 = 1600, 40, 1560
sc = lambda t: x0 + t / 400 * (x1 - x0)
svg = [f'<svg width="{W}" height="200" viewBox="0 0 {W} 200" aria-label="一局 400 步中，隊友在不同 R 成員之間切換的時間軸">']
for i, (t, m) in enumerate(sw):
    t2 = sw[i + 1][0] if i + 1 < len(sw) else 400
    svg.append(f'<rect x="{sc(t) + 1:.1f}" y="40" width="{sc(t2) - sc(t) - 2:.1f}" height="70" rx="4" fill="{BLUE if m == 0 else ORANGE}"/>')
for t in (0, 100, 200, 300, 400):
    svg.append(T(sc(t), 150, f"第 {t} 步", 22, SOFT, "middle"))
svg.append(T(x0, 26, "實際一局的例子：每一步有機率 h 換成另一個成員來操作", 24, NAVY, "start", 700))
svg.append("</svg>")
slide("bswdesign", f"""<p class="eyebrow">新的 non-stationary 隊友</p>
<h2>Bias-switching partner：R 的成員在隨機時間互相切換</h2>
{legend([("偏洋蔥的成員", BLUE), ("偏送餐的成員", ORANGE)])}
{''.join(svg)}
<div class="row" style="margin-top:32px">
<div class="col"><div class="card"><p class="tag">和 R 唯一的差別是「會換」</p><p>合作分數下降，就能歸因到「隊友會變」。</p></div></div>
<div class="col"><div class="card"><p class="tag">每一段都是真正的 AI</p><p>不是寫死的規則，避免「隊友是 script」的混淆。</p></div></div>
<div class="col"><div class="card hl"><p class="tag">公平：成員只從 R 挑</p><p>R 被刻意排除在 HSP 的訓練之外；別處的 AI 可能是 HSP 看過的。</p></div></div>
</div>
<p class="note" style="margin-top:20px">隊友手上有 R 的 20 個成員。h 試了 7 個值、每個 96 局，只看換邊率挑：random1 0.04，random3、unident_s 0.08。</p>""",
      "程式在 harness.py 的 BiasSwitchPolicy。R 被排除在 HSP 訓練之外的根據：ZSC-Eval 的 bias_agent_vars.py 列出的 seed 正好是 R 的。")

# 7 validation
items = [("新隊友", 12, BLUE), ("AI 方法本身", 11, GRAY), ("R", 6, ORANGE), ("固定時間換一次", 2, GRAY)]
ch = hbars("6 個驗證指標乘 3 張地圖，共 18 格，各隊友及格的格數", items, w=960, h=440, vmax=18, fmt="{:.0f} / 18", labw=280)
slide("valid", f"""<p class="eyebrow">驗證（沒用過的陪玩 AI、新的對局）</p>
<h2>新隊友及格的格數是 R 的兩倍</h2>
<div class="row">
<div style="width:960px"><h3>及格格數（6 個驗證指標 × 3 張地圖 = 18）</h3>{ch}
<p class="note">藍 = 新隊友，橘 = R。固定時間換一次：兩個方向分別 3 和 1。</p></div>
<div class="col">
<div class="card hl"><p class="num">6/6 vs 0/6</p><p>最核心的分工行為（SI、dwell）：新隊友全部及格，R 全部不及格。</p></div>
<div class="card"><p class="num">其他沒變差</p><p>補上「會換」之後，其他指標沒有因此變得更不像人。</p></div>
</div></div>""",
      "6 個驗證指標：SI、dwell、react、sw_same、sw_diff、soups。換邊率（SR，調參數用）新隊友 2/3 張地圖及格，R 0/3。"
      "idle、interact 不算在內，原因見缺口那頁。")

# 8 reward
HZ = [0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08]
rw = {"unident_s": [278.5, 265.2, 249.0, 255.4, 234.0, 235.6, 229.8],
      "random1": [133.8, 139.4, 128.5, 129.6, 134.0, 130.6, 139.2],
      "random3": [73.5, 73.5, 73.5, 70.4, 68.5, 74.4, 73.1]}
cols3 = {"unident_s": BLUE, "random1": ORANGE, "random3": GRAY}
w, h = 1000, 560; Lm, Tp, Bm, Rm = 100, 30, 90, 160
xs = lambda i: Lm + i / 6 * (w - Lm - Rm)
ys = lambda v: Tp + (110 - v) / 40 * (h - Tp - Bm)
s = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-label="團隊分數隨隊友切換速率的變化，以不切換時為 100%">']
for t in (70, 80, 90, 100, 110):
    s.append(f'<line x1="{Lm}" x2="{w - Rm}" y1="{ys(t):.1f}" y2="{ys(t):.1f}" stroke="{GRAY if t == 100 else GRID}" stroke-width="{2 if t == 100 else 1}"/>')
    s.append(T(Lm - 12, ys(t) + 8, f"{t}%", 22, SOFT, "end"))
for L, vals in rw.items():
    pct = [v / vals[0] * 100 for v in vals]
    s.append(f'<polyline points="{" ".join(f"{xs(i):.1f},{ys(p):.1f}" for i, p in enumerate(pct))}" fill="none" stroke="{cols3[L]}" stroke-width="3"/>')
    for i, p in enumerate(pct):
        s.append(f'<circle cx="{xs(i):.1f}" cy="{ys(p):.1f}" r="6" fill="{cols3[L]}" stroke="#FBFBF8" stroke-width="2"/>')
    s.append(T(xs(6) + 14, ys(pct[-1]) + 8, f"{L} {pct[-1] - 100:+.0f}%", 22, INK))
for i in range(7):
    s.append(T(xs(i), h - Bm + 34, f"{HZ[i]:g}", 22, SOFT, "middle"))
s.append(T(Lm + (w - Lm - Rm) / 2, h - 16, "隊友每步換人的機率 h（越右越常換）", 22, SOFT, "middle"))
s.append("</svg>")
slide("reward", f"""<p class="eyebrow">有考驗到 AI</p>
<h2>隊友換得越快，合作分數越低</h2>
<div class="row">
<div style="width:1000px"><h3>團隊分數（不換時 = 100%，12 個 AI 平均）</h3>{legend([("unident_s", BLUE), ("random1", ORANGE), ("random3", GRAY)])}{''.join(s)}</div>
<div class="col">
<div class="card hl"><p class="num">最多 −22%</p><p>unident_s：279 → 230 分（−18%）；只在兩個極端成員間切換的版本 −22%。</p></div>
<div class="card"><p class="tag">代表什麼</p><p>non-stationary 確實是 AI 的弱點，值得測。</p></div>
<div class="card"><p class="tag">還不知道的</p><p>哪個方法受影響最大：要等隊友全部及格後的排名實驗。</p></div>
</div></div>""",
      "random1、random3 的 20 成員版本幾乎不變；random1 只在兩個極端成員間切換的版本掉 10%。這是 12 個 AI 的平均，不是方法排名。")

# 9 gaps
slide("gaps", """<p class="eyebrow">還沒及格的地方</p>
<h2>缺口、原因、怎麼補</h2>
<table class="tbl">
<tr><th class="l" style="width:22%">缺口</th><th class="l" style="width:40%">原因</th><th class="l">下一步</th></tr>
<tr><td class="l"><b>random1 換邊率不夠</b>（1.34）</td><td class="l">R 在 random1 沒有會做事的送餐專職者，換來換去都在做洋蔥</td><td class="l">洋蔥邊、送餐邊用不同的換工作機率；在公平的前提下補成員</td></tr>
<tr><td class="l"><b>互動類指標有限制</b><br>react、sw_same、sw_diff</td><td class="l">只看紀錄分不出誰在配合誰：陪玩的 AI 很會補位，功勞會算到隊友頭上</td><td class="l">只當描述用；另做「看隊友才換」的版本來比較</td></tr>
<tr><td class="l"><b>閒置、互動比例</b><br>所有 AI 都差 3–5 倍</td><td class="l">真人是即時玩，想事情沒按鍵就記成「不動」（真人 53%，AI 0–12%）</td><td class="l">只看「有在動的步數」：random1 互動比例 真人 0.129、R 0.134</td></tr>
<tr><td class="l"><b>湯做得比人多</b></td><td class="l">AI 手比人快</td><td class="l">請助教決定要不要保留這個指標</td></tr>
</table>""",
      "閒置、互動改定義是看了結果才改的，所以要先請助教同意，目前沒算進及格數。", "alt")

# 10 next
slide("next", """<p class="eyebrow">下一步</p>
<h2>先請助教定標準，補完缺口再跑排名</h2>
<div class="row">
<div class="col"><h3>請助教決定</h3>
<div class="card"><p>1. 閒置、互動比例改成只看「有在動的步數」，可以嗎？</p></div>
<div class="card"><p>2. soups（湯數）要不要保留？</p></div>
<div class="card"><p>3. 互動類指標只當描述用，可以嗎？</p></div>
<div class="card"><p>4. 「及格」怎麼定：全部及格，還是核心（SI、dwell、SR）全過、其他多數過？</p></div>
</div>
<div class="col"><h3>我們接著做</h3>
<div class="card"><p>補 random1：洋蔥邊、送餐邊的換工作機率不同</p></div>
<div class="card"><p>做「看隊友才換」的版本，和隨機版比誰更像人；兩者都當隊友池的子元件</p></div>
<div class="card hl"><p><b>隊友及格之後</b>：6 個方法 × 新隊友池，看排名變不變、哪種變化讓哪個方法吃虧</p></div>
</div></div>""",
      "運算：大約 7,600 局，平行跑不到半小時，沒有重新訓練任何 AI。")
print("ok", sorted(os.listdir(R + "/slides")))
