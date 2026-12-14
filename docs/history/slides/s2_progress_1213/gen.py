"""Generate the S2 12/13 deck files (deck.json, deck.css, slides/*.html) with data-driven SVG charts."""
import json, os
R = os.path.dirname(os.path.abspath(__file__)) + "/project"
os.makedirs(R + "/slides", exist_ok=True)
BLUE, ORANGE, GRAY, NAVY, INK, SOFT, GRID = "#257de0", "#f47230", "#8a94a3", "#14213D", "#3F4A5C", "#5A6474", "#E3E6EB"
FONT = "'Noto Sans TC', Arial, sans-serif"

ORDER = ["cover", "summary", "method", "phaseb", "retract", "idle", "biasw", "spells", "bswdesign",
         "hazard", "valid", "s4", "next"]
deck = {"v": 5, "createdOnFiles": {"v": 1, "at": "2026-12-13T11:06:59Z"}, "lists": "css",
        "format": {"v": 1, "shared": ["project/deck.css"]}, "title": "S2 進度 12/13（組內討論）",
        "order": ORDER, "cover": "cover",
        "sections": {"s1": {"description": "開場與一頁摘要", "start": "cover"},
                     "s2": {"description": "怎麼量、現有 partner 有多像 human", "start": "method"},
                     "s3": {"description": "要收回或不能用的東西", "start": "retract"},
                     "s4": {"description": "新的 bias-switching partner 與驗證", "start": "spells"},
                     "s5": {"description": "和 S4 合併、下一步", "start": "s4"}},
        "faces": {"noto-sans-tc": {"family": "Noto Sans TC",
                                   "href": "https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;700&display=swap"}},
        "designSystems": []}
json.dump(deck, open(R + "/deck.json", "w"), ensure_ascii=False, indent=1)

CSS = f"""
section {{ padding:128px; background:#FBFBF8; font-family:{FONT}; color:{INK}; display:flex; flex-direction:column; }}
section.alt {{ background:#F1F4F8; }}
section.dark {{ background:{NAVY}; color:#D5DEEA; }}
.eyebrow {{ font-size:24px; font-weight:700; color:#1d68bd; letter-spacing:2px; margin:0 0 12px 0; }}
.dark .eyebrow {{ color:#8DBDF2; }}
h1 {{ font-size:88px; line-height:1.15; color:#F4F6FA; font-weight:700; margin:0 0 32px 0; }}
h2 {{ font-size:52px; line-height:1.2; color:{NAVY}; font-weight:700; margin:0 0 40px 0; }}
.dark h2 {{ color:#F4F6FA; }}
h3 {{ font-size:32px; line-height:1.3; color:{NAVY}; font-weight:700; margin:0 0 12px 0; }}
p {{ font-size:26px; line-height:1.55; margin:0; }}
.lead {{ font-size:32px; line-height:1.5; color:#D5DEEA; }}
.note {{ font-size:24px; color:{SOFT}; line-height:1.5; }}
.dark .note {{ color:#AFC0D6; }}
.row {{ display:flex; gap:48px; align-items:flex-start; }}
.col {{ flex:1; display:flex; flex-direction:column; gap:24px; }}
.grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:32px; }}
.card {{ background:#FEFEFC; border:2px solid {GRID}; border-radius:16px; padding:28px 32px; }}
.alt .card {{ background:#FBFBF8; }}
.card p {{ font-size:24px; color:{INK}; }}
.card.hl {{ border-color:{BLUE}; border-width:3px; }}
.card.warn {{ border-color:{ORANGE}; border-width:3px; }}
.num {{ font-size:32px; font-weight:700; color:#1d68bd; margin:0 0 8px 0; }}
.card .tag {{ font-size:24px; font-weight:700; color:#1d68bd; margin:0 0 6px 0; }}
.card .tagw {{ font-size:24px; font-weight:700; color:#B8461A; margin:0 0 6px 0; }}
.big {{ font-size:160px; font-weight:700; line-height:1; color:#F4F6FA; margin:0 0 24px 0; }}
.tbl {{ border-collapse:collapse; width:100%; }}
.tbl th {{ font-size:24px; color:{NAVY}; font-weight:700; text-align:center; padding:12px 10px; border-bottom:3px solid {NAVY}; }}
.tbl th.l, .tbl td.l {{ text-align:left; }}
.tbl td {{ font-size:24px; text-align:center; padding:10px 10px; border-bottom:1px solid {GRID}; color:{INK}; }}
.tbl td.ok {{ background:#DCEBFB; color:#0F4F95; font-weight:700; }}
.tbl td.bad {{ color:#9A3A12; }}
ul.b {{ margin:0; padding-left:36px; }}
ul.b li {{ font-size:26px; line-height:1.55; margin:0 0 10px 0; }}
.flow {{ display:flex; align-items:center; gap:20px; }}
.step {{ flex:1; background:#FEFEFC; border:2px solid {GRID}; border-radius:16px; padding:24px 24px; }}
.step p {{ font-size:24px; }}
.step .k {{ font-size:28px; font-weight:700; color:{NAVY}; margin:0 0 8px 0; }}
.arrow {{ width:40px; height:28px; background:{GRAY}; }}
.take {{ background:{NAVY}; border-radius:16px; padding:24px 32px; }}
.take p {{ color:#F4F6FA; font-size:26px; }}
"""
open(R + "/deck.css", "w").write(CSS.strip() + "\n")


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def T(x, y, s, size=24, fill=INK, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="Noto Sans TC, Arial, sans-serif" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>'


def slide(sid, body, notes, cls=""):
    c = f' class="{cls}"' if cls else ""
    open(f"{R}/slides/{sid}.html", "w").write(f'<section id="{sid}"{c}>\n{body}\n<aside>{esc(notes)}</aside>\n</section>\n')


# ------------------------------------------------------------------ charts
def grouped_bars(title, groups, series, w=980, h=600, ymin=-0.1, ymax=0.4, ticks=(-0.1, 0, 0.1, 0.2, 0.3, 0.4), fmt="{:+.2f}"):
    """groups: labels; series: [(name, color, [values])]"""
    L, Rm, Tp, B = 90, 20, 30, 70
    pw, ph = w - L - Rm, h - Tp - B
    y = lambda v: Tp + (ymax - v) / (ymax - ymin) * ph
    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-label="{esc(title)}">']
    for t in ticks:
        out.append(f'<line x1="{L}" x2="{w - Rm}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID if t else GRAY}" stroke-width="{1 if t else 2}"/>')
        out.append(T(L - 12, y(t) + 8, fmt.format(t) if t else "0", 22, SOFT, "end"))
    gw = pw / len(groups); n = len(series); bw = min(70, gw * 0.75 / n)
    for gi, g in enumerate(groups):
        x0 = L + gi * gw + (gw - n * bw - (n - 1) * 4) / 2
        for si, (name, col, vals) in enumerate(series):
            v = vals[gi]; x = x0 + si * (bw + 4)
            top, bot = (y(v), y(0)) if v >= 0 else (y(0), y(v))
            out.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{max(bot - top, 2):.1f}" rx="4" fill="{col}"/>')
            ly = top - 10 if v >= 0 else bot + 28
            out.append(T(x + bw / 2, ly, fmt.format(v), 22, INK, "middle"))
        out.append(T(L + gi * gw + gw / 2, h - 24, g, 24, NAVY, "middle", 700))
    out.append("</svg>")
    return "".join(out)


def legend(items):
    return '<div style="display:flex;flex-wrap:wrap;gap:12px 32px;margin:0 0 16px 0">' + "".join(
        f'<div style="display:flex;align-items:center;gap:10px"><div style="width:28px;height:18px;border-radius:4px;background:{c}"></div>'
        f'<p style="font-size:24px;color:{INK}">{esc(n)}</p></div>' for n, c in items) + "</div>"


# ------------------------------------------------------------------ 1 cover
slide("cover", """<p class="eyebrow">GROUP 15 · S2 進度 · 12/13 組內討論</p>
<h1>Partner 有多像 human？</h1>
<p class="lead">量了所有現有 partner、做出新的 bias-switching partner，<br>並收回上次的一個結論</p>
<div style="flex:1"></div>
<p class="note">這次完全沒有跑 6 個方法的 ranking 實驗：照助教的意見，partner 通過驗證之前不跑。</p>""",
      "30 秒開場：這兩週我先不跑排名實驗，先確定 partner 像 human。我用 human 資料定了一套指標和「夠像」的門檻，"
      "量了所有現有的 partner。R 在分工相關的指標上都不像 human。我做了一個讓 R 的 agent 隨機互相切換的新 partner，"
      "它在分工指標上全部通過，整體通過的格數是 R 的兩倍，但還沒有全部通過。另外，上次說「human 換邊不看隊友」要收回，"
      "因為那個指標量不準。對 S4 來說，固定時間換一次的設計很不像 human，建議改成隨機時間換。", "dark")

# ------------------------------------------------------------------ 2 summary
slide("summary", """<p class="eyebrow">一頁摘要</p>
<h2>四個主要結果</h2>
<div class="grid2">
<div class="card hl"><p class="tag">① 新 partner</p><h3>比 R 像 human：通過 12/18 格，R 只有 6/18</h3><p>分工程度（SI）和連續做同一邊多久（dwell）：新 partner 6/6 全過，R 0/6。但還沒全部通過。</p></div>
<div class="card warn"><p class="tagw">② 收回</p><h3>「human 換邊不看隊友」不成立</h3><p>這個指標分不出是誰在回應誰：不看隊友的 bot 反而被量成「很會回應」。</p></div>
<div class="card"><p class="tag">③ 指標問題</p><h3>閒置和互動比例不能直接比</h3><p>所有 agent 都超出門檻 3.5–5 倍：human 是即時遊戲，沒按鍵就記成 stay。</p></div>
<div class="card"><p class="tag">④ 給 S4</p><h3>「第 200 步換一次」很不像 human</h3><p>dwell 超出門檻 2.7 倍。隨機時間換比固定時間換像 human 得多。</p></div>
</div>""",
      "照這四點講就好。① 是主要進展；② 是要主動更正的；③ 是要請助教決定的；④ 是和 S4 組員討論的重點。", "alt")

# ------------------------------------------------------------------ 3 method
slide("method", """<p class="eyebrow">方法</p>
<h2>怎麼量：和 human 用同一把尺</h2>
<div class="flow">
<div class="step"><p class="k">1. 配對</p><p>每個 partner 配 12 個 RL ego 陪玩，每張圖 24 局（新 partner 96 局）</p></div>
<x-shape kind="arrow-right" class="arrow"></x-shape>
<div class="step"><p class="k">2. 逐步記錄</p><p>每一步誰做了什麼事件、動作是 stay / move / interact</p></div>
<x-shape kind="arrow-right" class="arrow"></x-shape>
<div class="step"><p class="k">3. 同一支程式</p><p>轉成 human 資料格式，呼叫同一個 <b>seg_metrics()</b></p></div>
<x-shape kind="arrow-right" class="arrow"></x-shape>
<div class="step"><p class="k">4. 比較</p><p><b>ratio</b> = 離 human 的距離 ÷ human 自身雜訊（p95）</p></div>
</div>
<div class="row" style="margin-top:48px">
<div class="col"><div class="card hl"><p class="tag">判斷標準（事先定好）</p><h3>ratio ≤ 1 → 和 human 分不出來</h3><p>partner 和 human 的差距，不超過 human 自己隨機分兩半時的差距。</p></div></div>
<div class="col"><div class="card"><p class="tag">指標分組（避免循環論證）</p><p><b>校準：</b>SR（換邊率），只用來調參數</p><p><b>驗證：</b>SI、dwell、react、sw_same、sw_diff、idle、interact、soups，不參與調參</p></div></div>
</div>""",
      "ego 只是陪玩的隊友，看的是 partner 自己的行為，不是在比較方法。noise ceiling：把 human 局隨機分兩半 500 次，"
      "兩半之間距離的第 95 百分位就是門檻。")

# ------------------------------------------------------------------ 4 phase B table
rows = [("R（20 個 bias agents）", [1.96, 2.02, 2.23, 0.63, 1.66, 1.17, 3.55, 2.53, 1.19]),
        ("RL agents", [1.66, 0.72, 1.20, 0.80, 1.22, 0.70, 4.29, 5.08, 3.61]),
        ("fluid_q0.45（上週的 S2 bot）", [0.78, 0.72, 0.98, 1.44, 2.06, 1.17, 5.05, 3.08, 1.97]),
        ("ComplementAgent（看隊友補位）", [1.75, 1.15, 0.62, 0.88, 1.63, 0.75, 5.09, 4.89, 2.79]),
        ("S4：第 200 步 洋蔥→送餐", [2.27, 0.86, 2.82, 3.24, 2.80, 2.27, 5.07, 3.12, 2.13]),
        ("S4：第 200 步 送餐→洋蔥", [2.32, 1.15, 2.65, 4.43, 3.02, 2.17, 5.07, 2.93, 1.78])]
cols = ["SR", "SI", "dwell", "react", "sw_same", "sw_diff", "idle", "interact", "soups"]
tb = '<table class="tbl"><tr><th class="l">partner</th>' + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"
for name, v in rows:
    tb += f'<tr><td class="l">{esc(name)}</td>' + "".join(
        f'<td class="ok">{x:.2f} ✓</td>' if x <= 1 else f'<td class="bad">{x:.2f}</td>' for x in v) + "</tr>"
tb += "</table>"
slide("phaseb", f"""<p class="eyebrow">PHASE B · 現有的 partner</p>
<h2>R 缺的正是 S2 要測的東西</h2>
{tb}
<p class="note" style="margin-top:16px">數字 = ratio（三張圖平均）。藍底 ✓ = ≤ 1，在 human 雜訊內；其他 = 超出幾倍。</p>
<div class="take" style="margin-top:24px"><p>R 在 SR、SI、dwell 都超出約 2 倍：多半是「從頭到尾只做一邊」的專職者。S4 的固定時間換邊 bot 最不像 human。</p></div>""",
      "R 的 SR、SI、dwell 都約 2 倍 → 這就是 (b)「R 缺少這個面向」的量化版本。RL agents 換得太少（SR 1.66）但分工在範圍內。"
      "上週的 fluid bot 是用 SR 校準的，SI 和 dwell 也剛好在範圍內，但 sw_same 不像。idle、interact 大家都不行，下一頁之後講。"
      "S4 bot：一局只換一次，換前換後都做很久同一邊 → dwell 長；ego 在第 200 步跟著補位 → react 很高。")

# ------------------------------------------------------------------ 5 retract
chart = grouped_bars("react：會看隊友的 agent 與不看隊友的 bot、human，三張圖", ["random1", "random3", "unident_s"],
                     [("ComplementAgent（會看隊友）", BLUE, [0.070, -0.058, 0.010]),
                      ("第 200 步換邊 bot（不看隊友）", ORANGE, [0.354, 0.078, 0.320]),
                      ("human", GRAY, [0.018, -0.019, -0.023])], w=960, h=520)
slide("retract", f"""<p class="eyebrow">要收回的結論</p>
<h2>「human 換邊不看隊友」不成立</h2>
<div class="row">
<div style="width:960px">{legend([("ComplementAgent（會看隊友）", BLUE), ("第 200 步換邊 bot（不看隊友）", ORANGE), ("human", GRAY)])}{chart}
<p class="note">react = 是否互補 − 打亂時間後的互補程度。數字越大 = 看起來越「會回應」。</p></div>
<div class="col">
<div class="card warn"><p class="tagw">結果反過來</p><p>會看隊友的 agent 只在 1/3 張圖顯著；不看隊友的 bot 3/3 張圖都顯著為正。</p></div>
<div class="card"><p class="tag">為什麼</p><p>react 量的是「這一對是否互補」。ego 會補位，所以就算 partner 不看隊友，看起來也互補。只看觀察資料，分不出誰在回應誰。</p></div>
<div class="card"><p class="tag">怎麼處理</p><p>只當描述性指標比較分布；不能再主張「human 是 non-stationary 而不是 reactive」。</p></div>
</div></div>""",
      "這是要主動更正的。上次當時就說還沒驗證這個指標，這次驗證了，指標不可靠。sw_same − sw_diff 也被隊友影響，只是較輕。"
      "保留的描述性差異：human 的 sw_same − sw_diff 三張圖都略負，RL agents 是正的，unident_s 兩者 CI 完全分開。"
      "隨機切換（hazard）還是合理的選擇，理由改成：它是最簡單、只有一個參數的 non-stationary 模型。")

# ------------------------------------------------------------------ 6 idle
def hbars(title, items, w=900, h=420, vmax=0.6, fmt="{:.2f}", labw=300):
    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-label="{esc(title)}">']
    bh = (h - 20) / len(items)
    for i, (lab, v, col) in enumerate(items):
        yy = 10 + i * bh
        out.append(T(labw - 16, yy + bh / 2 + 8, lab, 24, NAVY, "end", 700))
        ww = max(v / vmax * (w - labw - 100), 3)
        out.append(f'<rect x="{labw}" y="{yy + bh * 0.2:.1f}" width="{ww:.1f}" height="{bh * 0.6:.1f}" rx="4" fill="{col}"/>')
        out.append(T(labw + ww + 12, yy + bh / 2 + 8, fmt.format(v), 24, INK))
    out.append("</svg>")
    return "".join(out)


ch = hbars("random1 每步是 stay 的比例", [("human", 0.530, GRAY), ("R", 0.116, BLUE), ("RL agents", 0.068, BLUE), ("scripted bots", 0.0, BLUE)],
           w=860, h=380, vmax=0.6)
slide("idle", f"""<p class="eyebrow">指標問題</p>
<h2>閒置比例：human 資料的時間尺度不同</h2>
<div class="row">
<div class="col"><h3>random1，每步是 stay 的比例</h3>{ch}
<p class="note">human 每步約 0.15 秒，沒按鍵就記成 stay。所有 partner 的 idle、interact 都超出門檻 3.5–5 倍：不是 partner 的問題。</p></div>
<div class="col">
<div class="card hl"><p class="tag">候選修正：用「非 stay 步數」當分母</p>
<table class="tbl"><tr><th class="l">random1</th><th>human</th><th>R</th><th>RL</th></tr>
<tr><td class="l">interact_active</td><td>0.129</td><td>0.134</td><td>0.194</td></tr>
<tr><td class="l">ev_per_active</td><td>0.113</td><td>0.071</td><td>0.157</td></tr></table>
<p style="margin-top:16px">標準化後 ratio 大多落在 0.8–2，可以比較了。</p></div>
<div class="card warn"><p class="tagw">要請助教同意</p><p>這是事後才改的定義，所以目前不算進通過數。soups（每局湯數）也有同樣問題：human 比較慢。</p></div>
</div></div>""",
      "interact_active = interact / (1 − idle)；ev_per_active = 事件數 / 非 stay 步數。對所有 partner 一視同仁，不是為了讓某個 partner 通過。")

# ------------------------------------------------------------------ 7 bias weights
slide("biasw", """<p class="eyebrow">助教的建議：從 bias reward 看行為</p>
<div class="row" style="align-items:center;flex:1">
<div style="width:640px"><p class="big">ρ ≈ 0</p><p class="lead">反推的 reward 權重<br>和實際行為無關</p></div>
<div class="col">
<p class="lead">從 ZSC-Eval 的訓練腳本用 seed 反推每個 bias agent 的權重。用官方自己的評估紀錄（每張圖 176 個 agent）驗證，相關仍是 −0.06 到 0.06。</p>
<p class="lead">→ 公開程式碼還原不了權重，<b>改用實測行為</b>挑選成員。</p>
<p class="note">實測時也發現：random1、random3 的 R 裡沒有「有能力的送餐專職者」。</p>
</div></div>""",
      "試遍所有 offset 和候選清單，最好的相關也只有約 0.2，和多重比較的雜訊差不多。所以「bias reward 看變化快慢」用權重做不到，"
      "改成用 agent 的實測行為（洋蔥比例、SI、SR）描述。", "dark")

# ------------------------------------------------------------------ 8 spells
ch = grouped_bars("human 連續做同一邊的平均步數（洋蔥邊、送餐邊）", ["random1", "random3", "unident_s"],
                  [("洋蔥邊", BLUE, [94, 120, 56]), ("送餐邊", ORANGE, [46, 58, 47])],
                  w=900, h=520, ymin=0, ymax=140, ticks=(0, 40, 80, 120), fmt="{:.0f}")
slide("spells", f"""<p class="eyebrow">替 hazard 模型找根據</p>
<h2>Human 多久換一次角色？</h2>
<div class="row">
<div style="width:900px"><h3>連續做同一邊的平均步數</h3>{legend([("洋蔥邊", BLUE), ("送餐邊", ORANGE)])}{ch}</div>
<div class="col">
<div class="card"><p class="num">每步 0.011–0.019</p><p>human 的換角色速率（hazard = 1 / 平均長度）</p></div>
<div class="card"><p class="num">CV 0.83–0.96</p><p>接近指數分布（CV = 1），但 KS 檢定拒絕：一段工作至少要花幾步。hazard 模型是合理的近似。</p></div>
<div class="card"><p class="num">洋蔥邊 ≈ 2 倍久</p><p>random1、random3 的洋蔥邊做得比送餐邊久。下一版可讓兩邊用不同 hazard。</p></div>
</div></div>""",
      "spell = 連續做同一邊的一段，長度從這段第一個事件算到下一段第一個事件。平均：random1 71 步、random3 90 步、unident_s 52 步。")

# ------------------------------------------------------------------ 9 bsw design
sw = [(0, 1), (36, 0), (102, 1), (168, 0), (184, 1), (204, 0), (222, 1), (350, 0), (366, 1), (393, 0)]
W, x0, x1 = 1600, 40, 1560
sc = lambda t: x0 + t / 400 * (x1 - x0)
svg = [f'<svg width="{W}" height="200" viewBox="0 0 {W} 200" aria-label="一局 400 步中，bias-switching partner 在兩個成員之間切換的時間軸">']
for i, (t, m) in enumerate(sw):
    t2 = sw[i + 1][0] if i + 1 < len(sw) else 400
    svg.append(f'<rect x="{sc(t) + 1:.1f}" y="40" width="{sc(t2) - sc(t) - 2:.1f}" height="70" rx="4" fill="{BLUE if m == 0 else ORANGE}"/>')
for t in (0, 100, 200, 300, 400):
    svg.append(T(sc(t), 150, f"第 {t} 步", 22, SOFT, "middle"))
svg.append(T(x0, 26, "實際一局（h = 0.02）：成員每步以機率 h 換成另一個", 24, NAVY, "start", 700))
svg.append("</svg>")
slide("bswdesign", f"""<p class="eyebrow">PHASE C · 新的 partner</p>
<h2>Bias-switching partner：R 的 agent 隨機互相切換</h2>
{legend([("成員 A：偏洋蔥的 R agent", BLUE), ("成員 B：偏送餐的 R agent", ORANGE)])}
{''.join(svg)}
<div class="row" style="margin-top:32px">
<div class="col"><div class="card"><p class="tag">只有一個參數</p><p>每步切換的機率 h。只看 SR 調 h，其他指標不參與調參。</p></div></div>
<div class="col"><div class="card"><p class="tag">和 R 唯一的差別是「會換」</p><p>每一段都是有能力的 RL policy，排除「隊友是 script」的混淆。</p></div></div>
<div class="col"><div class="card hl"><p class="tag">公平：成員只從 R 挑</p><p>ZSC-Eval 刻意把 R 排除在 HSP 訓練之外；從 R 以外補成員可能用到 HSP 看過的 agent。</p></div></div>
</div>
<p class="note" style="margin-top:20px">兩個版本：bsw_all = 20 個 R agent 互相切換；bsw_pair = 最偏洋蔥和最偏送餐的兩個。</p>""",
      "程式在 harness.py 的 BiasSwitchPolicy。R 排除在 HSP 訓練之外的根據：ZSC-Eval 的 bias_agent_vars.py，"
      "列出的 seed 正好是 R 的 10 個 seed。")

# ------------------------------------------------------------------ 10 hazard sweep
HZ = [0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08]
data = {"random1": ([0.217, 0.249, 0.237, 0.264, 0.273, 0.287, 0.276], [0.153, 0.223, 0.248, 0.334, 0.366, 0.355, 0.328], 0.493),
        "random3": ([0.240, 0.261, 0.274, 0.332, 0.335, 0.358, 0.426], [0.233, 0.218, 0.199, 0.220, 0.227, 0.131, 0.123], 0.443),
        "unident_s": ([0.061, 0.111, 0.163, 0.187, 0.243, 0.260, 0.288], [0.0, 0.119, 0.200, 0.277, 0.339, 0.336, 0.295], 0.377)}
pw, ph = 520, 430
panels = []
for L, (a, b, hum) in data.items():
    Lm, Tp, Bm = 70, 20, 70
    xs = lambda i: Lm + i / 6 * (pw - Lm - 20)
    ys = lambda v: Tp + (0.55 - v) / 0.55 * (ph - Tp - Bm)
    s = [f'<svg width="{pw}" height="{ph}" viewBox="0 0 {pw} {ph}" aria-label="{L}：SR 隨切換速率 h 的變化，human SR {hum}">']
    for t in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
        s.append(f'<line x1="{Lm}" x2="{pw - 20}" y1="{ys(t):.1f}" y2="{ys(t):.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(T(Lm - 10, ys(t) + 8, f"{t:.1f}", 22, SOFT, "end"))
    s.append(f'<line x1="{Lm}" x2="{pw - 20}" y1="{ys(hum):.1f}" y2="{ys(hum):.1f}" stroke="{NAVY}" stroke-width="3" stroke-dasharray="10 8"/>')
    s.append(T(pw - 20, ys(hum) - 12, f"human {hum:.2f}", 22, NAVY, "end", 700))
    for vals, col in ((a, BLUE), (b, ORANGE)):
        pts = " ".join(f"{xs(i):.1f},{ys(v):.1f}" for i, v in enumerate(vals))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="3"/>')
        for i, v in enumerate(vals):
            s.append(f'<circle cx="{xs(i):.1f}" cy="{ys(v):.1f}" r="6" fill="{col}" stroke="#FBFBF8" stroke-width="2"/>')
    for i, hz in enumerate(HZ):
        if i in (0, 3, 6):
            s.append(T(xs(i), ph - Bm + 34, f"{hz:g}", 22, SOFT, "middle"))
    s.append(T(Lm + (pw - Lm - 20) / 2, ph - 8, "切換速率 h", 22, SOFT, "middle"))
    s.append("</svg>")
    panels.append(f'<div><h3>{L}</h3>{"".join(s)}</div>')
slide("hazard", f"""<p class="eyebrow">PHASE C · 校準（只看 SR）</p>
<h2>換得再快，SR 也有上限</h2>
{legend([("bsw_all（20 個成員）", BLUE), ("bsw_pair（2 個成員）", ORANGE), ("human 的 SR（虛線）", NAVY)])}
<div style="display:flex;gap:32px">{''.join(panels)}</div>
<p class="note">random1 到不了 human（R 沒有偏送餐的成員）；random3 的 bsw_pair 不會上升 → 校準失敗。每點 96 局，選 h 前先做單調平滑。</p>""",
      "選定的 h：random1 all 0.04 / pair 0.02；random3 all 0.08 / pair 失敗；unident_s all 0.08 / pair 0.02。"
      "附帶觀察：partner 換得越快，團隊分數越低。unident_s 的 bsw_pair 從 278 降到 216（−22%），bsw_all 從 279 降到 230（−18%），"
      "random1 的 bsw_pair 降 10%，random3 幾乎不變。這證明切換真的讓合作變難，但不是方法排名。")

# ------------------------------------------------------------------ 11 validation
items = [("bsw_all", 12, BLUE), ("RL agents", 11, GRAY), ("ComplementAgent", 10, GRAY), ("bsw_pair", 9, GRAY),
         ("fluid_q0.45", 7, GRAY), ("R", 6, ORANGE), ("fluid_q0.1", 1, GRAY)]
ch = hbars("6 個可比較的驗證指標乘 3 張圖，共 18 格，各 partner 通過的格數", items, w=960, h=520, vmax=18, fmt="{:.0f} / 18", labw=280)
slide("valid", f"""<p class="eyebrow">驗證（沒參與校準的 ego、新的對局）</p>
<h2>新 partner 通過的格數是 R 的兩倍</h2>
<div class="row">
<div style="width:960px"><h3>通過的格數（6 個驗證指標 × 3 張圖 = 18）</h3>{ch}
<p class="note">不含 idle、interact（見前面）。藍 = 新 partner（bsw_all），橘 = R。</p></div>
<div class="col">
<div class="card hl"><p class="num">6/6 vs 0/6</p><p>S2 最核心的 SI + dwell：bsw_all 全過，R 全不過。</p></div>
<div class="card warn"><p class="tagw">還沒過，所以還不能跑 ranking</p>
<ul class="b"><li>random1 的 SR（1.34）</li><li>unident_s 的 react、sw_same</li><li>soups：agent 比 human 快</li></ul></div>
</div></div>""",
      "bsw_all 逐圖：random1 SR 1.34 ✗、soups 1.17 ✗，其他都過；random3 只有 sw_diff 1.08 ✗；unident_s react 1.38、sw_same 1.33、soups 1.25 ✗。"
      "R、RL agents、fluid、ComplementAgent 的數字是 Phase B 的（配 seed 1–2 的 ego），當作對照。")

# ------------------------------------------------------------------ 12 S4
slide("s4", """<p class="eyebrow">S2 + S4 合併</p>
<h2>子元件比較：隨機時間換最像 human</h2>
<table class="tbl">
<tr><th class="l">子元件</th><th class="l">代表 partner</th><th class="l">像 human 嗎</th></tr>
<tr><td class="l"><b>隨機時間換角色</b>（S2，hazard）</td><td class="l">bsw_all</td><td class="l ok">目前最好：12/18</td></tr>
<tr><td class="l">看隊友才換（reactive）</td><td class="l">ComplementAgent</td><td class="l">中等：10/18</td></tr>
<tr><td class="l"><b>固定時間換一次</b>（S4 原本）</td><td class="l">第 200 步換邊 bot</td><td class="l bad">很差：dwell 2.7 倍、react 3–4 倍</td></tr>
<tr><td class="l">從不換（專職）</td><td class="l">R、只做一邊的 bot</td><td class="l bad">差：SI、dwell 都不像</td></tr>
</table>
<h3 style="margin-top:48px">想和 S4 討論的三件事</h3>
<div class="grid2" style="grid-template-columns:1fr 1fr 1fr">
<div class="card"><p class="tag">1</p><p>S4 子元件要不要也改成<b>隨機時間</b>換偏好，而不是固定在第 200 步？</p></div>
<div class="card"><p class="tag">2</p><p>「是否回應隊友」的指標有問題，兩邊都不要用它主張 human 是 non-stationary。</p></div>
<div class="card"><p class="tag">3</p><p>共用同一套指標程式：新 partner 放進 <b>phase_b_partners()</b> 就能用同一張表比。</p></div>
</div>""",
      "程式：human_likeness.py、partner_likeness.py、likeness_analyze.py，都在 GitHub repo。", "alt")

# ------------------------------------------------------------------ 13 next
slide("next", """<p class="eyebrow">下一步</p>
<h2>先請助教確認標準，再補缺口</h2>
<div class="row">
<div class="col"><h3>請助教確認</h3>
<div class="card"><p>1. idle、interact 改用「非 stay 步數」標準化，可以嗎？</p></div>
<div class="card"><p>2. soups 要不要保留？</p></div>
<div class="card"><p>3. react、sw_same、sw_diff 只當描述性指標，可以嗎？</p></div>
<div class="card"><p>4. 「通過」怎麼定：全部通過，還是核心指標全過、其他多數過？</p></div>
</div>
<div class="col"><h3>我們接著做</h3>
<div class="card"><p>補 random1 的 SR：洋蔥邊、送餐邊用不同 hazard（human 洋蔥邊做得比較久）</p></div>
<div class="card"><p>做「看隊友才換」的 reactive 版本，和 hazard 版本比誰更像 human</p></div>
<div class="card hl"><p><b>全部通過之後</b>，才跑 Phase D：6 個方法 × 通過驗證的 partner pool</p></div>
</div></div>""",
      "限制：human 資料少（每張圖 18 局），門檻比較寬；partner 配 RL ego，human 配 human，配 BC（S5）的版本還沒做；"
      "「通過」用的是點估計，沒考慮 ratio 本身的不確定性。")
print("ok", sorted(os.listdir(R + "/slides")))
