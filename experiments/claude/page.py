"""One-page version of the report for sharing: docs/claude/page/index.html. Numbers from results/tables, like report.py."""
import os, re
from report import CA, cz, TR, AD, MG, TH, PE, SW, SC, SV, NAME, t5, ad, mg, n, ci, get, pct, ID, MAPS, sim
OUT = os.path.join(sim.HERE, "..", "..", "docs", "claude", "page"); os.makedirs(OUT, exist_ok=True)
MN = dict(random1="Coordination Ring", random3="Counter Circuit", unident_s="Asymmetric Advantages", mean="三張圖平均")
rec = 100 * ID[ID.step == 25].correct.mean()


def bars(rows, top, unit="分"):
    """rows: (label, value, class)"""
    return '<div class="bars">' + "".join(f'<div class="row {c}"><span>{l}</span><i><b style="width:{max(0.6, 100 * max(v, 0) / top):.1f}%"></b></i><strong>{n(v, 1 if 0 < abs(v) < 10 else 0)}</strong></div>' for l, v, c in rows) + "</div>"


def table(head, rows): return '<div class="scroll"><table><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table></div>"


CSS = """
:root{color-scheme:light dark;--bg:light-dark(#fff,#070f26);--ink:light-dark(#10182c,#e8ecf7);--soft:light-dark(#eef1f8,#101c3f);--mute:light-dark(#55607c,#a3aecb);--hot:light-dark(#c70d53,#ff5c96);--bar:light-dark(#9aa6c4,#56658f);--line:light-dark(#d5dbea,#24335f)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.7 "Red Hat Text","Noto Sans TC",system-ui,sans-serif;overflow-x:clip}
h1,h2,h3{font-family:"Red Hat Display","Noto Sans TC",system-ui,sans-serif;line-height:1.2;margin:0}
h1{font-size:clamp(32px,5vw,50px);line-height:1.12}h2{font-size:clamp(24px,3vw,32px);margin-bottom:14px}h3{font-size:19px;margin-bottom:6px}
p{margin:0 0 14px;max-width:44em}
.in{max-width:1160px;margin:auto;padding-inline:20px}
.band{background:#0b1f4b;color:#fff;padding-block:44px 40px}
.hero{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:40px;align-items:center}
.hero p{font-size:18px;color:#d8e0f5;margin-top:18px}
.fig{background:#fff;color:#10182c;border-radius:10px;padding:22px 22px 18px;--bar:#9aa6c4;--hot:#c70d53;--mute:#55607c;--soft:#eef1f8}
.fig h3{font-size:16px;margin:4px 0 8px}.fig h3+.bars{margin-bottom:18px}.fig p{font-size:14px;color:#55607c;margin:0}
section{padding-block:40px 26px}section.alt{background:var(--soft)}
.two{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:36px;align-items:start}
.row{display:grid;grid-template-columns:minmax(0,12em) minmax(0,1fr) 3.2em;gap:12px;align-items:center;margin-block:9px;line-height:1.35}
.row i{display:block;height:26px}.row b{display:block;height:100%;background:var(--bar);border-radius:0 4px 4px 0}.row strong{font:700 20px "Red Hat Display",sans-serif;text-align:right}
.hot b{background:var(--hot)}.hot strong{color:var(--hot)}.row span{font-size:15px}
.swap{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);gap:10px 14px;align-items:center;margin:8px 0 18px}
.swap div{background:var(--bg);border:2px solid var(--line);border-radius:10px;padding:12px 14px;line-height:1.4}.swap .to{grid-row:1/3;grid-column:3}.swap em{font-style:normal;font-weight:700;color:var(--mute);text-align:center;font-size:14px}.swap .bad{border-color:var(--hot)}.swap em.bad{color:var(--hot);border:0}
table{border-collapse:collapse;width:100%;font-size:15px}th{text-align:left;color:var(--mute);font-weight:600}th,td{padding:9px 12px 9px 0;border-bottom:1px solid var(--line);vertical-align:top}
.scroll{overflow-x:auto}li{margin-bottom:8px;max-width:46em}ul,ol{padding-left:1.3em;margin:0 0 14px}
a{color:inherit}.say{font:700 clamp(20px,2.4vw,26px)/1.4 "Red Hat Display","Noto Sans TC",sans-serif;max-width:32em}
footer{padding-block:24px 40px;color:var(--mute);font-size:14px}
@media(max-width:820px){.hero,.two{grid-template-columns:minmax(0,1fr)}.row{grid-template-columns:minmax(0,8.5em) minmax(0,1fr) 3em}table{font-size:13px}}
"""


def main():
    tp = lambda c, l="mean", g="all 5": t5(c, l, g); M = lambda w, l="mean": mg(w, l); top = M("specialist")[0] * 1.02
    people = ""; puzzle = ""
    if CA is not None:
        w = max(cz("hsp", "loss")[0], 1) * 1.02; puzzle = f"""<section class="alt"><div class="in"><h2>謎題解開:隊友會換的時候,記憶是包袱</h2><div class="two"><div>{bars([("HSP", cz("hsp", "loss")[0], "hot"), ("HSP,記憶清空", cz("hsp", "loss_erased")[0], ""), ("E3T,本來就沒有記憶", cz("e3t", "loss")[0], "")], w)}<p>隊友從「固定」變成「會換角色」時,每局少幾分。負的代表反而變高。</p></div><div><p>隊友開始換角色時,HSP 掉最多。我們把它的記憶在每一步清空,再跑一次:損失從 {n(cz("hsp", "loss")[0])} 分變成 {n(cz("hsp", "loss_erased")[0])} 分。記憶造成的損失是 {ci(cz("hsp", "caused"), 0)} 分,其他四個方法是 {ci(cz("other 4", "caused"), 0)} 分。</p><p>隊友換了,原本正確的記憶就變成錯的記憶。E3T 沒有東西可以記錯,所以它贏了。這個預測在跑之前就寫下來了。</p></div></div><p class="say">我們自己的測驗沒有獎勵適應,反而在懲罰適應。</p></div></section>
"""
    if TH is not None:
        people = f"<h3>換成「真人的複製品」也一樣</h3><p>每位真人各自一個 behavior cloning 模型,每張圖 12 位。公開方法對這位隊友的記憶值 {ci(t5('partner_memory', t=TH))} 分,當下看到的隊友值 {ci(t5('see_partner', t=TH), 0)} 分。" + (f"另外 6 位也做了專家和合併版:沒有記憶的合併版 {n(get(PE, layout='mean', what='merged')[0])} 分,對的專家 {n(get(PE, layout='mean', what='specialist')[0])} 分。" if PE is not None else "") + "這是用真人資料訓練的代理,不是新的真人實驗。</p>"
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>會適應的隊友,真的有在適應嗎?</title>
<meta name="claude:search" content="Research report in Traditional Chinese on ad-hoc teamwork in reinforcement learning. It asks whether agents called adaptive really adapt to their partner, using a memory transplant test in Overcooked. Shows bar charts of scores and of points lost with the wrong partner's memory, tables per map, hypotheses, limits and questions for discussion.">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;700&family=Red+Hat+Display:wght@700&family=Red+Hat+Text:wght@400;700&display=swap">
<style>{CSS}</style></head><body>
<header class="band"><div class="in hero"><div><h1>「會適應」的隊友,真的有在適應嗎?</h1>
<p>Ad-hoc teamwork 的高分,主要買到「看到什麼就怎麼反應」的穩健,看不出 agent 有沒有「認出你是誰」的適應。</p>
<p>我們提出一個不用重新訓練、不用真人的檢驗。它在五種公開方法裡找出唯一明顯會認人的 HSP,而 HSP 的分數只排第 {int(SC.loc["hsp", "rank"])}。</p></div>
<div class="fig"><h3>平常的分數:差不多</h3>{bars([("合併版,沒有記憶", M("best_single")[0], ""), ("先認人,再換打法", M("built")[0], "")], top)}<h3>換成別的隊友的記憶,少幾分</h3>{bars([("合併版,沒有記憶", 0, ""), ("先認人,再換打法", M("built_memory")[0], "hot")], top)}<p>分數差不多,能力卻相反。這個檢驗分得出來。</p></div></div></header>
<section><div class="in two"><div><h2>一個沒有記憶的 agent,贏了我們的適應測驗</h2><p>我們先前做了會隨你的行為換角色的隊友,想獎勵會適應的 agent。結果 E3T 從第 5 名變成第 1 名(169.1 分,和 MEP 的 168.4 幾乎同分)。但公開的 E3T 沒有記憶,每一步只看當下的畫面,根本無從認識隊友。</p><p>所以分數高,不代表有我們想測的能力。我們要的是「有這個能力,若且唯若,通過測驗」。</p></div>
<div><h2>檢驗:把別人的記憶塞給它</h2><div class="swap"><div>另一局,<strong>同一個</strong>隊友 A</div><em>對的記憶 →</em><div class="to">Agent 正在和<strong>隊友 A</strong> 玩</div><div class="bad">另一局,<strong>別的</strong>隊友 B</div><em class="bad">錯的記憶 →</em></div><p>兩種都是別局的記憶,唯一的差別是記的是不是對的隊友。如果 agent 真的靠記憶適應,換成 B 的記憶就應該掉分。這個預期在跑完整實驗之前就寫下來了。</p></div></div></section>
<section class="alt"><div class="in"><h2>公開的 agent 大多只會反應;會認人的那個,分數不是最高</h2><div class="two"><div>{bars([(f"{NAME[k]},分數第 {int(SC.loc[k, 'rank'])}", tp("partner_memory", g=k)[0], "hot" if k == "hsp" else "") for k in SC.index if k in sim.MEMORY], tp("partner_memory", g="hsp")[0] * 1.02)}<p>換成錯的隊友的記憶,每局少幾分(一碗湯 20 分)。每種方法 5 個 checkpoint、3 張圖、20 個官方隊友。</p></div><div><p>五種方法平均,拿掉當下看到的隊友少 {n(tp("see_partner")[0])} 分,拿掉對這一局的記憶少 {n(tp("game_memory")[0])} 分,拿掉對這位隊友的記憶只少 {n(tp("partner_memory")[0], 1)} 分。它們靠眼前反應,不太靠認識你。</p><p>HSP 是例外({ci(tp("partner_memory", g="hsp"))} 分),3 張圖、5 個 checkpoint 全部為正。它是唯一用「偏好不同的隊友」訓練的方法,評估隊友也是用同一種做法產生的。這個解釋是看到結果才想到的,不是事先的假設。</p><p>{int(SV.n.iloc[0])} 個「checkpoint × 地圖」裡,分數和隊友記憶幾乎沒有相關(r = {n(SV["mean"].iloc[0], 2)})。</p></div></div></div></section>
{puzzle}<section><div class="in"><h2>官方 benchmark 也看不出來,因為它幾乎不考認人</h2><div class="two"><div>{bars([("拿錯隊友的專家", M("wrong")[0], ""), ("所有專家合併,沒有記憶", M("best_single")[0], "hot"), ("對的隊友的專家", M("specialist")[0], "")], top)}<p>每局的團隊分數,30 個官方隊友。</p></div><div><p>官方隊友是依「最佳打法彼此不同」挑出來的,也確實不同:拿錯專家,分數剩不到一半。但把所有專家合併成一個沒有記憶的網路,還有上限的 {pct:.0f}%。知道隊友是誰,平均只多 {ci(M("headroom"))} 分。</p><p>想像一個隊友永遠待在左邊,你就去右邊;另一個永遠待在右邊,你就去左邊。打法完全相反,但你不必記得他是誰,看一眼就知道。</p></div></div><p class="say">隊友多樣,不等於需要適應。</p></div></section>
<section><div class="in"><h2>會適應的 agent,這個檢驗抓得到</h2><p>我們刻意做了一個會適應的 agent:比對隊友的動作像哪一種已知隊友,再換成對應的專家。{rec:.0f}% 的對局在 25 步內就認對(一局 400 步)。它平常拿 {n(M("built")[0])} 分,和沒有記憶的合併版({n(M("best_single")[0])} 分)差不多;拿到錯的記憶,少 {ci(M("built_memory"), 0)} 分。</p>{people}</div></section>
<section><div class="in"><h2>以後宣稱「會適應」,請多報兩個數字</h2>{table(["對象", "要報的數字", "怎麼算", "這次量到的"], [["Benchmark", "認人值幾分", "每個隊友的專家 − 一個沒有記憶的 policy", ci(M("headroom"))], ["Agent", "錯的記憶讓它少幾分", "對的隊友的記憶 − 錯的隊友的記憶", ci(tp("partner_memory"))]])}<p style="margin-top:16px">挑評估隊友時,看「認人值幾分」,不是看「隊友多不多樣」。認人很值錢的隊友另外放一條「適應賽道」,不要和其他隊友平均在一起。</p></div></section>
<section class="alt"><div class="in two"><div><h2>還不能說的</h2><ul><li>只有三張 Overcooked 地圖。隊友意圖看不見的遊戲,認人可能值很多分。</li><li>「認人值幾分」是和我們自己訓練的專家比,不是理論上限。</li><li>會適應的 agent 和合併版都用到了評估隊友的資訊,只用來驗證檢驗,不能和公開方法比名次。</li><li>沒有新的真人實驗。</li></ul></div><div><h2>想和助教討論</h2><ol><li>「記憶移植 + 認人值幾分」當主要貢獻夠清楚嗎?要不要再加一個環境證明通用?</li><li>「專家 − 一個沒有記憶的 policy」當作 benchmark 的適應空間,這個定義合理嗎?</li><li>期末簡報只有 5 分鐘,S2、S3 的隊友池只當動機,還是要多講?</li></ol></div></div></section>
<section><div class="in"><h2>每張圖的數字</h2>{table(["地圖", "看到的隊友", "這一局的記憶", "這位隊友的記憶", "合併版", "對的專家", "認人值幾分", "會適應的 agent 拿到錯的記憶"], [[MN[l], ci(tp("see_partner", l), 0), ci(tp("game_memory", l), 0), ci(tp("partner_memory", l)), n(M("best_single", l)[0]), n(M("specialist", l)[0]), ci(M("headroom", l)), "少 " + n(M("built_memory", l)[0])] for l in MAPS + ["mean"]])}</div></section>
<footer><div class="in">Group 15,2026-12-22。中括號是 95% bootstrap 信賴區間,對 checkpoint 和隊友重抽樣。完整報告、程式和事先寫下的假設在 GitHub repo 的 claude branch。</div></footer>
</body></html>"""
    k = iter(range(99)); html = re.sub(r'<section( class="alt")?>', lambda m: '<section class="alt">' if next(k) % 2 else "<section>", html)       # alternate the backgrounds
    open(os.path.join(OUT, "index.html"), "w").write(html); print(len(html), "characters")


if __name__ == "__main__": main()
