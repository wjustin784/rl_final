"""Writes docs/claude/paper/numbers.tex: every result number of the paper as a LaTeX macro, read from results/tables."""
import os
from report import cz, SV, TR, SP, AD, ID, DI, PP, MG, t5, sp, ad, di, mg, n, pct, sim
c = lambda v, d=0: "[" + n(v[1], d) + ", " + n(v[2], d) + "]"
pos = PP.sort_values("headroom", ascending=False).headroom.clip(lower=0); k = len(PP) // 5
M = dict(PartnerMem=n(t5("partner_memory")[0], 1), PartnerMemCI=c(t5("partner_memory"), 1), SeePartner=n(t5("see_partner")[0]), SeePartnerCI=c(t5("see_partner")), HspLoss=n(cz('hsp', 'loss')[0]), HspLossErased=n(cz('hsp', 'loss_erased')[0]), HspCaused=n(cz('hsp', 'caused')[0]), HspCausedCI=c(cz('hsp', 'caused')), RestCaused=n(cz('other 4', 'caused')[0]), RestCausedCI=c(cz('other 4', 'caused')), EtLoss=n(cz('e3t', 'loss')[0]), HspMem=n(t5("partner_memory", g="hsp")[0]), HspMemCI=c(t5("partner_memory", g="hsp")), RestMem=n(t5("partner_memory", g="other 4")[0], 1), RestMemCI=c(t5("partner_memory", g="other 4"), 1), NCheck=str(int(SV.n.iloc[0])), CorrR=n(SV["mean"].iloc[0], 2), CorrCI="[" + n(SV.lo.iloc[0], 2) + ", " + n(SV.hi.iloc[0], 2) + "]", GameMem=n(t5("game_memory")[0]), GameMemCI=c(t5("game_memory")),
         Specialist=n(mg("specialist")[0]), Merged=n(mg("best_single")[0]), Ppo=n(mg("generalist")[0]), PpoHeadroom=n(mg("headroom_ppo")[0]), Wrong=n(mg("wrong")[0]), Headroom=n(mg("headroom")[0]), HeadroomCI=c(mg("headroom")), GenPct=f"{pct:.0f}", WrongLoss=f"{100 * (1 - mg('wrong')[0] / mg('specialist')[0]):.0f}", TopShare=f"{100 * pos[:k].sum() / pos.sum():.0f}",
         Built=n(ad("own")[0]), BuiltGen=n(ad("generalist")[0]), BuiltOracle=n(ad("oracle")[0]), BuiltMem=n(ad("partner_memory")[0]), BuiltMemCI=c(ad("partner_memory")), RecogPct=f"{100 * ID[ID.step == 25].correct.mean():.0f}", LearnedSentence="")
if DI is not None:
    a = di("w400", "partner_memory")
    M["LearnedSentence"] = f"The agent \\emph{{trained to adapt}} has the same network as the released agents and is never told who the partner is. The wrong memory costs it {n(a[0], 1)} points {c(a, 1)}, so the test also detects adaptation that was learned rather than built in."
f = os.path.join(sim.HERE, "..", "..", "docs", "claude", "paper", "numbers.tex")
open(f, "w").write("% written by experiments/claude/paper_numbers.py, do not edit\n" + "".join(f"\\newcommand{{\\{k}}}{{{v.replace('−', '$-$')}}}\n" for k, v in M.items())); print(open(f).read())
