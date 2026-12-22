"""How well can FCP's training partners do with a partner that fits them? Self-play agents crossed with each other:
the diagonal is each agent with itself (a lower bound for its best response)."""
import sim, payoff
for l in sim.LAYOUTS:
    P = {f"sp{i}_final": f"{l}/fcp/s1/sp/sp{i}_final_actor.pt" for i in range(1, 16)}
    m = payoff.matrix(l, P, P, 4, "sp-cross", block=5)["m"].mean((2, 3)); d = m.diagonal().mean(); print(l, "with itself %.0f  with another self-play agent %.0f" % (d, (m.sum() - m.diagonal().sum()) / (15 * 14)))
