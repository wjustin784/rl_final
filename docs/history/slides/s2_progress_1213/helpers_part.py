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


