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
