"""Small helpers on top of python-pptx: text, cards, native bar charts with confidence intervals."""
import copy
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_MARKER_STYLE, XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION, XL_TICK_MARK
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

INK, GREY, MID, LIGHT, WHITE, RED, REDL, TEAL, TEALL = "1F2933", "5F6B76", "A9B3BC", "F1F4F6", "FFFFFF", "C8402B", "F8E4E0", "1F7A74", "DDEFED"
FONT = "Arial"
rgb = RGBColor.from_string


class Deck:
    def __init__(self):
        self.p = Presentation(); self.p.slide_width, self.p.slide_height = Inches(13.333), Inches(7.5); self.n = 0
        self.layouts = {l.name: l for l in self.p.slide_layouts}
        # title-only layout: put the real title placeholder where every slide needs it
        t = self.layouts["Title Only"].placeholders[0]; t.left, t.top, t.width, t.height = Inches(.6), Inches(.42), Inches(12.1), Inches(1.15)

    def slide(self, title, notes="", dark=False, size=30, source=None, number=True):
        s = self.p.slides.add_slide(self.layouts["Title Only"]); self.n += 1
        for ph in list(s.placeholders):
            if ph.placeholder_format.idx != 0: ph._element.getparent().remove(ph._element)
        f = s.background.fill; f.solid(); f.fore_color.rgb = rgb(INK if dark else WHITE)
        tf = s.shapes.title.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.TOP; tf.margin_left = tf.margin_right = tf.margin_top = 0
        par = tf.paragraphs[0]; par.alignment = PP_ALIGN.LEFT; r = par.add_run(); r.text = title; self.font(r, size, True, WHITE if dark else INK)
        if notes: s.notes_slide.notes_text_frame.text = notes
        if source: self.text(s, source, .6, 6.98, 11.4, .3, 11, GREY)
        if number: self.text(s, str(self.n), 12.2, 6.98, .55, .3, 11, MID if dark else GREY, align="r")
        return s

    @staticmethod
    def font(r, size, bold=False, color=INK, italic=False):
        r.font.size, r.font.bold, r.font.italic, r.font.name = Pt(size), bold, italic, FONT; r.font.color.rgb = rgb(color); r._r.get_or_add_rPr().set("lang", "en-US")

    def text(self, s, t, x, y, w, h, size=18, color=INK, bold=False, align="l", anchor="t", gap=0, italic=False):
        """t: string, or list of paragraphs; a paragraph is a string or a list of (text, {bold,color,size}) runs"""
        b = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = b.text_frame; tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; self.fill(tf, t, size, color, bold, align, anchor, gap, italic); return b

    def fill(self, tf, t, size, color, bold=False, align="l", anchor="t", gap=0, italic=False):
        tf.vertical_anchor = dict(t=MSO_ANCHOR.TOP, m=MSO_ANCHOR.MIDDLE, b=MSO_ANCHOR.BOTTOM)[anchor]
        for i, par in enumerate(t if isinstance(t, list) else [t]):
            q = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); q.alignment = dict(l=PP_ALIGN.LEFT, c=PP_ALIGN.CENTER, r=PP_ALIGN.RIGHT)[align]
            if gap and i: q.space_before = Pt(gap)
            for run in ([(par, {})] if isinstance(par, str) else par):
                run = (run, {}) if isinstance(run, str) else run; r = q.add_run(); r.text = run[0]; o = dict(size=size, bold=bold, color=color, italic=italic); o.update(run[1]); self.font(r, **o)

    def box(self, s, x, y, w, h, fill=LIGHT, t=None, size=16, color=INK, bold=False, align="c", anchor="m", line=None, shape="round", pad=.12, gap=0):
        b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if shape == "round" else getattr(MSO_SHAPE, shape), Inches(x), Inches(y), Inches(w), Inches(h))
        if shape == "round": b.adjustments[0] = min(.5, .09 / min(w, h))
        st = b._element.find(qn("p:style")); (b._element.remove(st) if st is not None else None)
        if fill: b.fill.solid(); b.fill.fore_color.rgb = rgb(fill)
        else: b.fill.background()
        if line: b.line.color.rgb = rgb(line); b.line.width = Pt(1.75)
        else: b.line.fill.background()
        tf = b.text_frame; tf.word_wrap = True; tf.margin_left = tf.margin_right = Inches(pad); tf.margin_top = tf.margin_bottom = Inches(.05)
        if t is not None: self.fill(tf, t, size, color, bold, align, anchor, gap)
        return b

    def arrow(self, s, x1, y1, x2, y2, color=INK, width=2.5, dash=False):
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)); st = c._element.find(qn("p:style")); (c._element.remove(st) if st is not None else None); c.line.color.rgb = rgb(color); c.line.width = Pt(width)
        ln = c.line._get_or_add_ln()
        if dash: etree.SubElement(ln, qn("a:prstDash")).set("val", "dash")
        e = etree.SubElement(ln, qn("a:tailEnd")); e.set("type", "triangle"); e.set("w", "med"); e.set("len", "med"); return c

    def bars(self, s, cats, vals, x, y, w, h, colors, lo=None, hi=None, horizontal=False, size=16, fmt="0", vmax=None, vmin=0, gap=55, labels=True, name="points", alt=None, cat_labels=True):
        """one-series native bar chart; optional 95% CI as custom error bars; value labels are placed by us so they never sit on the whisker"""
        cd = CategoryChartData(); cd.categories = cats; cd.add_series(name, vals)
        g = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd); c = g.chart
        cs = c._chartSpace; sp = etree.SubElement(cs, qn("c:spPr")); etree.SubElement(sp, qn("a:noFill")); etree.SubElement(etree.SubElement(sp, qn("a:ln")), qn("a:noFill"))
        tx = cs.find(qn("c:txPr")); cs.remove(sp); (tx.addprevious(sp) if tx is not None else cs.find(qn("c:chart")).addnext(sp))
        pa = cs.find(qn("c:chart")).find(qn("c:plotArea")); ly = pa.find(qn("c:layout"))      # plot area = whole frame, so our own labels line up with the bars
        if ly is None: ly = etree.Element(qn("c:layout")); pa.insert(0, ly)
        if not cat_labels:
            ml = etree.SubElement(ly, qn("c:manualLayout"))
            for tag, val in (("layoutTarget", "inner"), ("xMode", "edge"), ("yMode", "edge"), ("x", "0"), ("y", "0"), ("w", "1"), ("h", "1")): etree.SubElement(ml, qn("c:" + tag)).set("val", val)
        c.has_legend = False; c.has_title = False; c.font.size = Pt(size); c.font.name = FONT; c.font.color.rgb = rgb(INK)
        v, k = c.value_axis, c.category_axis; v.visible = False; v.has_major_gridlines = False; v.minimum_scale = vmin
        if vmax: v.maximum_scale = vmax
        k.format.line.color.rgb = rgb(MID); k.major_tick_mark = XL_TICK_MARK.NONE; k.tick_labels.font.size = Pt(size); k.tick_label_position = XL_TICK_LABEL_POSITION.LOW if cat_labels else XL_TICK_LABEL_POSITION.NONE
        if horizontal: k.reverse_order = True
        pl = c.plots[0]; pl.gap_width = gap; se = pl.series[0]; se.invert_if_negative = False
        for i, col in enumerate(colors): f = se.points[i].format.fill; f.solid(); f.fore_color.rgb = rgb(col)
        if lo is not None:
            ns = "http://schemas.openxmlformats.org/drawingml/2006/chart"; e = etree.Element(f"{{{ns}}}errBars")
            def add(tag, val=None): q = etree.SubElement(e, f"{{{ns}}}{tag}"); (q.set("val", val) if val else None); return q
            add("errBarType", "both"); add("errValType", "cust"); add("noEndCap", "0")
            for tag, z in (("plus", [b - a for a, b in zip(vals, hi)]), ("minus", [a - b for a, b in zip(vals, lo)])):
                l = etree.SubElement(add(tag), f"{{{ns}}}numLit"); etree.SubElement(l, f"{{{ns}}}formatCode").text = "General"; etree.SubElement(l, f"{{{ns}}}ptCount").set("val", str(len(z)))
                for i, q in enumerate(z):
                    if lo[i] == hi[i]: continue                                              # nothing uncertain: no whisker
                    pt = etree.SubElement(l, f"{{{ns}}}pt"); pt.set("idx", str(i)); etree.SubElement(pt, f"{{{ns}}}v").text = f"{q:.4f}"
            sp = add("spPr"); ln = etree.SubElement(sp, qn("a:ln")); ln.set("w", "19050"); etree.SubElement(etree.SubElement(ln, qn("a:solidFill")), qn("a:srgbClr")).set("val", INK)
            ser = se._element; ser.insert(list(ser).index(ser.find(qn("c:cat"))), e)
        elif labels:
            pl.has_data_labels = True; d = pl.data_labels; d.number_format = fmt; d.number_format_is_linked = False; d.position = XL_LABEL_POSITION.OUTSIDE_END; d.font.size = Pt(size + 2); d.font.bold = True; d.font.color.rgb = rgb(INK)
        if alt: g._element.nvGraphicFramePr.cNvPr.set("descr", alt)
        return g

    def lines(self, s, cats, series, x, y, w, h, vmin=0, vmax=1, size=15, alt=None):
        """native line chart; series: list of (name, values, colour); names are written at the right end of the lines"""
        cd = CategoryChartData(); cd.categories = cats; [cd.add_series(n, v) for n, v, _ in series]
        g = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd); c = g.chart; cs = c._chartSpace; sp = etree.Element(qn("c:spPr")); etree.SubElement(sp, qn("a:noFill")); etree.SubElement(etree.SubElement(sp, qn("a:ln")), qn("a:noFill")); cs.find(qn("c:chart")).addnext(sp); c.has_legend = False; c.has_title = False; c.font.size = Pt(size); c.font.name = FONT; c.font.color.rgb = rgb(INK)
        va, ca = c.value_axis, c.category_axis; va.minimum_scale, va.maximum_scale = vmin, vmax; va.major_unit = (vmax - vmin) / 2; va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = rgb("E3E7EB"); va.format.line.fill.background(); va.tick_labels.number_format = "0.0"; va.tick_labels.number_format_is_linked = False; ca.format.line.color.rgb = rgb(MID); ca.major_tick_mark = XL_TICK_MARK.NONE; va.major_tick_mark = XL_TICK_MARK.NONE
        for se, (n, v, col) in zip(c.plots[0].series, series): se.smooth = False; se.format.line.color.rgb = rgb(col); se.format.line.width = Pt(3.5); m = se.marker; m.style = XL_MARKER_STYLE.CIRCLE; m.size = 10; m.format.fill.solid(); m.format.fill.fore_color.rgb = rgb(col); m.format.line.fill.background()
        if alt: g._element.nvGraphicFramePr.cNvPr.set("descr", alt)
        return g

    def scatter(self, s, pts, x, y, w, h, xr, yr, size=16, alt=None):
        """native scatter chart; pts: (label, x, y, colour, dx, dy); the labels are our own text boxes, dx/dy in inches from the dot"""
        cd = XyChartData(); [cd.add_series(n).add_data_point(a, b) for n, a, b, *_ in pts]
        g = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Inches(x), Inches(y), Inches(w), Inches(h), cd); c = g.chart; cs = c._chartSpace
        sp = etree.SubElement(cs, qn("c:spPr")); etree.SubElement(sp, qn("a:noFill")); etree.SubElement(etree.SubElement(sp, qn("a:ln")), qn("a:noFill")); tx = cs.find(qn("c:txPr")); cs.remove(sp); (tx.addprevious(sp) if tx is not None else cs.find(qn("c:chart")).addnext(sp))
        pa = cs.find(qn("c:chart")).find(qn("c:plotArea")); ly = pa.find(qn("c:layout"))
        if ly is None: ly = etree.Element(qn("c:layout")); pa.insert(0, ly)
        ml = etree.SubElement(ly, qn("c:manualLayout"))
        for tag, val in (("layoutTarget", "inner"), ("xMode", "edge"), ("yMode", "edge"), ("x", "0"), ("y", "0"), ("w", "1"), ("h", "1")): etree.SubElement(ml, qn("c:" + tag)).set("val", val)
        c.has_legend = False; c.has_title = False
        for ax, (lo, hi) in ((c.category_axis, xr), (c.value_axis, yr)):
            ax.minimum_scale, ax.maximum_scale = lo, hi; ax.has_major_gridlines = False; ax.tick_label_position = XL_TICK_LABEL_POSITION.NONE; ax.major_tick_mark = XL_TICK_MARK.NONE; ax.format.line.color.rgb = rgb(MID)
        for se, (n, a, b, col, dx, dy) in zip(c.plots[0].series, pts):
            m = se.marker; m.style = XL_MARKER_STYLE.CIRCLE; m.size = 16; m.format.fill.solid(); m.format.fill.fore_color.rgb = rgb(col); m.format.line.fill.background(); se.format.line.fill.background()
            px, py = x + w * (a - xr[0]) / (xr[1] - xr[0]), y + h * (1 - (b - yr[0]) / (yr[1] - yr[0])); self.text(s, n, px + dx, py + dy, 1.2, .3, size, INK if col == MID else col, col != MID)
        if alt: g._element.nvGraphicFramePr.cNvPr.set("descr", alt)
        return g

    def table(self, s, rows, x, y, widths, rh=.42, size=14, bold_col=0, hot=()):
        """native table; first row is the header; hot: {(row, col)} cells in red"""
        t = s.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(rh * len(rows))); g = t.table
        g.first_row = True; g.horz_banding = False; st = g._tbl.tblPr.find(qn("a:tableStyleId")); (setattr(st, "text", "{2D5ABB26-0587-4C30-8999-92F81FD0307C}") if st is not None else None)      # "no style, no grid"
        for j, w in enumerate(widths): g.columns[j].width = Inches(w)
        left = [j == 0 or any(len(str(r[j])) > 22 for r in rows[1:]) for j in range(len(widths))]        # one alignment per column, header included
        for i, row in enumerate(rows):
            g.rows[i].height = Inches(rh)
            for j, v in enumerate(row):
                c = g.cell(i, j); c.margin_left = c.margin_right = Inches(.08); c.margin_top = c.margin_bottom = Inches(.03); c.fill.solid(); c.fill.fore_color.rgb = rgb(LIGHT if i % 2 == 0 and i else WHITE)
                self.fill(c.text_frame, str(v), size, GREY if i == 0 else (RED if (i, j) in hot else INK), bold=i == 0 or j == bold_col or (i, j) in hot, align="l" if left[j] else "c", anchor="m"); c.text_frame.word_wrap = True; c.vertical_anchor = MSO_ANCHOR.MIDDLE
        return t

    def save(self, f): self.p.save(f)
