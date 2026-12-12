"""Build the Word version of the report from the same LaTeX sources (run after `tectonic --keep-intermediates main.tex`).

Steps: flatten main.tex, resolve section/figure/table/citation numbers from LaTeX's own main.aux (so Word and PDF
numbering match), convert with pandoc, then apply IEEE conference styling with python-docx (Times New Roman 10 pt,
US Letter, two columns, full-width sections for wide figures/tables, single column for the appendices).

Usage (from report/):  python build_docx.py   ->  DSAI310_Final_Report.docx
"""
from __future__ import annotations

import copy
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
FIGDIR = (HERE / ".." / "figures" / "final").resolve()
OUT = HERE / "DSAI310_Final_Report.docx"
TEXT_W, COL_W = 7.25, 3.5          # inches: full text width and one IEEE column


# ------------------------------------------------------------------ 1. flatten and resolve numbers
def read_aux():
    aux = (HERE / "main.aux").read_text()
    labels = {k: re.sub(r"\\mbox\s*\{(.*?)\}", r"\1", v).strip()
              for k, v in re.findall(r"\\newlabel\{([^}]+)\}\{\{((?:[^{}]|\{[^{}]*\})*)\}", aux)}
    cites = dict(re.findall(r"\\bibcite\{([^}]+)\}\{([^}]+)\}", aux))
    return labels, cites


def inline_inputs(text):
    def rep(m):
        name = m.group(1)
        p = HERE / (name if name.endswith(".tex") else name + ".tex")
        return inline_inputs(p.read_text())
    text = re.sub(r"\\resizebox\{\\columnwidth\}\{!\}\{\\input\{([^}]+)\}\}", r"\\input{\1}", text)
    return re.sub(r"\\input\{([^}]+)\}", rep, text)


def brace_arg(s, i):
    """Return (content, end_index) of the {...} group starting at s[i] == '{'."""
    assert s[i] == "{", s[i:i + 30]
    depth = 0
    for j in range(i, len(s)):
        depth += s[j] == "{"
        depth -= s[j] == "}"
        if depth == 0:
            return s[i + 1:j], j + 1
    raise ValueError("unbalanced braces")


MATH_MAP = [(r"\\mathit\{([^{}]*)\}", r"\1"), (r"\\text\{([^{}]*)\}", r"\1"), (r"\\textless\{\}", "<"),
            (r"\\le\b", "≤"), (r"\\ge\b", "≥"), (r"\\rightarrow\b", "→"), (r"\\approx\b", "≈"), (r"\\pm\b", "±"),
            (r"\\times\b", "×"), (r"\\mu\b", "µ"), (r"\\in\b", " ∈ "), (r"\\log\b", "log"), (r"\\\{", "@LB@"),
            (r"\\\}", "@RB@"), (r"\\,", " "), (r"\^\{-6\}", "⁻⁶"), (r"\\%", "%")]


def tex_to_text(t):
    """Expand \\Num... macros, then rewrite simple inline math as Unicode so Word needs no equation objects."""
    nums = dict(re.findall(r"\\newcommand\{\\(Num\w+)\}\{(.*)\}\n", (HERE / "numbers.tex").read_text()))
    for _ in range(2):
        t = re.sub(r"\\(Num[A-Za-z]+)(\{\})?", lambda m: nums.get(m.group(1), m.group(0)), t)
    def conv(m):
        x = m.group(1)
        for pat, rep in MATH_MAP:
            x = re.sub(pat, rep, x)
        if "\\" in x or "^" in x or "_" in x:
            return m.group(0)                       # leave anything more complex to pandoc
        x = " ".join(x.split())
        x = re.sub(r"\s*([=<>≤≥])\s*", r" \1 ", x).strip()
        if re.fullmatch(r"[A-Za-z]", x):
            return "\\textit{" + x + "}"
        if re.fullmatch(r"[a-z]+ = .*", x):          # variable = value, e.g. sttl = 254
            v, rest = x.split(" = ", 1)
            return "\\textit{" + v + "} = " + rest
        return x.replace("%", "\\%").replace("@LB@", "\\{").replace("@RB@", "\\}")
    return re.sub(r"(?<![\\$])\$([^$]+?)\$", conv, t)


class StyleLookup:
    """Style access by display name that works whether pandoc writes "Heading 1" or "heading 1"."""
    def __init__(self, styles):
        self.styles = styles

    def __iter__(self):
        return iter(self.styles)

    def __getitem__(self, name):
        for s in self.styles:
            if s.name and s.name.lower() == name.lower():
                return s
        return self.styles[name]


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]


def flatten():
    labels, cites = read_aux()
    src = (HERE / "main.tex").read_text()
    pre, body = src.split("\\begin{document}", 1)
    body = body.split("\\end{document}")[0]
    macros = inline_inputs("\\input{numbers.tex}")
    for name in ["RepoURL"]:
        k = pre.index("\\newcommand{\\%s}" % name) + len("\\newcommand{\\%s}" % name)
        val, _ = brace_arg(pre, k)
        macros += "\\newcommand{\\%s}{%s}\n" % (name, val)
    k = pre.index("\\newcommand{\\ResearchQuestion}") + len("\\newcommand{\\ResearchQuestion}")
    rq, _ = brace_arg(pre, k)
    rq = " ".join(rq.split())
    body = body.split("\\input{cover.tex}", 1)[1]                 # cover/contents are rebuilt natively in Word
    body = inline_inputs(body)
    body = re.sub(r"(?m)^\s*%.*$", "", body)                       # comment lines
    title, _ = brace_arg(body, body.index("\\title{") + 6)
    title = title.replace("\\\\", " ")
    authors = re.findall(r"\\IEEEauthorblockN\{(.*?)\}", body, re.S)
    affil = re.findall(r"\\IEEEauthorblockA\{(.*?)\}\s*\}", body, re.S)
    affil_lines = [a.strip() for a in affil[0].split("\\\\")] if affil else []
    head = [f"@@TITLE@@{title}", *[f"@@CENTER@@{a}" for a in authors], *[f"@@CENTER@@{a}" for a in affil_lines],
            f"@@RQ@@\\textsc{{Research question.}} {rq}"]
    body = body[body.index("\\maketitle") + len("\\maketitle"):]
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S).group(1).strip()
    keywords = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", body, re.S).group(1).strip()
    body = re.sub(r"\\begin\{abstract\}.*?\\end\{IEEEkeywords\}", "", body, flags=re.S)
    head += [f"@@ABSTRACT@@\\textbf{{\\textit{{Abstract}}---{abstract}}}",
             f"@@ABSTRACT@@\\textbf{{\\textit{{Index Terms}}---{keywords}}}"]

    # placeholders, cites, refs
    body = re.sub(r"\\Who\[([^\]]*)\]", r"[\1]", body).replace("\\Who", "[name(s)]")
    body = re.sub(r"\\cite\{([^}]+)\}",
                  lambda m: "{" + ", ".join(f"[{cites[k.strip()]}]" for k in m.group(1).split(",")) + "}", body)
    body = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels[m.group(1)], body)
    body = re.sub(r"\\label\{[^}]+\}", "", body)
    body = body.replace("\\newline", ", ")                     # "Name\newline ID" in the team table
    for cmd in ["\\balance", "\\clearpage", "\\centering", "\\footnotesize", "\\small", "\\hfill", "\\twocolumn"]:
        body = body.replace(cmd, " ")
    body = re.sub(r"\\(thispagestyle|pagestyle|pagenumbering)\{[^}]*\}", " ", body)
    body = re.sub(r"\\setcounter\{[^}]*\}\{[^}]*\}", " ", body)
    body = re.sub(r"\\renewcommand\{\\arraystretch\}\{[^}]*\}", " ", body)
    body = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]+\}", "", body)
    body = body.replace("\\onecolumn", "").replace("\\appendices", "\n\n@@ONECOL@@\n\n")

    images = []          # (filename, width inches) in document order
    lists = {"sec": [], "fig": [], "tab": []}     # entries for the Word contents / list of figures / list of tables
    out, i, sec, sub, appendix, fig, tab = [], 0, 0, 0, False, 0, 0
    tokens = re.compile(r"\\section\{|\\subsection\{|\\begin\{figure\*?\}(\[[^\]]*\])?|\\begin\{table\*?\}(\[[^\]]*\])?|"
                        r"\\begin\{thebibliography\}\{[^}]*\}|@@ONECOL@@")
    while True:
        m = tokens.search(body, i)
        if not m:
            out.append(body[i:]); break
        out.append(body[i:m.start()])
        t = m.group(0)
        if t == "@@ONECOL@@":
            appendix, sec = True, 0
            out.append("\n\n@@ONECOL@@\n\n"); i = m.end(); continue
        if t.startswith("\\section"):
            name, i = brace_arg(body, m.end() - 1)
            sec += 1; sub = 0
            num = f"Appendix {chr(64 + sec)}:" if appendix else f"{ROMAN[sec - 1]}."
            lists["sec"].append((1, num, name))
            out.append(f"\n\n\\section*{{{num} {name}}}\n\n"); continue
        if t.startswith("\\subsection"):
            name, i = brace_arg(body, m.end() - 1)
            sub += 1
            lists["sec"].append((2, f"{chr(64 + sub)}.", name))
            out.append(f"\n\n\\subsection*{{{chr(64 + sub)}. {name}}}\n\n"); continue
        if t.startswith("\\begin{thebibliography"):
            end = body.index("\\end{thebibliography}", m.end())
            items = re.split(r"\\bibitem\{([^}]+)\}", body[m.end():end])[1:]
            refs = [f"@@REF@@[{cites[items[k]]}] {' '.join(items[k + 1].split())}" for k in range(0, len(items), 2)]
            lists["sec"].append((1, "", "References"))
            out.append("\n\n\\section*{References}\n\n" + "\n\n".join(refs) + "\n\n")
            i = end + len("\\end{thebibliography}"); continue
        env = "figure" if t.startswith("\\begin{figure") else "table"
        star = "*" in t.split("}")[0]
        end_tag = f"\\end{{{env}{'*' if star else ''}}}"
        end = body.index(end_tag, m.end())
        block = body[m.end():end]
        i = end + len(end_tag)
        cap_i = block.index("\\caption") + 8
        short = None
        if block[cap_i] == "[":
            depth, j = 0, cap_i
            for j in range(cap_i, len(block)):
                depth += block[j] == "["
                depth -= block[j] == "]"
                if depth == 0:
                    break
            short, cap_i = block[cap_i + 1:j], j + 1
        caption, cap_end = brace_arg(block, cap_i)
        short = short or caption
        if env == "figure":
            fig += 1
            lists["fig"].append((str(fig), short, caption))
            imgs = re.findall(r"\\includegraphics\[width=([^\]]+)\]\{([^}]+)\}", block)
            parts = []
            for w, path in imgs:
                fn = Path(path).name.replace(".pdf", ".png")
                if appendix:
                    from PIL import Image
                    with Image.open(FIGDIR / fn) as im:
                        ratio = im.height / im.width
                    width = min(6.3, 3.1 / ratio)
                    images.append((fn, width))
                    parts.append(f"\\includegraphics{{{FIGDIR / fn}}}")
                    continue
                if "textwidth" in w:
                    frac = float(w.replace("\\textwidth", "") or 1)
                    width = frac * (TEXT_W - 0.9)          # leave room for gaps between side-by-side images
                    if star and not appendix and len(imgs) == 1:
                        width = 0.76 * TEXT_W                  # full-width body figures, as tall as in the PDF
                else:
                    frac = float(w.replace("\\columnwidth", "") or 1)
                    width = frac * COL_W
                images.append((fn, width))
                parts.append(f"\\includegraphics{{{FIGDIR / fn}}}")
            tag = "@@WIDEFIG@@" if (star or appendix) and not appendix else ""
            joiner = "\n\n" if appendix else " "
            if appendix and len(imgs) > 1:              # stacked in Word, so left/right become top/bottom
                caption = caption.replace("Left:", "Top:").replace("Right:", "Bottom:")
                lists["fig"][-1] = (str(fig), short, caption)
            out.append(f"\n\n{tag}{joiner.join(parts)}\n\n@@CAPTION@@{tag}Fig. {fig}. {caption}\n\n")
        else:
            tab += 1
            lists["tab"].append((ROMAN[tab - 1], short, caption))
            tabular = block[block.index("\\begin{tabular}"):block.index("\\end{tabular}") + len("\\end{tabular}")]
            wide = "@@WIDETAB@@" if (not appendix and "Contribution" not in tabular) else ""
            out.append(f"\n\n@@TCAPTION@@{wide}TABLE {ROMAN[tab - 1]}\n\n@@TCAPTION@@{wide}{caption}\n\n{tabular}\n\n")
    body = "".join(out)
    head = [tex_to_text(h) for h in head]
    body = tex_to_text(body)
    doc = "\\documentclass{article}\n" + macros + "\\begin{document}\n" + "\n\n".join(head) + "\n\n@@BODY@@\n\n" + body + "\\end{document}\n"
    return doc, images, lists, rq


# ------------------------------------------------------------------ 2. docx styling
def set_cols(sectPr, n, space_in=0.25):
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols"); sectPr.append(cols)
    cols.set(qn("w:num"), str(n)); cols.set(qn("w:space"), str(int(space_in * 1440)))


def page_setup(sectPr):
    for tag in ["w:pgSz", "w:pgMar"]:
        el = sectPr.find(qn(tag))
        if el is None:
            el = OxmlElement(tag); sectPr.insert(0, el)
    sz = sectPr.find(qn("w:pgSz")); sz.set(qn("w:w"), "12240"); sz.set(qn("w:h"), "15840")
    mar = sectPr.find(qn("w:pgMar"))
    for k, v in {"top": 1080, "bottom": 1440, "left": 900, "right": 900, "header": 720, "footer": 720, "gutter": 0}.items():
        mar.set(qn(f"w:{k}"), str(v))


def continuous_sectpr(base, ncols):
    s = copy.deepcopy(base)
    for t in s.findall(qn("w:type")):
        s.remove(t)
    typ = OxmlElement("w:type"); typ.set(qn("w:val"), "continuous"); s.insert(0, typ)
    set_cols(s, ncols)
    return s


def style_font(style, size, bold=None, italic=None, smallcaps=None, color=None):
    f = style.font
    f.name = "Times New Roman"; f.size = Pt(size)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts"); rpr.append(rfonts)
    for a in ["w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"]:
        rfonts.set(qn(a), "Times New Roman")
    for att in ["w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"]:
        if rfonts.get(qn(att)) is not None:
            del rfonts.attrib[qn(att)]
    if bold is not None: f.bold = bold
    if italic is not None: f.italic = italic
    if smallcaps is not None: f.small_caps = smallcaps
    f.color.rgb = RGBColor(0, 0, 0) if color is None else color


def strip_marker(p, marker):
    for r in p.runs:
        if marker in r.text:
            r.text = r.text.replace(marker, ""); return True
    return False


def table_borders(tbl):
    tblPr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side, val in [("top", "single"), ("bottom", "single"), ("left", "nil"), ("right", "nil"),
                      ("insideH", "nil"), ("insideV", "nil")]:
        e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), val); e.set(qn("w:sz"), "8"); e.set(qn("w:color"), "000000")
        b.append(e)
    tblPr.append(b)
    for c in tbl.rows[0].cells:
        tcPr = c._tc.get_or_add_tcPr()
        tb = OxmlElement("w:tcBorders"); e = OxmlElement("w:bottom")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "000000"); tb.append(e); tcPr.append(tb)


# ------------------------------------------------------------------ front matter (cover, contents, lists)
LOGO = (HERE / ".." / "poster" / "assets" / "aubh_logo_color.png").resolve()
BLUE, RED = RGBColor(0x16, 0x47, 0x8E), RGBColor(0xD0, 0x20, 0x30)


def plain(tex):
    """LaTeX snippet -> plain text for list entries (numbers resolved from numbers.tex)."""
    nums = dict(re.findall(r"\\newcommand\{\\(Num\w+)\}\{(.*?)\}\n", (HERE / "numbers.tex").read_text()))
    t = re.sub(r"\\(Num\w+)\{\}", lambda m: nums.get(m.group(1), ""), tex)
    t = re.sub(r"\\(Num\w+)", lambda m: nums.get(m.group(1), ""), t)
    t = t.replace("\\ ", " ").replace("~", " ").replace("$", "").replace("\\%", "%")
    t = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\[a-zA-Z]+", "", t).replace("{", "").replace("}", "")
    return " ".join(t.split())


def shade(p, fill="EEF2F8", color="16478E"):
    pPr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    for side in ["top", "left", "bottom", "right"]:
        e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "8")
        e.set(qn("w:space"), "4"); e.set(qn("w:color"), color); bdr.append(e)
    pPr.append(bdr)
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def tab_stops(p, right_in, indent_in=0.0, num_in=0.0):
    pPr = p._p.get_or_add_pPr()
    tabs = OxmlElement("w:tabs")
    if num_in:
        t = OxmlElement("w:tab"); t.set(qn("w:val"), "left"); t.set(qn("w:pos"), str(int((indent_in + num_in) * 1440)))
        tabs.append(t)
    t = OxmlElement("w:tab"); t.set(qn("w:val"), "right"); t.set(qn("w:leader"), "dot"); t.set(qn("w:pos"), str(int(right_in * 1440)))
    tabs.append(t)
    pPr.append(tabs)


def page_break(p):
    r = p.add_run(); br = OxmlElement("w:br"); br.set(qn("w:type"), "page"); r._r.append(br)


def front_matter(d, title, rq, lists, pages):
    """Build cover + contents + lists at the end of the document, then return the new elements (to be moved)."""
    body = d.element.body
    start = len(body) - (1 if body[-1].tag == qn("w:sectPr") else 0)
    def para(text="", size=11, bold=False, italic=False, color=None, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=0,
             smallcaps=False):
        p = d.add_paragraph()
        p.style = d.styles["Normal"]
        pf = p.paragraph_format
        pf.alignment = align; pf.space_before = Pt(before); pf.space_after = Pt(after); pf.first_line_indent = Inches(0)
        if text:
            r = p.add_run(text); r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic
            r.font.small_caps = smallcaps; r.font.name = "Times New Roman"
            if color is not None:
                r.font.color.rgb = color
        return p
    p = para(before=18, after=30); p.add_run().add_picture(str(LOGO), width=Inches(2.6))
    para("DSAI 310: Introduction to Data Science", 14, smallcaps=True, after=2)
    para("Final Project Report, Fall 2026", 14, after=40)
    main, sub = (title.split(":", 1) + [""])[:2]
    para(main.strip() + ":" if sub else main.strip(), 24, bold=True, color=BLUE, after=6)
    para(sub.strip(), 16, after=36)
    p = para(after=4, before=6); shade(p)
    r = p.add_run("Research question"); r.font.small_caps = True; r.font.color.rgb = RED; r.font.size = Pt(12)
    p = para(rq, 13, italic=True, after=36); shade(p)
    for name, sid in [("Team member", "Student ID"), ("Yousif Alansari", "F2400202"), ("Ahmed Hazeem", "F2400204"),
                      ("Sayed Ahmed", "F2400231")]:
        p = para(after=2)
        r = p.add_run(f"{name}\t{sid}"); r.font.size = Pt(13); r.font.bold = name == "Team member"
        pPr = p._p.get_or_add_pPr(); tabs = OxmlElement("w:tabs")
        t = OxmlElement("w:tab"); t.set(qn("w:val"), "left"); t.set(qn("w:pos"), str(int(4.0 * 1440))); tabs.append(t)
        pPr.append(tabs); p.paragraph_format.left_indent = Inches(2.2); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    para("Instructor: Dr. Maqbool Khan", 13, before=30, after=2)
    para("College of Engineering and Computing, American University of Bahrain", 13, after=2)
    para("December 2026", 13, after=24)
    p = para("Code, results and data instructions: https://github.com/yousifalansari/ZeroTrace_DSAI_Zero_Day_ML_Model", 10)
    page_break(p)

    right = TEXT_W - 0.05
    def heading(text):
        para(text, 12, smallcaps=True, before=10, after=6)
    def entry(num, text, page, level=1, bold=False, num_w=0.45):
        indent = 0.0 if level == 1 else 0.35
        p = para(align=WD_ALIGN_PARAGRAPH.LEFT, after=1, before=4 if (level == 1 and bold) else 0)
        p.paragraph_format.left_indent = Inches(indent)
        tab_stops(p, right, indent, num_w if num else 0)
        r = p.add_run((f"{num}\t" if num else "") + f"{text}\t{page}"); r.font.size = Pt(10); r.font.bold = bold
    heading("Contents")
    for i, (lvl, num, name) in enumerate(lists["sec"]):
        if num.startswith("Appendix"):
            num, name = "", f"{num} {name}"
        entry(num, plain(name), pages.get(("sec", i), ""), lvl, bold=lvl == 1, num_w=0.45 if lvl == 1 else 0.3)
    heading("List of Figures")
    for i, (num, cap, _) in enumerate(lists["fig"]):
        entry(num, plain(cap), pages.get(("fig", i), ""), num_w=0.35)
    heading("List of Tables")
    for i, (num, cap, _) in enumerate(lists["tab"]):
        entry(num, plain(cap), pages.get(("tab", i), ""), num_w=0.45)
    return list(body)[start:-1] if body[-1].tag == qn("w:sectPr") else list(body)[start:]


def pg_num(sectPr, fmt=None, start=None):
    e = sectPr.find(qn("w:pgNumType"))
    if e is None:
        e = OxmlElement("w:pgNumType")
        cols = sectPr.find(qn("w:cols"))
        (cols.addprevious(e) if cols is not None else sectPr.append(e))
    if fmt: e.set(qn("w:fmt"), fmt)
    if start is not None: e.set(qn("w:start"), str(start))


def footer_page_number(section, instr=" PAGE "):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0] if section.footer.paragraphs else section.footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for kind, text in [("begin", None), (None, instr), ("end", None)]:
        r = p.add_run(); r.font.size = Pt(9); r.font.name = "Times New Roman"
        if kind:
            fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r._r.append(fc)
        else:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = text; r._r.append(it)


def build(pages=None):
    tex, images, lists, rq = flatten()
    title = re.search(r"@@TITLE@@(.*)", tex).group(1)
    title = " ".join(title.replace("\\\\", " ").split())
    flat = HERE / "_flat_for_docx.tex"
    flat.write_text(tex)
    raw = HERE / "_raw.docx"
    subprocess.run(["pandoc", str(flat), "-f", "latex", "-o", str(raw)], check=True, cwd=HERE)
    d = Document(str(raw))
    st = StyleLookup(d.styles)
    for name in ["Normal", "Body Text", "First Paragraph", "Compact"]:
        if name in [s.name for s in st]:
            style_font(st[name], 10)
            pf = st[name].paragraph_format
            pf.space_after = Pt(0); pf.space_before = Pt(0); pf.line_spacing = 1.0
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            if name in ("Body Text", "First Paragraph"):
                pf.first_line_indent = Inches(0.14)
    style_font(st["Heading 1"], 10, bold=False, smallcaps=True)
    st["Heading 1"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    st["Heading 1"].paragraph_format.space_before = Pt(6); st["Heading 1"].paragraph_format.space_after = Pt(3)
    style_font(st["Heading 2"], 10, bold=False, italic=True)
    st["Heading 2"].paragraph_format.space_before = Pt(4); st["Heading 2"].paragraph_format.space_after = Pt(2)
    for p in d.paragraphs:                       # headings keep with next
        if p.style.name.startswith("Heading"):
            p.paragraph_format.keep_with_next = True

    # images: set the widths recorded during flattening (document order)
    shapes = list(d.inline_shapes)
    assert len(shapes) == len(images), (len(shapes), len(images))
    for shp, (_, w) in zip(shapes, images):
        ratio = shp.height / shp.width
        shp.width = Inches(w); shp.height = int(Inches(w) * ratio)

    # markers -> formatting and layout groups
    layout = {}                                   # paragraph element -> "1" / "2"
    mode = "head"
    for p in d.paragraphs:
        t = p.text
        if "@@BODY@@" in t:
            layout[p._p] = "1"; mode = "body"; p.text = ""; continue
        if "@@ONECOL@@" in t:
            mode = "app"; p.text = ""
        cur = "1" if mode in ("head", "app") else "2"
        for marker, fn in [("@@TITLE@@", "title"), ("@@CENTER@@", "center"), ("@@ABSTRACT@@", "abstract"),
                           ("@@CAPTION@@", "caption"), ("@@TCAPTION@@", "tcaption"), ("@@REF@@", "ref"), ("@@RQ@@", "rq"),
                           ("@@WIDEFIG@@", "wide"), ("@@WIDETAB@@", "wide")]:
            if marker in p.text:
                while strip_marker(p, marker):
                    pass
                pf = p.paragraph_format
                if fn == "title":
                    for r in p.runs: r.font.size = Pt(22); r.font.name = "Times New Roman"
                    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER; pf.space_after = Pt(8); pf.first_line_indent = Inches(0)
                elif fn == "center":
                    for r in p.runs: r.font.size = Pt(10)
                    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER; pf.first_line_indent = Inches(0)
                elif fn == "rq":
                    for r in p.runs: r.font.size = Pt(9)
                    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER; pf.first_line_indent = Inches(0)
                    pf.space_before = Pt(6); pf.space_after = Pt(10); shade(p)
                elif fn == "abstract":
                    for r in p.runs: r.font.size = Pt(9); r.font.bold = True
                    pf.first_line_indent = Inches(0.14); pf.space_after = Pt(4)
                    cur = "2"
                elif fn in ("caption", "tcaption"):
                    for r in p.runs: r.font.size = Pt(8)
                    pf.first_line_indent = Inches(0); pf.space_after = Pt(4 if fn == "caption" else 1)
                    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER if fn == "tcaption" else WD_ALIGN_PARAGRAPH.JUSTIFY
                    if fn == "tcaption":
                        pf.keep_with_next = True
                        for r in p.runs: r.font.small_caps = True
                elif fn == "ref":
                    for r in p.runs: r.font.size = Pt(8)
                    pf.first_line_indent = Inches(-0.25); pf.left_indent = Inches(0.25); pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
                elif fn == "wide":
                    cur = "1" if mode == "body" else cur
        if mode == "head" and "@@ABSTRACT@@" not in t:
            cur = "1"
        if p.inline_shapes if hasattr(p, "inline_shapes") else p._p.xpath(".//pic:pic"):
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.first_line_indent = Inches(0)
            p.paragraph_format.keep_with_next = True
        for r in p.runs:
            if "[name(s)]" in r.text or r.text.startswith("[Describe"):
                r.font.color.rgb = RGBColor(0xC0, 0, 0); r.font.italic = True
        layout[p._p] = cur

    # tables: small font, booktabs-like borders; wide tables follow a wide caption
    body = d.element.body
    for tbl in d.tables:
        table_borders(tbl); tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for row in tbl.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.first_line_indent = Inches(0); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    for r in p.runs: r.font.size = Pt(7); r.font.name = "Times New Roman"
        prev = tbl._tbl.getprevious()
        layout[tbl._tbl] = layout.get(prev, "2")
        # column widths proportional to the longest entry in each column
        ncol = len(tbl.columns)
        lens = [max(len(c.text) for c in col.cells) for col in tbl.columns]
        weights = [min(max(n, 4), 45) for n in lens]
        if tbl.rows[0].cells[0].text.strip() == "Dates":        # task log: keep date ranges on one line
            weights = [16, 40, 14, 14, 30]
        total = (6.9 if layout[tbl._tbl] == "1" else 3.45)
        tbl.autofit = False
        for j in range(ncol):
            w = Inches(total * weights[j] / sum(weights))
            tbl.columns[j].width = w
            for c in tbl.columns[j].cells:
                c.width = w

    # front matter (cover, contents, lists) moved to the start, in its own section
    front = front_matter(d, title, rq, lists, pages or {})
    for el in reversed(front):
        body.remove(el); body.insert(0, el); layout[el] = "F"

    # sections: continuous breaks wherever the column layout changes
    final = body.find(qn("w:sectPr"))
    page_setup(final)
    blocks = [el for el in body if el.tag in (qn("w:p"), qn("w:tbl"))]
    groups = []
    for el in blocks:
        lay = layout.get(el, "2")
        if groups and groups[-1][0] == lay:
            groups[-1][1].append(el)
        else:
            groups.append([lay, [el]])
    for gi, (lay, els) in enumerate(groups[:-1]):
        last = els[-1]
        if last.tag == qn("w:tbl"):
            np_ = OxmlElement("w:p"); last.addnext(np_); last = np_
        pPr = last.find(qn("w:pPr"))
        if pPr is None:
            pPr = OxmlElement("w:pPr"); last.insert(0, pPr)
        sp = continuous_sectpr(final, 1 if lay == "F" else int(lay))
        if lay == "F":
            pg_num(sp, fmt="lowerRoman", start=1)
        elif gi == 1:                                   # title block: new page, arabic numbering from 1
            sp.find(qn("w:type")).set(qn("w:val"), "nextPage")
            pg_num(sp, fmt="decimal", start=1)
        pPr.append(sp)
    set_cols(final, int(groups[-1][0]))
    typ = final.find(qn("w:type"))
    if typ is None:
        typ = OxmlElement("w:type"); final.insert(0, typ)
    typ.set(qn("w:val"), "nextPage")                # appendices start on a new page, as in the PDF
    footer_page_number(d.sections[0], " PAGE \\* roman ")
    footer_page_number(d.sections[1])
    order = ["headerReference", "footerReference", "footnotePr", "endnotePr", "type", "pgSz", "pgMar", "paperSrc",
             "pgBorders", "lnNumType", "pgNumType", "cols", "formProt", "vAlign", "noEndnote", "titlePg",
             "textDirection", "bidi", "rtlGutter", "docGrid", "printerSettings", "sectPrChange"]
    for sp in body.iter(qn("w:sectPr")):                  # schema order of sectPr children
        kids = sorted(list(sp), key=lambda e: order.index(e.tag.split("}")[1]) if e.tag.split("}")[1] in order else 99)
        for e in kids:
            sp.remove(e)
        for e in kids:
            sp.append(e)
    d.save(str(OUT))
    raw.unlink(); flat.unlink()
    return lists
    print("wrote", OUT, f"({len(images)} images, {len(d.tables)} tables, {len(groups)} layout groups)")


def find_pages(lists):
    """Render OUT with LibreOffice and locate every heading/caption, giving the page numbers for the lists."""
    import shutil, tempfile
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(tmp), str(OUT)], check=True,
                   capture_output=True)
    pdf = tmp / (OUT.stem + ".pdf")
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout).group(1))
    norm = lambda t: re.sub(r"[^a-z0-9]", "", t.lower().replace("\ufb01", "fi").replace("\ufb02", "fl"))
    texts = [norm(subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), str(pdf), "-"], capture_output=True,
                                 text=True).stdout) for i in range(1, n + 1)]
    title_key = norm("Detecting Previously Unseen Network Attacks")
    first = next(i for i, t in enumerate(texts) if i > 0 and title_key in t and "abstract" in t)
    pages, cursor = {}, first
    def locate(key, kind, i):
        nonlocal cursor
        for j in range(cursor, n):
            if key in texts[j]:
                pages[(kind, i)] = str(j - first + 1); cursor = j; return
    for i, (lvl, num, name) in enumerate(lists["sec"]):
        locate(norm(plain(name))[:40], "sec", i)
    for kind in ["fig", "tab"]:
        cursor = first
        for i, (num, _, cap) in enumerate(lists[kind]):
            prefix = f"fig{num}" if kind == "fig" else f"table{num}".lower()
            locate(norm(prefix) + norm(plain(cap))[:25], kind, i)
    shutil.copy(pdf, HERE / "_docx_render.pdf")
    shutil.rmtree(tmp)
    return pages, n - first


if __name__ == "__main__":
    lists = build()
    pages, after_front = find_pages(lists)
    build(pages)
    missing = [k for k in [("sec", i) for i in range(len(lists["sec"]))] + [("fig", i) for i in range(len(lists["fig"]))]
               + [("tab", i) for i in range(len(lists["tab"]))] if k not in pages]
    print("page numbers located:", len(pages), "missing:", missing)
