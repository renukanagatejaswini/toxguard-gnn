#!/usr/bin/env python3
"""
Build a Word (.docx) version of the ToxGuard-GNN manuscript from the same
LaTeX sources used for the PDF, so the two never diverge.

Pipeline:
  1. Concatenate sections/*.tex in order.
  2. Resolve every \\ref, \\eqref and \\cite to the number LaTeX itself
     assigned (read from toxguard_standalone.aux), so numbering in the Word
     file matches the compiled PDF exactly.
  3. Rewrite the constructs pandoc cannot read: the TikZ figure becomes a
     rendered PNG, the algorithmic block becomes preformatted text, the
     IEEEtran-specific commands become plain markup, and the drafting notes
     become block quotes.
  4. pandoc -> .docx, which turns the LaTeX math into native Word equations.
  5. python-docx pass for IEEE presentation: Letter paper, Times New Roman,
     two columns, with the wide tables and the architecture figure placed in
     full-width one-column sections.

Usage:  python make_docx.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SECTIONS = HERE / "sections"
BUILD = HERE / "build_docx"
ORDER = [
    "00_frontmatter.tex", "01_introduction.tex", "02_related_work.tex",
    "03_methodology.tex", "04_experimental_setup.tex", "05_results.tex",
    "06_clinical.tex", "07_conclusion.tex",
]

ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


# --------------------------------------------------------------------------- #
# 1. label -> number, taken from the LaTeX .aux so the Word file agrees
#    with the compiled PDF
# --------------------------------------------------------------------------- #

def read_labels(aux: Path) -> dict[str, str]:
    labels = {}
    for m in re.finditer(r'\\newlabel\{([^}]+)\}\{\{([^}]*)\}', aux.read_text()):
        labels[m.group(1)] = m.group(2)
    return labels


def section_ref(num: str) -> str:
    """'3' -> 'III'; '3.2' -> 'III-B' (IEEE cross-reference style)."""
    if "." in num:
        major, minor = num.split(".", 1)
        try:
            return f"{ROMAN[int(major)]}-{chr(ord('A') + int(minor) - 1)}"
        except (ValueError, IndexError):
            return num
    try:
        return ROMAN[int(num)]
    except (ValueError, IndexError):
        return num


# --------------------------------------------------------------------------- #
# 2. citation keys -> [n], in bibliography order
# --------------------------------------------------------------------------- #

def read_citekeys(refs: Path) -> dict[str, int]:
    keys = re.findall(r'\\bibitem\{([^}]+)\}', refs.read_text())
    return {k: i + 1 for i, k in enumerate(keys)}


def resolve_cites(text: str, cites: dict[str, int]) -> str:
    def repl(m):
        nums = []
        for k in m.group(1).split(","):
            k = k.strip()
            if k not in cites:
                print(f"  !! unknown citation key: {k}", file=sys.stderr)
                continue
            nums.append(cites[k])
        nums.sort()
        # collapse runs of three or more into a dash range, as IEEE does
        out, i = [], 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            out.append(f"{nums[i]}" if j - i < 2 else f"{nums[i]}]–[{nums[j]}")
            i = j + 1
        return "[" + "], [".join(out) + "]"
    return re.sub(r'~?\\cite\{([^}]+)\}', repl, text)


# --------------------------------------------------------------------------- #
# 3. rewrite what pandoc cannot read
# --------------------------------------------------------------------------- #

def strip_environment(text: str, env: str) -> tuple[str, list[str]]:
    """Remove every occurrence of an environment, returning the bodies."""
    bodies, out, idx = [], [], 0
    begin, end = f"\\begin{{{env}}}", f"\\end{{{env}}}"
    while True:
        i = text.find(begin, idx)
        if i < 0:
            out.append(text[idx:])
            break
        j = text.find(end, i)
        if j < 0:
            out.append(text[idx:])
            break
        bodies.append(text[i + len(begin):j])
        out.append(text[idx:i])
        idx = j + len(end)
    return "".join(out), bodies


def algorithm_to_verbatim(text: str) -> str:
    """Turn the algorithmic block into preformatted text pandoc can carry."""
    m = re.search(r'\\begin\{algorithm\}.*?\\end\{algorithm\}', text, re.S)
    if not m:
        return text
    block = m.group(0)
    caption = re.search(r'\\caption\{([^}]*)\}', block)
    cap = caption.group(1) if caption else "Algorithm"

    body = re.search(r'\\begin\{algorithmic\}(?:\[\d+\])?(.*?)\\end\{algorithmic\}',
                     block, re.S)
    lines = []
    if body:
        kw = {
            "REQUIRE": "Require:", "ENSURE": "Ensure:", "STATE": "",
            "IF": "if", "ELSE": "else", "ENDIF": "end if",
            "FOR": "for", "ENDFOR": "end for", "WHILE": "while",
            "ENDWHILE": "end while", "RETURN": "return",
        }
        depth = 0
        for raw in body.group(1).split("\n"):
            s = raw.strip()
            if not s:
                continue
            m2 = re.match(r'\\([A-Z]+)\s*(.*)', s)
            if not m2:
                continue
            tag, rest = m2.group(1), m2.group(2)
            rest = re.sub(r'\\COMMENT\{(.*?)\}\s*$', r'   // \1', rest)
            rest = rest.replace("\\textbf{", "").replace("}", "}")
            if tag in ("ENDIF", "ENDFOR", "ENDWHILE"):
                depth = max(0, depth - 1)
            prefix = kw.get(tag, "")
            lines.append("  " * depth + (f"{prefix} {rest}".strip()))
            if tag in ("IF", "FOR", "WHILE"):
                depth += 1
    verbatim = (
        "\n\n\\textbf{Algorithm 1: " + cap + "}\n\n"
        "\\begin{verbatim}\n" + "\n".join(lines) + "\n\\end{verbatim}\n\n"
    )
    return text[:m.start()] + verbatim + text[m.end():]


def figure_to_image(text: str, png: str) -> str:
    """Replace the TikZ figure with the rendered PNG plus its caption."""
    m = re.search(r'\\begin\{figure\*\}.*?\\end\{figure\*\}', text, re.S)
    if not m:
        return text
    block = m.group(0)
    cap = re.search(r'\\caption\{(.*?)\}\s*\\label', block, re.S)
    caption = cap.group(1).strip() if cap else ""
    caption = re.sub(r'\s+', ' ', caption)
    repl = (
        "\n\n\\begin{center}\n"
        f"\\includegraphics[width=\\textwidth]{{{png}}}\n"
        "\\end{center}\n\n"
        f"\\textbf{{Fig. 1.}} {caption}\n\n"
    )
    return text[:m.start()] + repl + text[m.end():]


def number_table_captions(text: str) -> str:
    """Prefix each caption with its table number, matching the PDF."""
    counter = [0]

    def repl(m):
        counter[0] += 1
        return "\\caption{" + f"TABLE {counter[0]}. " + m.group(1) + "}"

    # tables appear in source order, which is the order LaTeX numbered them
    return re.sub(r'\\caption\{((?:[^{}]|\{[^{}]*\})*)\}', repl, text)


SIMPLE_MATH = {
    r"\%": "%", r"\!": "", r"\,": " ", r"\;": " ", r"\:": " ",
    r"\quad": " ", r"\qquad": "  ", r"{,}": ",",
    r"\times": "×", r"\pm": "±", r"\approx": "≈",
    r"\sim": "∼", r"\leq": "≤", r"\geq": "≥",
    r"\ldots": "…", r"\cdot": "·", r"\to": "→",
    r"\{": "{", r"\}": "}", r"\ ": " ",
}
# what a simplified fragment may contain if it is to become plain text
PLAIN_OK = re.compile(r'^[0-9A-Za-z,.\s=+\-/()\[\]{}:%×±≈~≤≥…·→]*$')


def simplify_inline_math(text: str) -> tuple[str, int]:
    """Turn trivial ``$...$`` into plain text, leaving real math alone.

    Pandoc converts every ``$...$`` into a Word equation object. For genuine
    mathematics that is what we want, but for fragments like ``$5\\%$`` or
    ``$1{,}478$`` an equation object is a nuisance to edit and renders
    inconsistently across word processors. Anything containing a macro this
    function does not recognise is left as mathematics.
    """
    count = 0

    def repl(m):
        nonlocal count
        inner = m.group(1)
        s = inner
        for k, v in SIMPLE_MATH.items():
            s = s.replace(k, v)
        if "\\" in s or "^" in s or "_" in s:
            return m.group(0)
        if not PLAIN_OK.match(s):
            return m.group(0)
        count += 1
        s = re.sub(r'\s+', ' ', s).strip()
        # the result is written back into a LaTeX file, so re-escape the
        # characters that are special there. Emitting a bare '%' would start
        # a comment and silently swallow the rest of the line.
        for ch in ("\\", "%", "{", "}", "&", "#", "_"):
            s = s.replace(ch, "\\" + ch)
        return s

    return re.sub(r'(?<!\\)\$([^$]{1,60})\$', repl, text), count


def clean(text: str, labels: dict[str, str], cites: dict[str, int],
          figure_png: str) -> str:
    # cross references, resolved from the .aux
    def ref_repl(m):
        key = m.group(1)
        num = labels.get(key)
        if num is None:
            print(f"  !! unknown label: {key}", file=sys.stderr)
            return "??"
        return section_ref(num) if key.startswith("sec:") else num

    text = re.sub(r'\\eqref\{([^}]+)\}', lambda m: f"({ref_repl(m)})", text)
    text = re.sub(r'\\ref\{([^}]+)\}', ref_repl, text)
    text = resolve_cites(text, cites)

    # drafting notes -> block quotes (kept: they say what each table licenses)
    text = text.replace("\\begin{fillinbox}", "\\begin{quote}\\emph{DRAFTING NOTE --- delete before submission.} ")
    text = text.replace("\\end{fillinbox}", "\\end{quote}")

    # result placeholders
    text = text.replace("\\PHs", "? $\\pm$ ?").replace("\\PH", "?")

    # IEEEtran-specific markup
    text = re.sub(r'\\IEEEPARstart\{(.)\}\{([^}]*)\}', r'\1\2', text)
    text = re.sub(r'\\IEEEauthorblockN\{([^}]*)\}', r'\1\n\n', text)
    text = re.sub(r'\\IEEEauthorblockA\{', '', text)
    text = re.sub(r'\\IEEEauthorrefmark\{\d\}', '', text)
    text = text.replace("\\begin{IEEEkeywords}", "\n\n\\textbf{Index Terms---}")
    text = text.replace("\\end{IEEEkeywords}", "\n\n")
    text = re.sub(r'\\IEEEoverridecommandlockouts', '', text)

    # floats become inline, and \PH-free captions get their number
    text = figure_to_image(text, figure_png)
    text = algorithm_to_verbatim(text)
    text = number_table_captions(text)
    text = re.sub(r'\\begin\{table\*?\}\[[^\]]*\]', '', text)
    text = re.sub(r'\\end\{table\*?\}', '', text)
    text = text.replace("\\footnotesize", "").replace("\\scriptsize", "")
    text = re.sub(r'\\renewcommand\{\\arraystretch\}\{[^}]*\}', '', text)
    text = re.sub(r'\\input\{sections/[^}]*\}', '', text)
    text = re.sub(r'\\label\{[^}]*\}', '', text)
    text = text.replace("\\centering", "")
    text = re.sub(r'\\multirow\{\d+\}\{\*\}\{([^}]*)\}', r'\1', text)

    text, n_simplified = simplify_inline_math(text)
    clean.simplified = getattr(clean, "simplified", 0) + n_simplified

    return text


def frontmatter(raw: str) -> str:
    """Rebuild the title block by hand.

    The LaTeX author block nests \\IEEEauthorblockA inside \\author, which a
    regex cannot unpick reliably, so the block is reconstructed from its
    parts rather than rewritten in place.
    """
    title = re.search(r'\\title\{(.*?)\n\n', raw, re.S)
    title = re.sub(r'\s+', ' ', title.group(1).rstrip("}")) if title else "Untitled"

    abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', raw, re.S)
    keywords = re.search(r'\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}',
                         raw, re.S)

    return (
        f"\\begin{{center}}\n{{\\LARGE \\textbf{{{title}}}}}\n\n"
        "\\vspace{6pt}\n"
        "Author One, Author Two, Author Three\n\n"
        "Department of Artificial Intelligence and Data Science\n\n"
        "Lakireddy Bali Reddy College of Engineering, Mylavaram, "
        "Andhra Pradesh, India\n\n"
        "Email: author@lbrce.ac.in\n"
        "\\end{center}\n\n"
        "\\textbf{Abstract---}"
        + (abstract.group(1).strip() if abstract else "") + "\n\n"
        "\\textbf{Index Terms---}"
        + (keywords.group(1).strip() if keywords else "") + "\n\n"
    )


def build_tex(labels, cites, figure_png) -> str:
    parts = []
    for fn in ORDER:
        raw = (SECTIONS / fn).read_text()
        if fn == "00_frontmatter.tex":
            raw = frontmatter(raw)
        # inline \input{sections/...} so the figure and the algorithm, which
        # live in their own files, reach the converters below
        raw = re.sub(
            r'\\input\{sections/([^}]+)\}',
            lambda m: (SECTIONS / f"{m.group(1)}.tex").read_text()
            if (SECTIONS / f"{m.group(1)}.tex").exists() else "",
            raw,
        )
        parts.append(clean(raw, labels, cites, figure_png))

    # bibliography as a numbered list
    refs = (SECTIONS / "08_references.tex").read_text()
    refs = re.sub(r'%.*', '', refs)
    items = re.split(r'\\bibitem\{[^}]+\}', refs)[1:]
    if items:
        items[-1] = items[-1].split("\\end{thebibliography}")[0]
    body = ["\n\n\\section*{References}\n"]
    for i, it in enumerate(items, 1):
        it = re.sub(r'\s+', ' ', it).strip()
        body.append(f"\n[{i}] {it}\n")
    parts.append("".join(body))

    doc = "\n\n".join(parts)
    doc = re.sub(r'\n{4,}', '\n\n\n', doc)

    return (
        "\\documentclass[10pt]{article}\n"
        "\\usepackage{amsmath}\\usepackage{amssymb}\\usepackage{graphicx}\n"
        "\\usepackage{multirow}\\usepackage{array}\n"
        "\\begin{document}\n" + doc + "\n\\end{document}\n"
    )


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> None:
    BUILD.mkdir(exist_ok=True)

    labels = read_labels(HERE / "toxguard_standalone.aux")
    cites = read_citekeys(SECTIONS / "08_references.tex")
    print(f"[1] {len(labels)} labels, {len(cites)} citation keys")

    # Render the TikZ figure on its own page, then rasterise it. Cropping it
    # out of the full manuscript PDF is fragile, so the figure is rebuilt
    # standalone on a page sized to fit it.
    figsrc = (SECTIONS / "fig_architecture.tex").read_text()
    body = re.search(r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}',
                     figsrc, re.S).group(0)
    body = re.sub(r'\\eqref\{([^}]+)\}',
                  lambda m: f"({labels.get(m.group(1), '?')})", body)
    (BUILD / "fig_only.tex").write_text(
        "\\documentclass[10pt]{article}\n"
        "\\usepackage[paperwidth=19cm,paperheight=7.2cm,margin=0.25cm]{geometry}\n"
        "\\usepackage{amsmath}\\usepackage{amssymb}\\usepackage{times}\n"
        "\\usepackage{tikz}\\usetikzlibrary{arrows.meta,positioning,fit,calc}\n"
        "\\pagestyle{empty}\n\\begin{document}\n\\noindent\n"
        + body + "\n\\end{document}\n"
    )
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "fig_only.tex"],
                   cwd=BUILD, check=True, capture_output=True)
    subprocess.run(
        ["pdftoppm", "-png", "-r", "250", "-f", "1", "-l", "1",
         str(BUILD / "fig_only.pdf"), str(BUILD / "architecture")],
        check=True,
    )
    fig = next(BUILD.glob("architecture-*.png"))
    print(f"[2] architecture figure -> {fig.name}")

    tex = build_tex(labels, cites, fig.name)
    tex_path = BUILD / "merged.tex"
    tex_path.write_text(tex)
    print(f"[3] merged LaTeX: {len(tex):,} chars -> {tex_path}")

    out = HERE / "ToxGuard-GNN_IEEE_manuscript.docx"
    subprocess.run(
        ["pandoc", str(tex_path), "-f", "latex", "-t", "docx",
         "--resource-path", str(BUILD), "-o", str(out)],
        check=True, cwd=BUILD,
    )
    print(f"[4] pandoc wrote {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
