#!/usr/bin/env python3
"""
Repair OOXML element ordering in a pandoc-generated .docx.

Pandoc emits the children of several OMML property elements (and of
w:settings) in an order the schema does not allow. Word is often tolerant of
this, but it is a real validation failure and can surface as a repair prompt,
so the children are reordered here to the sequence the schema requires.
Reordering is semantically neutral: these elements are unordered properties as
far as meaning goes, and only their declared sequence is at issue.

Usage:  python fix_ooxml.py file.docx
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from lxml import etree

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# canonical child order, per the OOXML / OMML schemas
ORDER = {
    f"{M}rPr":   [f"{M}{t}" for t in ("lit", "nor", "scr", "sty", "brk", "aln")],
    f"{M}dPr":   [f"{M}{t}" for t in ("begChr", "sepChr", "endChr", "grow",
                                      "shp", "ctrlPr")],
    f"{M}mcPr":  [f"{M}{t}" for t in ("count", "mcJc")],
    f"{M}mPr":   [f"{M}{t}" for t in ("baseJc", "plcHide", "rSpRule",
                                      "cGpRule", "rSp", "cGp", "mcs", "ctrlPr")],
    f"{M}naryPr": [f"{M}{t}" for t in ("chr", "limLoc", "grow", "subHide",
                                       "supHide", "ctrlPr")],
    f"{M}funcPr": [f"{M}ctrlPr"],
    f"{M}barPr": [f"{M}{t}" for t in ("pos", "ctrlPr")],
    f"{W}style": [f"{W}{t}" for t in (
        "name", "aliases", "basedOn", "next", "link", "autoRedefine", "hidden",
        "uiPriority", "semiHidden", "unhideWhenUsed", "qFormat", "locked",
        "personal", "personalCompose", "personalReply", "rsid", "pPr", "rPr",
        "tblPr", "trPr", "tcPr", "tblStylePr")],
    f"{W}pPr": [f"{W}{t}" for t in (
        "pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr",
        "widowControl", "numPr", "suppressLineNumbers", "pBdr", "shd", "tabs",
        "suppressAutoHyphens", "kinsoku", "wordWrap", "overflowPunct",
        "topLinePunct", "autoSpaceDE", "autoSpaceDN", "bidi", "adjustRightInd",
        "snapToGrid", "spacing", "ind", "contextualSpacing", "mirrorIndents",
        "suppressOverlap", "jc", "textDirection", "textAlignment",
        "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr",
        "pPrChange")],
    f"{W}tblPr": [f"{W}{t}" for t in (
        "tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize",
        "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd",
        "tblBorders", "shd", "tblLayout", "tblCellMar", "tblLook",
        "tblCaption", "tblDescription")],
    f"{W}tcPr": [f"{W}{t}" for t in (
        "cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge", "tcBorders", "shd",
        "noWrap", "tcMar", "textDirection", "tcFitText", "vAlign", "hideMark")],
    f"{W}tcBorders": [f"{W}{t}" for t in (
        "top", "start", "left", "bottom", "end", "right", "insideH", "insideV",
        "tl2br", "tr2bl")],
    f"{W}tblBorders": [f"{W}{t}" for t in (
        "top", "start", "left", "bottom", "end", "right", "insideH", "insideV")],
    f"{W}settings": [
        f"{W}{t}" for t in (
            "writeProtection", "view", "zoom", "removePersonalInformation",
            "removeDateAndTime", "doNotDisplayPageBoundaries",
            "displayBackgroundShape", "printPostScriptOverText",
            "printFractionalCharacterWidth", "printFormsData",
            "embedTrueTypeFonts", "embedSystemFonts", "saveSubsetFonts",
            "saveFormsData", "mirrorMargins", "alignBordersAndEdges",
            "bordersDoNotSurroundHeader", "bordersDoNotSurroundFooter",
            "gutterAtTop", "hideSpellingErrors", "hideGrammaticalErrors",
            "activeWritingStyle", "proofState", "formsDesign",
            "attachedTemplate", "linkStyles", "stylePaneFormatFilter",
            "stylePaneSortMethod", "documentType", "mailMerge",
            "revisionView", "trackChanges", "doNotTrackMoves",
            "doNotTrackFormatting", "documentProtection", "autoFormatOverride",
            "styleLockTheme", "styleLockQFSet", "defaultTabStop",
            "autoHyphenation", "consecutiveHyphenLimit", "hyphenationZone",
            "doNotHyphenateCaps", "showEnvelope", "summaryLength",
            "clickAndTypeStyle", "defaultTableStyle", "evenAndOddHeaders",
            "bookFoldRevPrinting", "bookFoldPrinting",
            "bookFoldPrintingSheets", "drawingGridHorizontalSpacing",
            "drawingGridVerticalSpacing", "displayHorizontalDrawingGridEvery",
            "displayVerticalDrawingGridEvery", "doNotUseMarginsForDrawingGridOrigin",
            "drawingGridHorizontalOrigin", "drawingGridVerticalOrigin",
            "doNotShadeFormData", "noPunctuationKerning", "characterSpacingControl",
            "printTwoOnOne", "strictFirstAndLastChars", "noLineBreaksAfter",
            "noLineBreaksBefore", "savePreviewPicture", "doNotValidateAgainstSchema",
            "saveInvalidXml", "ignoreMixedContent", "alwaysShowPlaceholderText",
            "doNotDemarcateInvalidXml", "saveXmlDataOnly", "useXSLTWhenSaving",
            "saveThroughXslt", "showXMLTags", "alwaysMergeEmptyNamespace",
            "updateFields", "hdrShapeDefaults", "footnotePr", "endnotePr",
            "compat", "docVars", "rsids",
        )] + [f"{M}mathPr"] + [f"{W}{t}" for t in (
            "attachedSchema",
            "themeFontLang", "clrSchemeMapping",
            "doNotIncludeSubdocsInStats", "doNotAutoCompressPictures",
            "forceUpgrade", "captions", "readModeInkLockDown", "smartTagType",
            "shapeDefaults", "doNotEmbedSmartTags", "decimalSymbol",
            "listSeparator",
        )
    ],
}


def reorder(root) -> int:
    fixed = 0
    for parent in root.iter():
        seq = ORDER.get(parent.tag)
        if not seq:
            continue
        children = list(parent)
        if len(children) < 2:
            continue
        rank = {tag: i for i, tag in enumerate(seq)}
        # unknown children keep their relative position at the end
        target = sorted(children, key=lambda c: rank.get(c.tag, len(seq)))
        if target != children:
            for c in children:
                parent.remove(c)
            for c in target:
                parent.append(c)
            fixed += 1
    return fixed


def fix_mutually_exclusive(root) -> int:
    """m:nor and m:sty cannot both appear in an m:rPr.

    The OMML schema offers a choice between m:nor (render as normal text) and
    the m:scr/m:sty pair, so a run carrying both is invalid however it is
    ordered. m:nor already means "not styled", which makes m:sty redundant,
    so the m:sty is the one to drop.
    """
    dropped = 0
    for rpr in root.iter(f"{M}rPr"):
        tags = {c.tag for c in rpr}
        if f"{M}nor" in tags and f"{M}sty" in tags:
            for c in list(rpr):
                if c.tag == f"{M}sty":
                    rpr.remove(c)
                    dropped += 1
    return dropped


def fix_nsids(root) -> int:
    """w:nsid values must be exactly 8 hex digits; pandoc emits short ones."""
    fixed = 0
    val = f"{W}val"
    for e in root.iter(f"{W}nsid"):
        v = e.get(val)
        if v is not None and len(v) != 8:
            e.set(val, v.rjust(8, "0")[:8])
            fixed += 1
    return fixed


ELEMENT_ONLY = {f"{W}rPr", f"{W}pPr", f"{W}tcPr", f"{W}tblPr", f"{W}style",
                f"{W}tcBorders", f"{W}tblBorders"}


def strip_stray_text(root) -> int:
    """Remove character data from containers declared element-only."""
    n = 0
    for e in root.iter():
        if e.tag not in ELEMENT_ONLY:
            continue
        if e.text and e.text.strip():
            e.text = None
            n += 1
        # stray characters can also sit in a child's tail, which is where a
        # malformed reference template leaves them
        for c in e:
            if c.tail and c.tail.strip():
                c.tail = None
                n += 1
    return n


def main() -> None:
    path = Path(sys.argv[1]).resolve()
    work = Path(tempfile.mkdtemp())
    subprocess.run(["unzip", "-q", str(path), "-d", str(work)], check=True)

    total = 0
    for name in ("word/document.xml", "word/settings.xml",
                 "word/numbering.xml", "word/styles.xml"):
        f = work / name
        if not f.exists():
            continue
        tree = etree.parse(str(f))
        root = tree.getroot()
        n = (reorder(root) + fix_mutually_exclusive(root) + fix_nsids(root)
             + strip_stray_text(root))
        total += n
        tree.write(str(f), xml_declaration=True, encoding="UTF-8",
                   standalone=True)
        print(f"  {name}: reordered {n} elements")

    out = path.with_suffix(".fixed.docx")
    if out.exists():
        out.unlink()
    subprocess.run(["zip", "-Xqr", str(out), "."], cwd=work, check=True)
    shutil.move(str(out), str(path))
    shutil.rmtree(work)
    print(f"repaired {total} elements -> {path}")


if __name__ == "__main__":
    main()
