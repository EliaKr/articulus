#!/usr/bin/env python3
"""Build the ranked symbol index used by docs/doxygen/articulus-search.js.

Doxygen's own search lists every member (every overload, parameter-less variable, file, ...)
in alphabetical order, so a query such as "aba" buries the documented `articulus::aba` under
hundreds of near-identical hits. This script reads the Doxygen XML output and writes one entry
per *qualified name*: overloads are collapsed, the link points at the overload with the richest
documentation, and the client ranks by name match, kind, namespace and documentation.

Usage: build_search_index.py <doxygen-xml-dir> <html-dir>
Writes <html-dir>/articulus_search_index.js.
"""
import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

# Member kinds worth finding; enum values and friends are noise.
MEMBER_KINDS = {"function", "typedef", "enum", "variable", "define"}
COMPOUND_KINDS = {"class", "struct", "namespace", "union", "page", "group", "concept"}


def text(node):
    return "" if node is None else re.sub(r"\s+", " ", "".join(node.itertext())).strip()


GREEK = {"partial": "∂", "tau": "τ", "omega": "ω", "alpha": "α", "beta": "β", "theta": "θ",
         "times": "×", "cdot": "·", "dot": "", "top": "ᵀ", "transpose": "ᵀ", "in": "∈",
         "le": "≤", "ge": "≥", "approx": "≈", "sum": "Σ", "mathbb": "", "mathbf": "",
         "mathrm": "", "operatorname": "", "left": "", "right": ""}


def plain(brief):
    """Show LaTeX in briefs as readable text (the dropdown does not run MathJax)."""
    def math(match):
        body = re.sub(r"\\([A-Za-z]+)", lambda m: GREEK.get(m.group(1), m.group(1)), match.group(1))
        return re.sub(r"[{}\\]", "", body).replace("^", "^")
    brief = re.sub(r"\\f\$(.*?)\\f\$|\$(.*?)\$", lambda m: math(re.match(r"(.*)", m.group(1) or m.group(2))), brief)
    return brief


def anchor_of(member_id, compound_id):
    # Member ids look like "<compound>_1a<hash>"; the page is "<compound>.html#a<hash>".
    prefix = compound_id + "_1"
    if member_id.startswith(prefix):
        return member_id[len(prefix):]
    return None


def main():
    xml_dir, html_dir = Path(sys.argv[1]), Path(sys.argv[2])
    entries = {}  # (kind, qualified name) -> entry

    def add(kind, qualified, brief, detail_len, url):
        # Explicit specializations (`aba< double >`) collapse into the primary name.
        if kind == "function" and "<" in qualified and "operator" not in qualified:
            qualified = qualified.split("<", 1)[0].rstrip()
        key = (kind, qualified)
        entry = entries.get(key)
        if entry is None:
            entries[key] = {"k": kind, "q": qualified, "b": brief, "u": url, "d": detail_len,
                            "n": 1}
            return
        entry["n"] += 1
        # Link the overload that carries the most documentation.
        if (detail_len, len(brief)) > (entry["d"], len(entry["b"])):
            entry.update(b=brief or entry["b"], u=url, d=detail_len)
        elif brief and not entry["b"]:
            entry["b"] = brief

    for path in sorted(xml_dir.glob("*.xml")):
        if path.name in ("index.xml", "Doxyfile.xml") or path.name.endswith("_8hpp.xml"):
            continue
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        for compound in root.findall("compounddef"):
            kind = compound.get("kind")
            cid = compound.get("id")
            if kind not in COMPOUND_KINDS:
                continue
            name = text(compound.find("compoundname"))
            if kind in ("page", "group") and text(compound.find("title")):
                name = text(compound.find("title"))  # readable title instead of md_<path> id
            if "::detail" in name or not name:
                continue
            brief = plain(text(compound.find("briefdescription")))
            detail = len(text(compound.find("detaileddescription")))
            # The main page (USE_MDFILE_AS_MAINPAGE) is written as index.html.
            add("page" if kind in ("page", "group") else kind, name, brief, detail,
                "index.html" if cid == "indexpage" else cid + ".html")
            for member in compound.iter("memberdef"):
                mkind = member.get("kind")
                if mkind not in MEMBER_KINDS or member.get("prot") not in (None, "public"):
                    continue
                qualified = text(member.find("qualifiedname")) or text(member.find("name"))
                if "::detail" in qualified or not qualified:
                    continue
                anchor = anchor_of(member.get("id"), cid)
                if anchor is None:
                    continue
                add(mkind, qualified, plain(text(member.find("briefdescription"))),
                    len(text(member.find("detaileddescription"))), f"{cid}.html#{anchor}")

    out = sorted(entries.values(), key=lambda e: e["q"])
    (html_dir / "articulus_search_index.js").write_text(
        "window.ARTICULUS_SEARCH_INDEX = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print(f"Wrote {len(out)} search entries to {html_dir / 'articulus_search_index.js'}")


if __name__ == "__main__":
    main()
