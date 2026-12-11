#!/usr/bin/env python3
"""Check that the LaTeX documents and the code agree on names.

    scripts/check_docs.py

Fails if the math document names code at all, if a `\\code{}` name or file path in the
implementation guide no longer exists in the tracked sources, or if an `@guide{doc,...}`
citation in the sources names a heading its document does not have.
"""

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = {"math": ROOT / "docs" / "math", "implementation": ROOT / "docs" / "implementation"}
SOURCES = ["include", "src", "python", "tests", "examples", "benchmarks", "scripts", "CMakeLists.txt"]

# Names the implementation guide uses for illustration; they are not meant to exist in the code.
ILLUSTRATIVE = {"X_C_from_P", "E_C_from_P", "r_P_from_C", "torso_link", "waist_yaw_fixed_link"}

CODE = re.compile(r"\\code\{((?:[^{}]|\{[^{}]*\})*)\}")
TEXTTT_CODE = re.compile(r"\\texttt\{[^}]*\\_[^}]*\}")
LSTLISTING = re.compile(r"\\begin\{lstlisting\}(?:\[([^\]]*)\])?")
HEADING = re.compile(r"\\(?:part|section|subsection)\*?\{((?:[^{}]|\{[^{}]*\})*)\}")
GUIDE = re.compile(r"@guide\{([a-z]+),([^}]*)\}")

# Notation regression checks for the LaTeX guides: catch mechanical symbol
# collisions (e.g. scalar s -> spatial S, energy V/T -> spatial V / pose T).
LATEX_NOTATION_CHECKS = [
    (re.compile(r"(\\Ad\{[^}]+\})\s*=\s*\1(?![_^\w{])"),
     "tautological adjoint equation (likely leftover from a symbol rename)"),
    (re.compile(r"\\Exp\(\\boldsymbol\{\\mathcal\{S\}\}\s*\\boldsymbol\{|\\sqrt\{[^}]*\\boldsymbol\{\\mathcal\{S\}\}|\\boldsymbol\{\\mathcal\{S\}\}\s*=\s*\\boldsymbol\{[a-z]\}\\cdot"),
     "scalar variable typeset as spatial subspace \\boldsymbol{\\mathcal{S}}"),
    (re.compile(r"\\nabla\s*\\boldsymbol\{\\mathcal\{V\}\}|\\boldsymbol\{\\mathcal\{V\}\}\s*=\s*-?(?:m|M|9\.81|\\sum)"),
     "potential energy V typeset as spatial velocity \\boldsymbol{\\mathcal{V}}"),
    (re.compile(r"\\boldsymbol\{T\}\s*=\s*\\tfrac\{1\}\{2\}|\\partial\s*\\boldsymbol\{T\}/\\partial"),
     "kinetic energy T typeset as pose \\boldsymbol{T}"),
    (re.compile(r"(?:\\boldsymbol\{M\}|M)\+\\boldsymbol\{\\mathcal\{A\}\}|\\boldsymbol\{\\mathcal\{A\}\}\\boldsymbol\{a\}"),
     "armature A typeset as spatial acceleration \\boldsymbol{\\mathcal{A}}"),
    (re.compile(r"b\(\\boldsymbol\{\\ell\}\)"),
     "body index b(k) corrupted to b(\\boldsymbol{\\ell})"),
    (re.compile(r"\\boldsymbol\{\\mathcal\{W\}\}\\ddot|\\boldsymbol\{\\mathcal\{W\}\}\(\\ddot"),
     "total mass corrupted to \\boldsymbol{\\mathcal{W}}"),
]

UNICODE_MATH_ALNUM = re.compile(r"[\U0001D400-\U0001D7FF]")


def tracked(*paths):
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", *paths],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [p for p in out.split("\n") if p and (ROOT / p).is_file()]


def clean(text):
    return text.replace("\\allowbreak", "").replace("\\_", "_").replace("\\", "").strip()


def main():
    errors = []
    files = tracked(*SOURCES)
    source = "\n".join((ROOT / p).read_text(errors="replace") for p in files)
    all_files = set(tracked("."))

    for path in sorted(DOCS["math"].glob("*.tex")):
        for number, line in enumerate(path.read_text().split("\n"), 1):
            if CODE.search(line) or TEXTTT_CODE.search(line):
                errors.append(f"{path.relative_to(ROOT)}:{number}: the math document must not name code")
            match = LSTLISTING.search(line)
            if match:
                opts = match.group(1) or ""
                if "style=pseudocode" not in opts or "caption=" not in opts:
                    errors.append(
                        f"{path.relative_to(ROOT)}:{number}: math pseudocode listing must use "
                        "[style=pseudocode,caption={...}]"
                    )

    for directory in DOCS.values():
        for path in sorted(directory.glob("*.tex")):
            for number, line in enumerate(path.read_text().split("\n"), 1):
                for pattern, message in LATEX_NOTATION_CHECKS:
                    if pattern.search(line):
                        errors.append(f"{path.relative_to(ROOT)}:{number}: {message}")

    for path in sorted((ROOT / "docs").rglob("*.md")):
        if "api" in path.relative_to(ROOT / "docs").parts:
            continue
        in_display_math = False
        for number, line in enumerate(path.read_text().split("\n"), 1):
            if line.strip() == "$$":
                in_display_math = not in_display_math
                continue
            if in_display_math and "\\\\\\\\" in line:
                errors.append(
                    f"{path.relative_to(ROOT)}:{number}: quadruple backslash '\\\\\\\\' in display math "
                    "(use '\\\\' for Zensical/MathJax)"
                )

    for path in sorted((ROOT / "docs" / "mathematics" / "figures").glob("*.svg")):
        if UNICODE_MATH_ALNUM.search(path.read_text()):
            errors.append(
                f"{path.relative_to(ROOT)}: contains Unicode Mathematical Alphanumeric glyphs "
                "(use styled <tspan> elements for cross-platform font support)"
            )

    for path in sorted(DOCS["implementation"].glob("*.tex")):
        for number, line in enumerate(path.read_text().split("\n"), 1):
            for match in CODE.findall(line):
                text = clean(match)
                if "/" in text and re.fullmatch(r"[\w./-]+\.\w+", text):
                    if not any(f == text or f.endswith("/" + text) for f in all_files):
                        errors.append(f"{path.relative_to(ROOT)}:{number}: no such file: {text}")
                    continue
                for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text):
                    if "_" in name and name not in source and name not in ILLUSTRATIVE:
                        errors.append(f"{path.relative_to(ROOT)}:{number}: unknown name: {name}")

    texorpdf = re.compile(r"\\texorpdfstring\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}\{([^{}]*)\}")
    headings = {}
    for doc, directory in DOCS.items():
        text = (ROOT / "docs" / f"articulus_{doc}.tex").read_text()
        text += "\n".join(p.read_text() for p in sorted(directory.glob("*.tex")))
        text = texorpdf.sub(r"\1", text)
        headings[doc] = {clean(h).replace("SE(3)", "SE(3)") for h in HEADING.findall(text)}
        headings[doc] |= {h.replace("$SE(3)$", "SE(3)").replace("$SO(3)$", "SO(3)") for h in headings[doc]}

    for name in files:
        if name == "scripts/check_docs.py":
            continue
        text = (ROOT / name).read_text(errors="replace")
        for doc, body in GUIDE.findall(text):
            if doc not in headings:
                errors.append(f"{name}: @guide names an unknown document: {doc}")
            for title in re.findall(r'"([^"]+)"', body):
                if title not in headings.get(doc, ()):
                    errors.append(f'{name}: @guide{{{doc},...}}: no heading "{title}"')

    for error in errors:
        print(error, file=sys.stderr)
    print(f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
