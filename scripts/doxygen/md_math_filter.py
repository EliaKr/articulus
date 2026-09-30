#!/usr/bin/env python3
"""Doxygen input filter: turn GitHub-style Markdown math into Doxygen formulas.

The repository's Markdown documents use `$...$` and `$$...$$` (rendered by GitHub).
Doxygen only understands `\\f$...\\f$` and `\\f[...\\f]`, and would otherwise read
commands such as `\\dot` or `\\left` inside a formula as Doxygen commands. This filter
rewrites math outside code fences and inline code spans and leaves everything else
untouched, so the same source renders correctly in both places.

Usage (set by docs/Doxyfile): FILTER_PATTERNS = *.md=scripts/doxygen/md_math_filter.py
"""
import re
import sys

INLINE_CODE = re.compile(r'(`+)(?:.+?)\1')
# `$ {}^P T_C$` (a space after the opening dollar is used on GitHub to keep the parser
# from treating it as text) or `$x$`; the body must look like math.
INLINE_MATH = re.compile(r'(?<![\\$])\$(?!\$)\s?([^$\n]+?)\$(?![\d$])')
MATH_HINT = re.compile(
    r'[\\^_{}=<>+\-*/]|^[A-Za-z]$|^[A-Za-z]\w?$|^\d+(?:\.\d+)?$'
)


PDF_LINK = re.compile(r'\[([^\]]+)\]\(([^)\s]+\.pdf)\)')


def convert_inline(line):
    line = PDF_LINK.sub(r'<a href="\2">\1</a>', line)
    def repl(match):
        body = match.group(1)
        if not MATH_HINT.search(body):
            return match.group(0)
        return '\\f$' + body.strip() + '\\f$'

    return INLINE_MATH.sub(repl, line)


def convert(text):
    out = []
    fence = None
    display = False
    for line in text.split('\n'):
        stripped = line.strip()
        if fence is None and (stripped.startswith('```') or stripped.startswith('~~~')):
            fence = stripped[:3]
            out.append(line)
            continue
        if fence is not None:
            if stripped.startswith(fence):
                fence = None
            out.append(line)
            continue
        if display:
            if stripped.endswith('$$'):
                head = line.rstrip()[:-2]
                out.append((head if head.strip() else '') + '\\f]')
                display = False
            else:
                out.append(line)
            continue
        if stripped.startswith('$$'):
            rest = stripped[2:]
            if rest.endswith('$$') and len(rest) > 2:
                out.append('\\f[' + rest[:-2] + '\\f]')
            else:
                out.append('\\f[' + rest)
                display = True
            continue
        # inline math, skipping inline code spans
        pieces = []
        last = 0
        for code in INLINE_CODE.finditer(line):
            pieces.append(convert_inline(line[last:code.start()]))
            pieces.append(code.group(0))
            last = code.end()
        pieces.append(convert_inline(line[last:]))
        out.append(''.join(pieces))
    return '\n'.join(out)


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8') as handle:
        sys.stdout.write(convert(handle.read()))
