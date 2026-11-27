#!/usr/bin/env python3
"""Doxygen input filter: hides protected and private sections of C++ classes.

Doxygen has no "EXTRACT_PROTECTED" setting: a protected or private member is
emitted as soon as it has a doc comment, and some protected members (such as
fields of anonymous structs/unions) are mislabeled `prot="public"` in Doxygen's
XML output.

Piping every header through this filter (FILTER_PATTERNS in docs/Doxyfile) wraps
every `protected:`/`private:` access-specifier section in a class/struct body in
`/** @cond */ ... /** @endcond */` using brace depth, so non-public members never
reach Doxygen's XML output. The source files on disk are never modified.
"""

from __future__ import annotations

import re
import sys

_ACCESS_RE = re.compile(r"\b(public|protected|private)\s*:")
_ALIAS_BREAK_RE = re.compile(r"(@(?:complexity|failure|hint))\s*\n([ \t]*\*[ \t]*)")


def normalize_doc_aliases(text: str) -> str:
    """Keep `@complexity` / `@failure` / `@hint` text on the alias line so Doxygen puts it inside `<simplesect>`."""
    return _ALIAS_BREAK_RE.sub(r"\1 ", text)


def _brace_depths(text: str) -> list[int]:
    """Brace depth *before* processing each character, ignoring strings/comments."""
    n = len(text)
    depths = [0] * (n + 1)
    depth = 0
    i = 0
    while i < n:
        ch = text[i]
        depths[i] = depth
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 1
            while i < n and text[i] != "\n":
                depths[i] = depth
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            depths[i + 1] = depth
            i += 2
            while i < n:
                depths[i] = depth
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depths[i + 1] = depth
                    i += 2
                    break
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                depths[i] = depth
                if text[i] == "\\":
                    if i + 1 < n:
                        depths[i + 1] = depth
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        i += 1
    depths[n] = depth
    return depths


def _comment_and_string_mask(text: str) -> bytearray:
    """Marks characters inside comments or string/char literals as 1."""
    n = len(text)
    mask = bytearray(n)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                mask[i] = 1
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            mask[i] = 1
            mask[i + 1] = 1
            i += 2
            while i < n:
                mask[i] = 1
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    mask[i + 1] = 1
                    i += 2
                    break
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            mask[i] = 1
            i += 1
            while i < n:
                mask[i] = 1
                if text[i] == "\\":
                    if i + 1 < n:
                        mask[i + 1] = 1
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        i += 1
    return mask


def hide_non_public_sections(text: str) -> str:
    depths = _brace_depths(text)
    mask = _comment_and_string_mask(text)
    matches = [m for m in _ACCESS_RE.finditer(text) if not mask[m.start()]]

    wraps: list[tuple[int, int]] = []
    for idx, m in enumerate(matches):
        if m.group(1) == "public":
            continue
        # Skip inheritance lists such as `class Foo : private Bar {` (depth 0 or before `{`)
        before = text[max(0, m.start() - 40) : m.start()]
        if re.search(r"[:,]\s*$", before):
            continue

        own_depth = depths[m.start()]
        if own_depth == 0:
            continue
        start = m.end()

        end = len(text)
        for k in range(start, len(text)):
            if depths[k] < own_depth:
                end = k - 1
                break

        for m2 in matches[idx + 1 :]:
            if m2.start() >= end:
                break
            if depths[m2.start()] == own_depth:
                end = m2.start()
                break

        wraps.append((start, end))

    out: list[str] = []
    pos = 0
    for start, end in wraps:
        if start < pos:
            continue
        out.append(text[pos:start])
        out.append(" /** @cond */ ")
        out.append(text[start:end])
        out.append(" /** @endcond */ ")
        pos = end
    out.append(text[pos:])
    return "".join(out)


def main() -> None:
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        text = f.read()
    sys.stdout.write(normalize_doc_aliases(hide_non_public_sections(text)))


if __name__ == "__main__":
    main()
