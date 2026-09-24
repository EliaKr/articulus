#!/usr/bin/env python3
"""Put a blank line around every multi-line function definition.

One-line definitions (`int size() const { return n_; }`) stay grouped; a
definition whose body spans several lines gets an empty line before its
signature and after its closing brace. Only definitions at file, namespace or
class scope are touched - never lambdas, control flow, or local blocks.

Meant to run together with `SeparateDefinitionBlocks: Leave` in .clangformat:

    scripts/format/separate_function_blocks.py include/foo.hpp   # rewrite
    scripts/format/separate_function_blocks.py --check include/foo.hpp
    clang-format --style=file:.clangformat -i include/foo.hpp
"""
import re
import sys

SCOPE = re.compile(r'\b(class|struct|union|namespace|enum)\b')
ACCESS = re.compile(r'^(public|private|protected)\s*:$')


def mask(text):
    """Blank out comments, strings and char literals (keeps newlines/offsets)."""
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith('//', i):
            j = text.find('\n', i)
            j = n if j < 0 else j
        elif text.startswith('/*', i):
            j = text.find('*/', i + 2)
            j = n if j < 0 else j + 2
        elif c in '"\'':
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == '\\' else 1
            j += 1
        elif c == '#' and (i == 0 or text[i - 1] == '\n'):
            j = i
            while j < n and text[j] != '\n':
                j = text.find('\n', j + 1) if text[j - 1:j] == '\\' or text[j] == '\\' else j + 1
                if j < 0:
                    j = n
                    break
        else:
            i += 1
            continue
        for k in range(i, min(j, n)):
            if out[k] != '\n':
                out[k] = ' '
        i = max(j, i + 1)
    return ''.join(out)


def drop_alternative_branches(text):
    """Blank out #else / #elif branches so each conditional is read once."""
    lines = text.split('\n')
    depth_dead = []  # per open #if: True while inside an #else/#elif branch
    for i, line in enumerate(lines):
        d = line.strip()
        if re.match(r'#\s*(if|ifdef|ifndef)\b', d):
            depth_dead.append(False)
        elif re.match(r'#\s*(else|elif)\b', d) and depth_dead:
            depth_dead[-1] = True
        elif re.match(r'#\s*endif\b', d) and depth_dead:
            depth_dead.pop()
        elif any(depth_dead):
            lines[i] = ' ' * len(line)
    return '\n'.join(lines)


def find_functions(text):
    """Return (header_start_line, open_line, close_line) for each function
    definition at file/namespace/class scope. Lines are 0-based."""
    m = mask(drop_alternative_branches(text))
    line_of = []
    line = 0
    for ch in m:
        line_of.append(line)
        if ch == '\n':
            line += 1
    stack = []  # kinds of enclosing blocks
    header_start = 0
    parens = 0  # braces inside (...) are default arguments / init lists
    result = []
    for i, ch in enumerate(m):
        if ch == '(':
            parens += 1
        elif ch == ')':
            parens = max(parens - 1, 0)
        elif parens > 0:
            continue
        elif ch == '{':
            header = m[header_start:i]
            top = stack[-1][0] if stack else 'scope'
            bare = header
            while True:  # drop template argument lists: `template <class T>`
                shorter = re.sub(r'<[^<>;{}]*>', '', bare)
                if shorter == bare:
                    break
                bare = shorter
            if top != 'scope':
                kind = 'other'
            elif SCOPE.search(bare) and '(' not in bare.split('=')[0]:
                kind = 'scope'
            elif re.search(r'\)\s*(const|noexcept|override|final|&&?|->[^{};]*|\s)*$', header) \
                    or re.search(r'\)\s*:[^;{}]*$', header):
                kind = 'func'
            else:
                kind = 'other'
            first = header_start
            while first < i and m[first].isspace():
                first += 1
            stack.append((kind, line_of[first], line_of[i]))
            header_start = i + 1
        elif ch == '}':
            if stack:
                kind, start, open_line = stack.pop()
                if kind == 'func' and line_of[i] > open_line:
                    result.append((start, open_line, line_of[i]))
            header_start = i + 1
        elif ch == ';':
            header_start = i + 1
        elif ch == ':' and m[i - 1:i + 2] != '::' and m[i + 1:i + 2] != ':' \
                and ACCESS.match(m[header_start:i + 1].strip()):
            header_start = i + 1
    return result


def separate(text):
    lines = text.split('\n')
    before, after = set(), set()
    for start, _, close in find_functions(text):
        # Comments directly above a signature belong to it.
        while start > 0 and lines[start - 1].lstrip().startswith(('//', '/*', '*')):
            start -= 1
        prev = lines[start - 1].strip() if start > 0 else ''
        if prev and not prev.endswith('{') and not prev.startswith('#') and not ACCESS.match(prev):
            before.add(start)
        nxt = lines[close + 1].strip() if close + 1 < len(lines) else ''
        if nxt and not nxt.startswith(('}', '#')) and not ACCESS.match(nxt):
            after.add(close + 1)
    out = []
    for i, line in enumerate(lines):
        if (i in before or i in after) and out and out[-1].strip():
            out.append('')
        out.append(line)
    return '\n'.join(out)


def main(argv):
    check = '--check' in argv
    paths = [a for a in argv if not a.startswith('--')]
    changed = False
    for path in paths:
        with open(path) as f:
            text = f.read()
        result = separate(text)
        if result != text:
            changed = True
            if check:
                print(f'{path}: needs blank lines around multi-line definitions')
            else:
                with open(path, 'w') as f:
                    f.write(result)
    return 1 if (check and changed) else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
