"""Insert \\needspace guards before table captions in the pandoc-generated .tex.

A caption paragraph followed by a longtable can land at the foot of a page with
the table body on the next one; the guard pushes the whole block over instead.
"""
import re, sys

path = sys.argv[1]
src = open(path).read()

# the caption is one paragraph: match it up to the blank line, allowing lines
# that begin with a backslash (captions with inline math were being missed)
pat = re.compile(r'(\\textbf\{Table \d+\.\}(?:(?!\n\n)[\s\S])*?)\n\n(\\begin\{longtable\}.*?\\end\{longtable\})',
                 re.S)


def rows(tbl):
    body = tbl.split('\\endhead')[-1].split('\\endlastfoot')[-1]
    return max(1, body.count('\\\\'))


def repl(m):
    cap, tbl = m.group(1), m.group(2)
    r = rows(tbl)
    if r < 3:
        # two-row tables never split awkwardly on their own; a guard here only
        # pushes a whole page's worth of text over (observed on Table 4)
        return f'{cap}\n\n{tbl}'
    # rows sit at \small (~0.9 baselineskip each); the caption wraps at ~88 chars
    cap_lines = max(2, -(-len(cap) // 88))
    n = int(r * 0.9) + cap_lines + (2 if r >= 8 else 5)
    n = min(n, 12)  # never request more than 12 lines; bigger pushes leave half-empty pages
    return f'\\needspace{{{n}\\baselineskip}}\n{cap}\n\\nopagebreak[4]\n\n{tbl}'


new, k = pat.subn(repl, src)

# A heading immediately followed by a guarded caption would be orphaned at the
# foot of the previous page; carry the guard back over the heading.
head = re.compile(r'(\\subsection\{[^\n]*\}\n\n)(\\needspace\{(\d+)\\baselineskip\}\n)')
new, h = head.subn(lambda m: f'\\needspace{{{int(m.group(3)) + 3}\\baselineskip}}\n{m.group(1)}', new)

open(path, 'w').write(new)
print(f'needspace guards inserted: {k}, heading guards: {h}')
